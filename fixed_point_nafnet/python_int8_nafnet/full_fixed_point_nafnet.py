from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from int8_nafnet import (
    CheckpointStore,
    ExportStore,
    best_fixed_point,
    crop_hwc,
    load_rgb_uint8,
    psnr_uint8,
    save_rgb_uint8,
)


ENC_BLKS = [1, 1, 1, 28]
MIDDLE_BLKS = 1
DEC_BLKS = [1, 1, 1, 1]
LN_FBITS = 12


def signed_round_shift(x: torch.Tensor, shift: int) -> torch.Tensor:
    if shift <= 0:
        return x
    offset = 1 << (shift - 1)
    return torch.where(x >= 0, (x + offset) >> shift, -(((-x) + offset) >> shift))


def scalar_fixed_point(scale: float, max_shift: int = 31) -> tuple[int, int, float]:
    result = best_fixed_point(np.asarray([scale], dtype=np.float64), max_shift=max_shift)
    return int(result["M"][0]), int(result["n"][0]), float(result["approx_scale"][0])


def tensor_to_int64(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x.to(torch.float64)).to(torch.int64)


def isqrt_tensor(x: torch.Tensor) -> torch.Tensor:
    arr = x.detach().cpu().numpy().astype(object)
    flat = [math.isqrt(int(v)) for v in arr.reshape(-1)]
    out = np.asarray(flat, dtype=np.int64).reshape(arr.shape)
    return torch.from_numpy(out).to(x.device)


@dataclass
class QTensor:
    q: torch.Tensor
    scale: float
    name: str

    def real_minmax(self) -> tuple[float, float]:
        return float(self.q.min().item()) * self.scale, float(self.q.max().item()) * self.scale


def requantize_qtensor(qt: QTensor, target_scale: float, name: str, recorder: FixedRecorder | None = None) -> QTensor:
    mult, shift, approx = scalar_fixed_point(qt.scale / target_scale)
    q = signed_round_shift(qt.q * mult, shift)
    q = torch.clamp(q, -127, 127)
    out = QTensor(q=q.to(torch.int64), scale=target_scale, name=name)
    if recorder is not None:
        recorder.record(out, {"src_scale": qt.scale, "multiplier": mult, "shift": shift, "approx_scale_ratio": approx})
    return out


class FixedRecorder:
    def __init__(self, dump_dir: Path | None = None) -> None:
        self.records: list[dict[str, Any]] = []
        self.dump_dir = dump_dir
        if self.dump_dir is not None:
            self.dump_dir.mkdir(parents=True, exist_ok=True)

    def record(self, qt: QTensor, extra: dict[str, Any] | None = None) -> None:
        real_min, real_max = qt.real_minmax()
        self.records.append(
            {
                "name": qt.name,
                "shape": list(qt.q.shape),
                "scale": qt.scale,
                "q_min": int(qt.q.min().item()),
                "q_max": int(qt.q.max().item()),
                "real_min": real_min,
                "real_max": real_max,
                "extra": extra or {},
            }
        )
        if self.dump_dir is not None:
            stem = qt.name.replace('.', '_')
            np.save(self.dump_dir / f"{stem}_q.npy", qt.q.detach().cpu().numpy())
            np.save(self.dump_dir / f"{stem}_deq.npy", (qt.q.detach().cpu().to(torch.float64) * qt.scale).numpy())

    def dump(self, path: Path) -> None:
        path.write_text(json.dumps(self.records, ensure_ascii=False, indent=2), encoding="utf-8")


class FixedParameter:
    def __init__(self, layer_name: str, exports: ExportStore):
        self.layer_name = layer_name
        self.q = torch.from_numpy(exports.weight_int8(layer_name).astype(np.int8)).to(torch.int64)
        delta = exports.weight_delta(layer_name).astype(np.float64).reshape(-1)
        self.scale = float(delta[0]) if delta.size else 0.0


class FixedConv:
    def __init__(self, layer_name: str, exports: ExportStore, checkpoint: CheckpointStore, stride: int, padding: int, groups: int):
        self.layer_name = layer_name
        self.weight_q = torch.from_numpy(exports.weight_int8(layer_name).astype(np.int8)).to(torch.int64)
        self.weight_delta = exports.weight_delta(layer_name).astype(np.float64).reshape(-1)
        self.out_scale = exports.act_delta(layer_name)
        bias = checkpoint.maybe_tensor(f"{layer_name}.bias")
        self.bias_fp32 = None if bias is None else bias.to(torch.float64).reshape(-1)
        self.stride = stride
        self.padding = padding
        self.groups = groups

    def forward(self, x: QTensor, recorder: FixedRecorder | None = None) -> QTensor:
        acc = F.conv2d(
            x.q.to(torch.float64),
            self.weight_q.to(torch.float64),
            bias=None,
            stride=self.stride,
            padding=self.padding,
            groups=self.groups,
        )
        acc = torch.round(acc).to(torch.int64)
        if self.bias_fp32 is not None:
            bias_den = x.scale * self.weight_delta
            bias_acc = np.round(self.bias_fp32.cpu().numpy() / bias_den).astype(np.int64)
            acc = acc + torch.from_numpy(bias_acc).to(acc.device).view(1, -1, 1, 1)
        q_out = torch.empty_like(acc)
        mults = []
        shifts = []
        for c, delta_w in enumerate(self.weight_delta):
            mult, shift, approx = scalar_fixed_point((x.scale * float(delta_w)) / self.out_scale)
            mults.append(mult)
            shifts.append(shift)
            q_out[:, c : c + 1] = signed_round_shift(acc[:, c : c + 1] * mult, shift)
        q_out = torch.clamp(q_out, -127, 127)
        qt = QTensor(q=q_out.to(torch.int64), scale=self.out_scale, name=self.layer_name)
        if recorder is not None:
            recorder.record(qt, {"multipliers": mults, "shifts": shifts})
        return qt


class IntroFixedConv:
    def __init__(self, exports: ExportStore, checkpoint: CheckpointStore):
        self.layer_name = "intro"
        self.weight_q = torch.from_numpy(exports.weight_int8("intro").astype(np.int8)).to(torch.int64)
        self.weight_delta = exports.weight_delta("intro").astype(np.float64).reshape(-1)
        self.out_scale = exports.act_delta("intro")
        self.bias_fp32 = checkpoint.tensor("intro.bias").to(torch.float64).reshape(-1)
        self.weight_sum = self.weight_q.sum(dim=(1, 2, 3)).reshape(1, -1, 1, 1)

    def forward(self, x_uint8: torch.Tensor, recorder: FixedRecorder | None = None) -> QTensor:
        centered = x_uint8.to(torch.int64) - 128
        padded = F.pad(centered.to(torch.float64), (1, 1, 1, 1), value=-128.0)
        acc = F.conv2d(padded, self.weight_q.to(torch.float64), bias=None, stride=1, padding=0)
        acc = torch.round(acc).to(torch.int64)
        acc = acc + 128 * self.weight_sum
        bias_acc = np.round(self.bias_fp32.cpu().numpy() / (self.weight_delta / 255.0)).astype(np.int64)
        acc = acc + torch.from_numpy(bias_acc).to(acc.device).view(1, -1, 1, 1)
        q_out = torch.empty_like(acc)
        mults = []
        shifts = []
        for c, delta_w in enumerate(self.weight_delta):
            mult, shift, approx = scalar_fixed_point(float(delta_w) / (255.0 * self.out_scale))
            mults.append(mult)
            shifts.append(shift)
            q_out[:, c : c + 1] = signed_round_shift(acc[:, c : c + 1] * mult, shift)
        q_out = torch.clamp(q_out, -127, 127)
        qt = QTensor(q=q_out.to(torch.int64), scale=self.out_scale, name=self.layer_name)
        if recorder is not None:
            recorder.record(qt, {"multipliers": mults, "shifts": shifts, "padding_value": -128})
        return qt


class FixedLayerNorm:
    def __init__(self, layer_name: str, exports: ExportStore, checkpoint: CheckpointStore, eps: float = 1e-6):
        self.layer_name = layer_name
        self.weight_q = torch.from_numpy(exports.weight_int8(layer_name).astype(np.int8).reshape(-1)).to(torch.int64)
        delta = exports.weight_delta(layer_name).astype(np.float64).reshape(-1)
        if delta.size == 1:
            self.weight_delta = np.repeat(delta, self.weight_q.numel())
        else:
            self.weight_delta = delta
        self.bias_fp32 = checkpoint.tensor(f"{layer_name}.bias").to(torch.float64).reshape(-1)
        self.out_scale = exports.act_delta(layer_name)
        self.eps = eps

    def forward(self, x: QTensor, recorder: FixedRecorder | None = None) -> QTensor:
        q = x.q.to(torch.int64)
        c = q.shape[1]
        sum_q = q.sum(dim=1, keepdim=True)
        mean_fp = signed_round_shift(sum_q * (1 << LN_FBITS), int(math.log2(c))) if c in (32, 64, 128, 256, 512) else torch.round(sum_q.to(torch.float64) * (1 << LN_FBITS) / c).to(torch.int64)
        centered_fp = q * (1 << LN_FBITS) - mean_fp
        var_num = torch.round(centered_fp.to(torch.float64) * centered_fp.to(torch.float64)).to(torch.float64)
        if c in (32, 64, 128, 256, 512):
            var_int = signed_round_shift(torch.round(var_num.sum(dim=1, keepdim=True)).to(torch.int64), int(math.log2(c)))
        else:
            var_int = torch.round(var_num.sum(dim=1, keepdim=True).to(torch.float64) / c).to(torch.int64)
        eps_int = int(round((self.eps / (x.scale * x.scale)) * (1 << (2 * LN_FBITS))))
        denom_in = torch.clamp(var_int + eps_int, min=0)
        denom_fp = torch.clamp(isqrt_tensor(denom_in), min=1)
        normalized_fp = torch.round(centered_fp.to(torch.float64) * (1 << LN_FBITS) / denom_fp.to(torch.float64)).to(torch.int64)
        out = torch.empty_like(q)
        mults = []
        shifts = []
        bias_q_all = []
        for ch in range(c):
            prod = normalized_fp[:, ch : ch + 1] * self.weight_q[ch]
            mult, shift, approx = scalar_fixed_point(self.weight_delta[ch] / ((1 << LN_FBITS) * self.out_scale))
            bias_q = int(round(float(self.bias_fp32[ch].item()) / self.out_scale))
            bias_q_all.append(bias_q)
            mults.append(mult)
            shifts.append(shift)
            out[:, ch : ch + 1] = signed_round_shift(prod * mult, shift) + bias_q
        out = torch.clamp(out, -127, 127)
        qt = QTensor(q=out.to(torch.int64), scale=self.out_scale, name=self.layer_name)
        if recorder is not None:
            recorder.record(qt, {"multipliers": mults, "shifts": shifts, "bias_q": bias_q_all})
        return qt


def q_mul(a: QTensor, b: QTensor, name: str, recorder: FixedRecorder | None = None) -> QTensor:
    qt = QTensor(q=a.q * b.q, scale=a.scale * b.scale, name=name)
    if recorder is not None:
        recorder.record(qt)
    return qt


def q_add(a: QTensor, b: QTensor, name: str, recorder: FixedRecorder | None = None) -> QTensor:
    out_scale = a.scale
    ma, sa, _ = scalar_fixed_point(a.scale / out_scale)
    mb, sb, _ = scalar_fixed_point(b.scale / out_scale)
    q = signed_round_shift(a.q * ma, sa) + signed_round_shift(b.q * mb, sb)
    qt = QTensor(q=q.to(torch.int64), scale=out_scale, name=name)
    if recorder is not None:
        recorder.record(qt, {"a_multiplier": ma, "a_shift": sa, "b_multiplier": mb, "b_shift": sb})
    return qt


def q_avg_pool_1x1(x: QTensor, name: str, recorder: FixedRecorder | None = None) -> QTensor:
    h, w = x.q.shape[-2:]
    div = h * w
    q = torch.round(x.q.to(torch.float64).sum(dim=(-1, -2), keepdim=True) / div).to(torch.int64)
    qt = QTensor(q=q, scale=x.scale, name=name)
    if recorder is not None:
        recorder.record(qt, {"divisor": div})
    return qt


def q_pixel_shuffle(x: QTensor, upscale: int, name: str, recorder: FixedRecorder | None = None) -> QTensor:
    q = F.pixel_shuffle(x.q.to(torch.float64), upscale)
    qt = QTensor(q=torch.round(q).to(torch.int64), scale=x.scale, name=name)
    if recorder is not None:
        recorder.record(qt)
    return qt


class FixedNAFBlock:
    def __init__(self, prefix: str, channels: int, exports: ExportStore, checkpoint: CheckpointStore):
        dw_channel = channels * 2
        self.prefix = prefix
        self.norm1 = FixedLayerNorm(f"{prefix}.norm1", exports, checkpoint)
        self.conv1 = FixedConv(f"{prefix}.conv1", exports, checkpoint, stride=1, padding=0, groups=1)
        self.conv2 = FixedConv(f"{prefix}.conv2", exports, checkpoint, stride=1, padding=1, groups=dw_channel)
        self.sca_conv = FixedConv(f"{prefix}.sca.1", exports, checkpoint, stride=1, padding=0, groups=1)
        self.conv3 = FixedConv(f"{prefix}.conv3", exports, checkpoint, stride=1, padding=0, groups=1)
        self.norm2 = FixedLayerNorm(f"{prefix}.norm2", exports, checkpoint)
        self.conv4 = FixedConv(f"{prefix}.conv4", exports, checkpoint, stride=1, padding=0, groups=1)
        self.conv5 = FixedConv(f"{prefix}.conv5", exports, checkpoint, stride=1, padding=0, groups=1)
        self.beta = FixedParameter(f"{prefix}.beta", exports)
        self.gamma = FixedParameter(f"{prefix}.gamma", exports)

    def forward(self, inp: QTensor, recorder: FixedRecorder | None = None, owner: FullFixedPointNAFNet | None = None) -> QTensor:
        x = self.norm1.forward(inp, recorder=recorder)
        x = self.conv1.forward(x, recorder=recorder)
        x = self.conv2.forward(x, recorder=recorder)
        x1, x2 = torch.chunk(x.q, 2, dim=1)
        gate = QTensor(q=x1 * x2, scale=x.scale * x.scale, name=f"{self.prefix}.simple_gate1")
        if recorder is not None:
            recorder.record(gate)
        if owner is not None:
            gate = owner.maybe_requantize(gate, gate.name, recorder=recorder)
        pooled = q_avg_pool_1x1(gate, f"{self.prefix}.sca_pool", recorder=recorder)
        sca = self.sca_conv.forward(pooled, recorder=recorder)
        gated = q_mul(gate, sca, f"{self.prefix}.sca_mul", recorder=recorder)
        if owner is not None:
            gated = owner.maybe_requantize(gated, gated.name, recorder=recorder)
        x = self.conv3.forward(gated, recorder=recorder)
        beta = QTensor(q=self.beta.q, scale=self.beta.scale, name=f"{self.prefix}.beta")
        beta_mul = q_mul(x, beta, f"{self.prefix}.beta_mul", recorder=recorder)
        if owner is not None:
            beta_mul = owner.maybe_requantize(beta_mul, beta_mul.name, recorder=recorder)
        y = q_add(inp, beta_mul, f"{self.prefix}.res1", recorder=recorder)
        if owner is not None:
            y = owner.maybe_requantize(y, y.name, recorder=recorder)
        x = self.norm2.forward(y, recorder=recorder)
        x = self.conv4.forward(x, recorder=recorder)
        x1, x2 = torch.chunk(x.q, 2, dim=1)
        gate2 = QTensor(q=x1 * x2, scale=x.scale * x.scale, name=f"{self.prefix}.simple_gate2")
        if recorder is not None:
            recorder.record(gate2)
        if owner is not None:
            gate2 = owner.maybe_requantize(gate2, gate2.name, recorder=recorder)
        x = self.conv5.forward(gate2, recorder=recorder)
        gamma = QTensor(q=self.gamma.q, scale=self.gamma.scale, name=f"{self.prefix}.gamma")
        gamma_mul = q_mul(x, gamma, f"{self.prefix}.gamma_mul", recorder=recorder)
        if owner is not None:
            gamma_mul = owner.maybe_requantize(gamma_mul, gamma_mul.name, recorder=recorder)
        out = q_add(y, gamma_mul, f"{self.prefix}.res2", recorder=recorder)
        if owner is not None:
            out = owner.maybe_requantize(out, out.name, recorder=recorder)
        return out


class FullFixedPointNAFNet:
    def __init__(self, exports: ExportStore, checkpoint: CheckpointStore, calibration_scales: dict[str, float] | None = None):
        self.intro = IntroFixedConv(exports, checkpoint)
        self.ending = FixedConv("ending", exports, checkpoint, stride=1, padding=1, groups=1)
        self.calibration_scales = calibration_scales or {}
        self.encoders: list[list[FixedNAFBlock]] = []
        self.decoders: list[list[FixedNAFBlock]] = []
        self.downs: list[FixedConv] = []
        self.ups: list[FixedConv] = []
        self.middle_blks: list[FixedNAFBlock] = []

        chan = 32
        for stage, num in enumerate(ENC_BLKS):
            self.encoders.append([FixedNAFBlock(f"encoders.{stage}.{idx}", chan, exports, checkpoint) for idx in range(num)])
            self.downs.append(FixedConv(f"downs.{stage}", exports, checkpoint, stride=2, padding=0, groups=1))
            chan *= 2
        self.middle_blks = [FixedNAFBlock(f"middle_blks.{idx}", chan, exports, checkpoint) for idx in range(MIDDLE_BLKS)]
        for stage, num in enumerate(DEC_BLKS):
            self.ups.append(FixedConv(f"ups.{stage}.0", exports, checkpoint, stride=1, padding=0, groups=1))
            chan //= 2
            self.decoders.append([FixedNAFBlock(f"decoders.{stage}.{idx}", chan, exports, checkpoint) for idx in range(num)])
        self.padder_size = 2 ** len(self.encoders)

    def maybe_requantize(self, qt: QTensor, name: str, recorder: FixedRecorder | None = None) -> QTensor:
        target = self.calibration_scales.get(name)
        if target is None or target <= 0:
            return qt
        return requantize_qtensor(qt, target, name, recorder=recorder)

    def pad_uint8(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), value=0)

    def forward(self, x_uint8: torch.Tensor, recorder: FixedRecorder | None = None) -> torch.Tensor:
        _, _, h, w = x_uint8.shape
        x_uint8 = self.pad_uint8(x_uint8)
        inp = QTensor(q=x_uint8.to(torch.int64), scale=1.0 / 255.0, name="input_uint8")
        if recorder is not None:
            recorder.record(inp)
        x = self.intro.forward(x_uint8, recorder=recorder)
        encs: list[QTensor] = []
        for blocks, down in zip(self.encoders, self.downs):
            for block in blocks:
                x = block.forward(x, recorder=recorder, owner=self)
            encs.append(x)
            x = down.forward(x, recorder=recorder)
        for block in self.middle_blks:
            x = block.forward(x, recorder=recorder, owner=self)
        for blocks, up, _skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up.forward(x, recorder=recorder)
            x = q_pixel_shuffle(x, 2, f"{up.layer_name}.pixel_shuffle", recorder=recorder)
            for block in blocks:
                x = block.forward(x, recorder=recorder, owner=self)
        x = self.ending.forward(x, recorder=recorder)
        out = q_add(inp, x, "output_add", recorder=recorder)
        out_uint8 = torch.clamp(out.q, 0, 255).to(torch.uint8)
        return out_uint8[:, :, :h, :w]


def run_demo(
    image_path: Path,
    gt_path: Path,
    checkpoint_path: Path,
    params_dir: Path,
    crop_size: int,
    top: int,
    left: int,
    dump_dir: Path,
    calibration_json: Path | None = None,
) -> dict[str, Any]:
    dump_dir.mkdir(parents=True, exist_ok=True)
    image = crop_hwc(load_rgb_uint8(image_path), top, left, crop_size)
    gt = crop_hwc(load_rgb_uint8(gt_path), top, left, crop_size) if gt_path.exists() else None
    x = torch.from_numpy(np.transpose(image, (2, 0, 1))).unsqueeze(0)
    exports = ExportStore(params_dir)
    checkpoint = CheckpointStore(checkpoint_path)
    calibration_scales = None
    if calibration_json is not None and calibration_json.exists():
        calibration_scales = json.loads(calibration_json.read_text(encoding="utf-8"))
    model = FullFixedPointNAFNet(exports, checkpoint, calibration_scales=calibration_scales)
    recorder = FixedRecorder(dump_dir / "activations")
    out = model.forward(x, recorder=recorder)
    out_np = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
    save_rgb_uint8(dump_dir / "output_rgb.png", out_np)
    recorder.dump(dump_dir / "fixed_point_metadata.json")
    result = {
        "output_path": str(dump_dir / "output_rgb.png"),
        "metadata_path": str(dump_dir / "fixed_point_metadata.json"),
        "output_min": int(out_np.min()),
        "output_max": int(out_np.max()),
    }
    if gt is not None:
        result["psnr"] = psnr_uint8(out_np, gt)
    return result

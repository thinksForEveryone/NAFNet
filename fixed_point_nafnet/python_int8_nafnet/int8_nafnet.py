from __future__ import annotations

import ast
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ENC_BLKS = [1, 1, 1, 28]
MIDDLE_BLKS = 1
DEC_BLKS = [1, 1, 1, 1]


def quantize_symmetric(x: torch.Tensor, delta: torch.Tensor | float) -> tuple[torch.Tensor, torch.Tensor]:
    delta_t = torch.as_tensor(delta, dtype=torch.float32, device=x.device)
    q = torch.round(x / delta_t)
    q = torch.clamp(q, -127, 127).to(torch.int8)
    deq = q.to(torch.float32) * delta_t
    return q, deq


def conv2d_int_accum(
    input_int: torch.Tensor,
    weight_int: torch.Tensor,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    groups: int = 1,
) -> torch.Tensor:
    acc = F.conv2d(
        input_int.to(torch.float64),
        weight_int.to(torch.float64),
        bias=None,
        stride=stride,
        padding=padding,
        groups=groups,
    )
    return torch.round(acc).to(torch.int64)


def layer_norm_2d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    mu = x.mean(dim=1, keepdim=True)
    var = (x - mu).pow(2).mean(dim=1, keepdim=True)
    y = (x - mu) / torch.sqrt(var + eps)
    return weight.view(1, -1, 1, 1) * y + bias.view(1, -1, 1, 1)


def infer_shape_from_header(text: str) -> tuple[int, ...]:
    for line in text.splitlines():
        if line.startswith("# Shape:"):
            shape = ast.literal_eval(line.split(":", 1)[1].strip())
            if isinstance(shape, int):
                return (shape,)
            return tuple(shape)
    raise ValueError("文件头里没有 Shape 信息")


def read_exported_array(path: Path, dtype: Any) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    shape = infer_shape_from_header(text)
    values: list[float] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        values.append(float(line))
    array = np.asarray(values, dtype=dtype)
    return array.reshape(shape)


def export_name(layer_name: str) -> str:
    return layer_name.replace(".", "_")


def best_fixed_point(scale: np.ndarray, max_shift: int = 31) -> dict[str, Any]:
    flat = scale.reshape(-1)
    multipliers = []
    shifts = []
    approx_values = []
    rel_errors = []
    for value in flat:
        if abs(float(value)) < 1e-20:
            multipliers.append(0)
            shifts.append(0)
            approx_values.append(0.0)
            rel_errors.append(0.0)
            continue
        best = None
        for shift in range(max_shift + 1):
            mult = int(round(float(value) * (2**shift)))
            approx = mult / (2**shift)
            rel = abs(approx - float(value)) / abs(float(value))
            cand = (rel, abs(mult), shift, mult, approx)
            if best is None or cand < best:
                best = cand
        assert best is not None
        rel, _, shift, mult, approx = best
        multipliers.append(mult)
        shifts.append(shift)
        approx_values.append(approx)
        rel_errors.append(rel)
    return {
        "M": np.asarray(multipliers, dtype=np.int64).reshape(scale.shape).tolist(),
        "n": np.asarray(shifts, dtype=np.int64).reshape(scale.shape).tolist(),
        "approx_scale": np.asarray(approx_values, dtype=np.float64).reshape(scale.shape).tolist(),
        "relative_error": np.asarray(rel_errors, dtype=np.float64).reshape(scale.shape).tolist(),
    }


class ExportStore:
    def __init__(self, root: Path):
        self.root = root
        self.weight_dir = root / "weights_int8"
        self.quant_dir = root / "quantizers"
        self._cache: dict[tuple[str, str], np.ndarray] = {}

    def weight_int8(self, layer_name: str) -> np.ndarray:
        key = ("w_int8", layer_name)
        if key not in self._cache:
            path = self.weight_dir / f"{export_name(layer_name)}_weight_int8.txt"
            self._cache[key] = read_exported_array(path, np.int8)
        return self._cache[key]

    def weight_delta(self, layer_name: str) -> np.ndarray:
        key = ("w_delta", layer_name)
        if key not in self._cache:
            path = self.quant_dir / f"{export_name(layer_name)}_weight_quantizer_delta.txt"
            self._cache[key] = read_exported_array(path, np.float32)
        return self._cache[key]

    def act_delta(self, layer_name: str) -> float:
        key = ("a_delta", layer_name)
        if key not in self._cache:
            path = self.quant_dir / f"{export_name(layer_name)}_act_quantizer_delta.txt"
            self._cache[key] = read_exported_array(path, np.float32)
        arr = self._cache[key].reshape(-1)
        return float(arr[0])


class CheckpointStore:
    def __init__(self, checkpoint_path: Path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.state_dict = checkpoint["params"] if isinstance(checkpoint, dict) and "params" in checkpoint else checkpoint

    def tensor(self, name: str) -> torch.Tensor:
        return self.state_dict[name].detach().cpu().clone()

    def maybe_tensor(self, name: str) -> torch.Tensor | None:
        value = self.state_dict.get(name)
        if value is None:
            return None
        return value.detach().cpu().clone()


@dataclass
class LayerRecord:
    name: str
    act_delta: float | None
    int8_min: int | None
    int8_max: int | None
    shape: list[int]
    extra: dict[str, Any]


class ActivationRecorder:
    def __init__(self, dump_dir: Path | None = None):
        self.dump_dir = dump_dir
        self.records: OrderedDict[str, LayerRecord] = OrderedDict()
        if self.dump_dir is not None:
            self.dump_dir.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        name: str,
        q: torch.Tensor | None,
        deq: torch.Tensor,
        act_delta: float | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        extra = extra or {}
        q_min = int(q.min().item()) if q is not None else None
        q_max = int(q.max().item()) if q is not None else None
        self.records[name] = LayerRecord(
            name=name,
            act_delta=act_delta,
            int8_min=q_min,
            int8_max=q_max,
            shape=list(deq.shape),
            extra=extra,
        )
        if self.dump_dir is not None:
            np.save(self.dump_dir / f"{export_name(name)}_deq.npy", deq.detach().cpu().numpy())
            if q is not None:
                np.save(self.dump_dir / f"{export_name(name)}_int8.npy", q.detach().cpu().numpy())

    def record_float(self, name: str, value: torch.Tensor, extra: dict[str, Any] | None = None) -> None:
        self.records[name] = LayerRecord(
            name=name,
            act_delta=None,
            int8_min=None,
            int8_max=None,
            shape=list(value.shape),
            extra=extra or {},
        )
        if self.dump_dir is not None:
            np.save(self.dump_dir / f"{export_name(name)}_deq.npy", value.detach().cpu().numpy())

    def dump_metadata(self, path: Path) -> None:
        payload = [
            {
                "name": rec.name,
                "act_delta": rec.act_delta,
                "int8_min": rec.int8_min,
                "int8_max": rec.int8_max,
                "shape": rec.shape,
                "extra": rec.extra,
            }
            for rec in self.records.values()
        ]
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class QuantizedParameter:
    def __init__(self, layer_name: str, exports: ExportStore):
        weight_int8 = exports.weight_int8(layer_name)
        weight_delta = exports.weight_delta(layer_name)
        self.layer_name = layer_name
        self.weight_int8 = torch.from_numpy(weight_int8.astype(np.int8))
        delta = torch.from_numpy(weight_delta.astype(np.float32))
        if delta.numel() == 1:
            self.weight_delta = delta.reshape(1, 1, 1, 1)
        elif delta.numel() == self.weight_int8.shape[1]:
            self.weight_delta = delta.reshape(1, -1, 1, 1)
        else:
            self.weight_delta = delta.reshape(self.weight_int8.shape)

    def value(self) -> torch.Tensor:
        return self.weight_int8.to(torch.float32) * self.weight_delta


class QuantizedLayerNorm:
    def __init__(self, layer_name: str, exports: ExportStore, checkpoint: CheckpointStore, eps: float = 1e-6):
        self.layer_name = layer_name
        self.weight_int8 = torch.from_numpy(exports.weight_int8(layer_name).astype(np.int8).reshape(-1))
        self.weight_delta = torch.from_numpy(exports.weight_delta(layer_name).astype(np.float32).reshape(-1))
        self.bias_fp32 = checkpoint.tensor(f"{layer_name}.bias").reshape(-1).to(torch.float32)
        self.act_delta = exports.act_delta(layer_name)
        self.eps = eps

    def forward(self, x: torch.Tensor, recorder: ActivationRecorder | None = None) -> torch.Tensor:
        weight = self.weight_int8.to(torch.float32) * self.weight_delta
        out_fp = layer_norm_2d(x, weight, self.bias_fp32, self.eps)
        q, deq = quantize_symmetric(out_fp, self.act_delta)
        if recorder is not None:
            recorder.record(self.layer_name, q, deq, self.act_delta)
        return deq


class QuantizedConv:
    def __init__(self, layer_name: str, exports: ExportStore, checkpoint: CheckpointStore, stride: int, padding: int, groups: int):
        self.layer_name = layer_name
        self.weight_int8 = torch.from_numpy(exports.weight_int8(layer_name).astype(np.int8))
        self.weight_delta = torch.from_numpy(exports.weight_delta(layer_name).astype(np.float32))
        self.weight_fp = self.weight_int8.to(torch.float32) * self.weight_delta
        bias = checkpoint.maybe_tensor(f"{layer_name}.bias")
        self.bias_fp32 = bias.to(torch.float32) if bias is not None else None
        self.act_delta = exports.act_delta(layer_name)
        self.stride = stride
        self.padding = padding
        self.groups = groups

    def metadata(self, input_delta: float | None) -> dict[str, Any]:
        weight_delta = self.weight_delta.reshape(-1).cpu().numpy()
        meta: dict[str, Any] = {
            "weight_delta": weight_delta.tolist(),
            "act_delta": self.act_delta,
            "bias_fp32_min": None if self.bias_fp32 is None else float(self.bias_fp32.min().item()),
            "bias_fp32_max": None if self.bias_fp32 is None else float(self.bias_fp32.max().item()),
        }
        if input_delta is not None:
            scale = input_delta * weight_delta / self.act_delta
            meta["input_delta"] = input_delta
            meta["requant_scale"] = scale.tolist()
            meta["scale_fixed_point"] = best_fixed_point(scale)
            if self.bias_fp32 is not None:
                bias_acc = np.round(self.bias_fp32.cpu().numpy().reshape(-1) / (input_delta * weight_delta)).astype(np.int64)
                bias_user = np.round(self.bias_fp32.cpu().numpy().reshape(-1) * input_delta * weight_delta).astype(np.int64)
                meta["bias_acc_int32"] = bias_acc.tolist()
                meta["bias_user_requested"] = bias_user.tolist()
        return meta

    def forward(
        self,
        x: torch.Tensor,
        recorder: ActivationRecorder | None = None,
        input_delta: float | None = None,
    ) -> torch.Tensor:
        out_fp = F.conv2d(x, self.weight_fp, self.bias_fp32, stride=self.stride, padding=self.padding, groups=self.groups)
        q, deq = quantize_symmetric(out_fp, self.act_delta)
        if recorder is not None:
            recorder.record(self.layer_name, q, deq, self.act_delta, self.metadata(input_delta))
        return deq


class IntroQuantizedConv:
    def __init__(self, exports: ExportStore, checkpoint: CheckpointStore):
        self.layer_name = "intro"
        self.weight_int8 = torch.from_numpy(exports.weight_int8("intro").astype(np.int8))
        self.weight_delta = torch.from_numpy(exports.weight_delta("intro").astype(np.float32)).reshape(-1)
        self.bias_fp32 = checkpoint.tensor("intro.bias").reshape(-1).to(torch.float32)
        self.act_delta = exports.act_delta("intro")
        self.weight_sum = self.weight_int8.to(torch.int64).sum(dim=(1, 2, 3)).reshape(1, -1, 1, 1)

    def metadata(self) -> dict[str, Any]:
        weight_delta = self.weight_delta.cpu().numpy().reshape(-1)
        scale = weight_delta / (255.0 * self.act_delta)
        bias_comp = (128 * self.weight_sum.reshape(-1)).cpu().numpy().astype(np.int64)
        bias_acc = np.round(self.bias_fp32.cpu().numpy().reshape(-1) / (weight_delta / 255.0)).astype(np.int64)
        bias_user = np.round(self.bias_fp32.cpu().numpy().reshape(-1) * (weight_delta / 255.0)).astype(np.int64)
        return {
            "input_delta": 1.0 / 255.0,
            "weight_delta": weight_delta.tolist(),
            "act_delta": self.act_delta,
            "bias_compensation": bias_comp.tolist(),
            "bias_acc_int32": bias_acc.tolist(),
            "bias_user_requested": bias_user.tolist(),
            "requant_scale": scale.tolist(),
            "scale_fixed_point": best_fixed_point(scale),
            "padding_center_value": -128,
        }

    def forward(self, x_uint8_rgb: torch.Tensor, recorder: ActivationRecorder | None = None) -> torch.Tensor:
        x_center = x_uint8_rgb.to(torch.int16) - 128
        x_center = x_center.to(torch.int64)
        x_pad = F.pad(x_center.to(torch.float64), (1, 1, 1, 1), value=-128.0).to(torch.int64)
        acc = conv2d_int_accum(x_pad, self.weight_int8, padding=0)
        bias_comp = 128 * self.weight_sum
        bias_acc = torch.round(self.bias_fp32 / (self.weight_delta / 255.0)).to(torch.int64).view(1, -1, 1, 1)
        total_acc = acc + bias_comp + bias_acc
        scale = (self.weight_delta / (255.0 * self.act_delta)).view(1, -1, 1, 1)
        q = torch.round(total_acc.to(torch.float64) * scale.to(torch.float64))
        q = torch.clamp(q, -127, 127).to(torch.int8)
        deq = q.to(torch.float32) * self.act_delta
        if recorder is not None:
            recorder.record(self.layer_name, q, deq, self.act_delta, self.metadata())
        return deq


class EndingQuantizedConv:
    def __init__(self, exports: ExportStore, checkpoint: CheckpointStore):
        self.layer = QuantizedConv("ending", exports, checkpoint, stride=1, padding=1, groups=1)

    def forward(self, x: torch.Tensor, recorder: ActivationRecorder | None = None) -> torch.Tensor:
        return self.layer.forward(x, recorder=recorder, input_delta=None)


class QuantizedSCA:
    def __init__(self, prefix: str, exports: ExportStore, checkpoint: CheckpointStore):
        self.conv = QuantizedConv(f"{prefix}.sca.1", exports, checkpoint, stride=1, padding=0, groups=1)

    def forward(self, x: torch.Tensor, recorder: ActivationRecorder | None = None) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(x, 1)
        return self.conv.forward(pooled, recorder=recorder, input_delta=None)


class NAFBlock8Bit:
    def __init__(self, prefix: str, channels: int, exports: ExportStore, checkpoint: CheckpointStore):
        dw_channel = channels * 2
        self.prefix = prefix
        self.norm1 = QuantizedLayerNorm(f"{prefix}.norm1", exports, checkpoint)
        self.conv1 = QuantizedConv(f"{prefix}.conv1", exports, checkpoint, stride=1, padding=0, groups=1)
        self.conv2 = QuantizedConv(f"{prefix}.conv2", exports, checkpoint, stride=1, padding=1, groups=dw_channel)
        self.conv3 = QuantizedConv(f"{prefix}.conv3", exports, checkpoint, stride=1, padding=0, groups=1)
        self.sca = QuantizedSCA(prefix, exports, checkpoint)
        self.conv4 = QuantizedConv(f"{prefix}.conv4", exports, checkpoint, stride=1, padding=0, groups=1)
        self.conv5 = QuantizedConv(f"{prefix}.conv5", exports, checkpoint, stride=1, padding=0, groups=1)
        self.norm2 = QuantizedLayerNorm(f"{prefix}.norm2", exports, checkpoint)
        self.beta = QuantizedParameter(f"{prefix}.beta", exports)
        self.gamma = QuantizedParameter(f"{prefix}.gamma", exports)

    @staticmethod
    def simple_gate(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

    def forward(self, inp: torch.Tensor, recorder: ActivationRecorder | None = None) -> torch.Tensor:
        x = self.norm1.forward(inp, recorder=recorder)
        x = self.conv1.forward(x, recorder=recorder, input_delta=self.norm1.act_delta)
        x = self.conv2.forward(x, recorder=recorder, input_delta=self.conv1.act_delta)
        x = self.simple_gate(x)
        if recorder is not None:
            recorder.record_float(f"{self.prefix}.simple_gate1", x)
        x = x * self.sca.forward(x, recorder=recorder)
        if recorder is not None:
            recorder.record_float(f"{self.prefix}.sca_mul", x)
        x = self.conv3.forward(x, recorder=recorder, input_delta=None)
        beta = self.beta.value().to(x.dtype)
        beta_mul = x * beta
        if recorder is not None:
            recorder.record_float(f"{self.prefix}.beta_mul", beta_mul)
        y = inp + beta_mul
        if recorder is not None:
            recorder.record_float(f"{self.prefix}.res1", y)
        x = self.norm2.forward(y, recorder=recorder)
        x = self.conv4.forward(x, recorder=recorder, input_delta=self.norm2.act_delta)
        x = self.simple_gate(x)
        if recorder is not None:
            recorder.record_float(f"{self.prefix}.simple_gate2", x)
        x = self.conv5.forward(x, recorder=recorder, input_delta=None)
        gamma = self.gamma.value().to(x.dtype)
        gamma_mul = x * gamma
        if recorder is not None:
            recorder.record_float(f"{self.prefix}.gamma_mul", gamma_mul)
        out = y + gamma_mul
        if recorder is not None:
            recorder.record_float(f"{self.prefix}.res2", out)
        return out


class NAFNet8Bit:
    def __init__(self, exports: ExportStore, checkpoint: CheckpointStore):
        self.exports = exports
        self.checkpoint = checkpoint
        self.intro = IntroQuantizedConv(exports, checkpoint)
        self.ending = EndingQuantizedConv(exports, checkpoint)
        self.encoders: list[list[NAFBlock8Bit]] = []
        self.decoders: list[list[NAFBlock8Bit]] = []
        self.downs: list[QuantizedConv] = []
        self.ups: list[QuantizedConv] = []
        self.middle_blks: list[NAFBlock8Bit] = []

        chan = 32
        for stage, num in enumerate(ENC_BLKS):
            blocks = []
            for block_idx in range(num):
                blocks.append(NAFBlock8Bit(f"encoders.{stage}.{block_idx}", chan, exports, checkpoint))
            self.encoders.append(blocks)
            self.downs.append(QuantizedConv(f"downs.{stage}", exports, checkpoint, stride=2, padding=0, groups=1))
            chan *= 2

        for block_idx in range(MIDDLE_BLKS):
            self.middle_blks.append(NAFBlock8Bit(f"middle_blks.{block_idx}", chan, exports, checkpoint))

        for stage, num in enumerate(DEC_BLKS):
            self.ups.append(QuantizedConv(f"ups.{stage}.0", exports, checkpoint, stride=1, padding=0, groups=1))
            chan //= 2
            blocks = []
            for block_idx in range(num):
                blocks.append(NAFBlock8Bit(f"decoders.{stage}.{block_idx}", chan, exports, checkpoint))
            self.decoders.append(blocks)

        self.padder_size = 2 ** len(self.encoders)

    def check_image_size_uint8(self, x_uint8_rgb: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x_uint8_rgb.shape
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x_uint8_rgb, (0, mod_pad_w, 0, mod_pad_h), value=0)

    def check_image_size_fp(self, x_fp: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x_fp.shape
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x_fp, (0, mod_pad_w, 0, mod_pad_h), value=0.0)

    def forward_uint8_rgb(
        self,
        x_uint8_rgb: torch.Tensor,
        recorder: ActivationRecorder | None = None,
    ) -> dict[str, torch.Tensor]:
        b, c, h, w = x_uint8_rgb.shape
        assert b == 1 and c == 3, "当前参考实现只处理单张 RGB 图像"
        x_uint8_rgb = self.check_image_size_uint8(x_uint8_rgb)
        inp_fp = self.check_image_size_fp(x_uint8_rgb.to(torch.float32) / 255.0)

        x = self.intro.forward(x_uint8_rgb, recorder=recorder)
        encs = []
        for blocks, down in zip(self.encoders, self.downs):
            for block in blocks:
                x = block.forward(x, recorder=recorder)
            encs.append(x)
            x = down.forward(x, recorder=recorder, input_delta=None)

        for block in self.middle_blks:
            x = block.forward(x, recorder=recorder)

        for blocks, up, _enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up.forward(x, recorder=recorder, input_delta=None)
            x = F.pixel_shuffle(x, 2)
            for block in blocks:
                x = block.forward(x, recorder=recorder)

        x = self.ending.forward(x, recorder=recorder)
        out_fp = x + inp_fp
        out_fp = out_fp[:, :, :h, :w]
        out_uint8 = torch.clamp(torch.round(out_fp * 255.0), 0, 255).to(torch.uint8)
        return {
            "output_fp32": out_fp,
            "output_uint8": out_uint8,
        }


def load_rgb_uint8(image_path: Path) -> np.ndarray:
    try:
        import cv2

        img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        from PIL import Image

        return np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)


def save_rgb_uint8(image_path: Path, array_rgb: np.ndarray) -> None:
    try:
        import cv2

        cv2.imwrite(str(image_path), cv2.cvtColor(array_rgb, cv2.COLOR_RGB2BGR))
    except Exception:
        from PIL import Image

        Image.fromarray(array_rgb, mode="RGB").save(image_path)


def crop_hwc(image: np.ndarray, top: int, left: int, size: int) -> np.ndarray:
    return image[top : top + size, left : left + size, :]


def psnr_uint8(pred: np.ndarray, target: np.ndarray) -> float:
    pred_f = pred.astype(np.float32)
    target_f = target.astype(np.float32)
    mse = float(np.mean((pred_f - target_f) ** 2))
    if mse == 0.0:
        return float("inf")
    return 20.0 * np.log10(255.0) - 10.0 * np.log10(mse)

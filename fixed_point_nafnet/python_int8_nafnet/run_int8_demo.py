from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from int8_nafnet import (
    ActivationRecorder,
    CheckpointStore,
    ExportStore,
    NAFNet8Bit,
    crop_hwc,
    load_rgb_uint8,
    psnr_uint8,
    save_rgb_uint8,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行 8bit NAFNet Python 参考实现")
    root = Path(__file__).resolve().parent
    parser.add_argument(
        "--image",
        type=Path,
        default=root / "assets" / "test_pair" / "GOPR0384_11_00-000001_lq.png",
        help="输入 LQ 图像路径",
    )
    parser.add_argument(
        "--gt",
        type=Path,
        default=root / "assets" / "test_pair" / "GOPR0384_11_00-000001_gt.png",
        help="GT 图像路径，可选用于 PSNR",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/Users/nidiewo/NAFnet_verilog.pth"),
        help="FP32 checkpoint 路径，用来读取 bias 等未导出的参数",
    )
    parser.add_argument(
        "--params-dir",
        type=Path,
        default=root / "assets" / "params" / "exported_int8_params",
        help="导出的 int8 权重与 delta 目录",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=64,
        help="裁剪正方形 patch 的边长，默认 64 便于快速验证",
    )
    parser.add_argument("--top", type=int, default=0, help="裁剪左上角 y")
    parser.add_argument("--left", type=int, default=0, help="裁剪左上角 x")
    parser.add_argument(
        "--dump-dir",
        type=Path,
        default=root / "demo_outputs",
        help="输出目录",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.dump_dir.mkdir(parents=True, exist_ok=True)

    image = load_rgb_uint8(args.image)
    image = crop_hwc(image, args.top, args.left, args.crop_size)
    gt = None
    if args.gt.exists():
        gt = crop_hwc(load_rgb_uint8(args.gt), args.top, args.left, args.crop_size)

    exports = ExportStore(args.params_dir)
    checkpoint = CheckpointStore(args.checkpoint)
    model = NAFNet8Bit(exports, checkpoint)
    recorder = ActivationRecorder(args.dump_dir / "activations")

    x = torch.from_numpy(np.transpose(image, (2, 0, 1))).unsqueeze(0)
    outputs = model.forward_uint8_rgb(x, recorder=recorder)
    out_uint8 = outputs["output_uint8"].squeeze(0).permute(1, 2, 0).cpu().numpy()

    save_rgb_uint8(args.dump_dir / "output_rgb.png", out_uint8)
    recorder.dump_metadata(args.dump_dir / "activation_metadata.json")

    print(f"输入图像: {args.image}")
    print(f"裁剪区域: top={args.top}, left={args.left}, size={args.crop_size}")
    print(f"输出图像: {args.dump_dir / 'output_rgb.png'}")
    print(f"激活日志: {args.dump_dir / 'activation_metadata.json'}")
    print(f"输出范围: [{out_uint8.min()}, {out_uint8.max()}]")

    if gt is not None:
        value = psnr_uint8(out_uint8, gt)
        print(f"与 GT 的 PSNR: {value:.4f} dB")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

from full_fixed_point_nafnet import run_demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行全定点 8bit NAFNet 参考实现")
    root = Path(__file__).resolve().parent
    parser.add_argument("--image", type=Path, default=root / "assets" / "test_pair" / "GOPR0384_11_00-000001_lq.png")
    parser.add_argument("--gt", type=Path, default=root / "assets" / "test_pair" / "GOPR0384_11_00-000001_gt.png")
    parser.add_argument("--checkpoint", type=Path, default=Path("/Users/nidiewo/NAFnet_verilog.pth"))
    parser.add_argument("--params-dir", type=Path, default=root / "assets" / "params" / "exported_int8_params")
    parser.add_argument("--crop-size", type=int, default=16)
    parser.add_argument("--top", type=int, default=0)
    parser.add_argument("--left", type=int, default=0)
    parser.add_argument("--dump-dir", type=Path, default=root / "full_fixed_outputs")
    parser.add_argument("--calibration-json", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_demo(
        image_path=args.image,
        gt_path=args.gt,
        checkpoint_path=args.checkpoint,
        params_dir=args.params_dir,
        crop_size=args.crop_size,
        top=args.top,
        left=args.left,
        dump_dir=args.dump_dir,
        calibration_json=args.calibration_json,
    )
    print(f"输出图像: {result['output_path']}")
    print(f"元数据: {result['metadata_path']}")
    print(f"输出范围: [{result['output_min']}, {result['output_max']}]")
    if 'psnr' in result:
        print(f"PSNR: {result['psnr']:.4f} dB")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_metadata(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="比较量化参考版与全定点版的逐层误差")
    root = Path(__file__).resolve().parent
    parser.add_argument("--reference-dir", type=Path, required=True, help="run_int8_demo 生成的输出目录")
    parser.add_argument("--fixed-dir", type=Path, required=True, help="run_full_fixed_demo 生成的输出目录")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--output", type=Path, default=root / "layer_error_report.json")
    args = parser.parse_args()

    ref_meta = load_metadata(args.reference_dir / "activation_metadata.json")
    fixed_meta = load_metadata(args.fixed_dir / "fixed_point_metadata.json")
    ref_map = {item["name"]: item for item in ref_meta}
    fixed_map = {item["name"]: item for item in fixed_meta}
    common = sorted(set(ref_map) & set(fixed_map))

    results = []
    for name in common:
        ref_file = args.reference_dir / "activations" / f"{name.replace('.', '_')}_deq.npy"
        fixed_file = args.fixed_dir / "activations" / f"{name.replace('.', '_')}_deq.npy"
        if not ref_file.exists() or not fixed_file.exists():
            continue
        ref = np.load(ref_file)
        fixed = np.load(fixed_file)
        if ref.shape != fixed.shape:
            continue
        diff = fixed.astype(np.float64) - ref.astype(np.float64)
        abs_diff = np.abs(diff)
        denom = np.maximum(np.abs(ref.astype(np.float64)), 1e-8)
        rel = abs_diff / denom
        results.append(
            {
                "name": name,
                "shape": list(ref.shape),
                "mae": float(abs_diff.mean()),
                "rmse": float(np.sqrt(np.mean(diff**2))),
                "max_abs": float(abs_diff.max()),
                "mean_rel": float(rel.mean()),
            }
        )

    results.sort(key=lambda x: x["mae"], reverse=True)
    payload = {
        "common_layers": len(results),
        "top_by_mae": results[: args.topk],
        "global_mean_mae": float(np.mean([x["mae"] for x in results])) if results else None,
        "global_mean_rmse": float(np.mean([x["rmse"] for x in results])) if results else None,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"可比较层数: {payload['common_layers']}")
    print(f"平均 MAE: {payload['global_mean_mae']}")
    print(f"平均 RMSE: {payload['global_mean_rmse']}")
    print("MAE 最大的层:")
    for item in payload["top_by_mae"]:
        print(
            f"- {item['name']}: mae={item['mae']:.6f}, rmse={item['rmse']:.6f}, "
            f"max_abs={item['max_abs']:.6f}, mean_rel={item['mean_rel']:.6f}"
        )


if __name__ == "__main__":
    main()

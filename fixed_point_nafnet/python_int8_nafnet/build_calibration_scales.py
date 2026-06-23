from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TARGET_KEYS = (
    "simple_gate1",
    "sca_mul",
    "beta_mul",
    "res1",
    "simple_gate2",
    "gamma_mul",
    "res2",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="根据参考激活导出中间节点的校准 scale")
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    activations = args.reference_dir / "activations"
    result: dict[str, float] = {}
    for npy in sorted(activations.glob("*_deq.npy")):
        stem = npy.stem[:-4] if npy.stem.endswith("_deq") else npy.stem
        if not any(stem.endswith(key) for key in TARGET_KEYS):
            continue
        name = stem.replace("_", ".")
        arr = np.load(npy).astype(np.float64)
        absmax = float(np.abs(arr).max())
        scale = max(absmax / 127.0, 1e-12)
        result[name] = scale

    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"生成 {len(result)} 个校准 scale")
    print(f"输出文件: {args.output}")


if __name__ == "__main__":
    main()

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path("/home/cht/NAFNet/NAFNetMain")
sys.path.append(str(ROOT))

from quant.quant_layer import UniformAffineQuantizer
from tools.visual_compare_quant import (
    CKPT_W8A8,
    CKPT_W8A8_MODE,
    OPT_PATH,
    first_val_sample,
    load_float_model,
    load_quant_model,
    parse,
)

OUT_DIR = ROOT / "analysis_outputs/intro_distribution"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def capture_module_output(model, module, x):
    store = {}

    def hook(_module, _inputs, output):
        store["output"] = output.detach().float().cpu().reshape(-1).numpy()

    handle = module.register_forward_hook(hook)
    with torch.no_grad():
        model(x)
    handle.remove()
    if "output" not in store:
        raise RuntimeError("No output captured")
    return store["output"]


def robust_range(arrays, low=0.05, high=99.95):
    all_data = np.concatenate([a[np.isfinite(a)] for a in arrays])
    xmin, xmax = np.percentile(all_data, [low, high])
    if xmin == xmax:
        xmin -= 1.0
        xmax += 1.0
    pad = (xmax - xmin) * 0.08
    return float(xmin - pad), float(xmax + pad)


def draw_hist_overlay(curves, out_path):
    width, height = 1750, 1050
    ml, mr, mt, mb = 135, 70, 105, 125
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    names = list(curves.keys())
    arrays = [curves[name] for name in names]
    xmin, xmax = robust_range(arrays)
    bins = 220

    hists = {}
    max_density = 0.0
    for name, arr in curves.items():
        arr = arr[np.isfinite(arr)]
        hist, edges = np.histogram(arr, bins=bins, range=(xmin, xmax), density=True)
        hists[name] = (hist.astype(np.float32), edges)
        max_density = max(max_density, float(hist.max()))
    ymax = max_density * 1.18 if max_density > 0 else 1.0

    def map_xy(x, y):
        px = ml + (x - xmin) / (xmax - xmin) * (width - ml - mr)
        py = height - mb - y / ymax * (height - mt - mb)
        return np.stack([px, py], axis=-1).astype(np.int32)

    cv2.putText(img, "Intro Output Distribution", (ml, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        "Float intro output vs W8A8 fake_quant output vs W8A8+mode fake_quant output",
        (ml, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(img, (ml, mt), (width - mr, height - mb), (30, 30, 30), 2)

    for xv in np.linspace(xmin, xmax, 9):
        p0 = map_xy(np.array([xv]), np.array([0.0]))[0]
        p1 = map_xy(np.array([xv]), np.array([ymax]))[0]
        cv2.line(img, tuple(p0), tuple(p1), (228, 228, 228), 1)
        cv2.putText(img, f"{xv:.3g}", (p0[0] - 34, height - mb + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (75, 75, 75), 1, cv2.LINE_AA)
    for yv in np.linspace(0, ymax, 7):
        p0 = map_xy(np.array([xmin]), np.array([yv]))[0]
        p1 = map_xy(np.array([xmax]), np.array([yv]))[0]
        cv2.line(img, tuple(p0), tuple(p1), (228, 228, 228), 1)
        cv2.putText(img, f"{yv:.3g}", (38, p0[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (75, 75, 75), 1, cv2.LINE_AA)

    colors = {
        "Float intro output": (120, 120, 120),
        "W8A8 intro fake_quant output": (180, 95, 20),
        "W8A8+mode intro fake_quant output": (40, 40, 210),
    }

    for name in names:
        hist, edges = hists[name]
        centers = (edges[:-1] + edges[1:]) / 2
        pts = map_xy(centers, hist)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, colors[name], 3, cv2.LINE_AA)

    legend_x, legend_y = ml + 25, mt + 35
    for i, name in enumerate(names):
        y = legend_y + i * 42
        cv2.line(img, (legend_x, y), (legend_x + 55, y), colors[name], 5, cv2.LINE_AA)
        cv2.putText(img, name, (legend_x + 72, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (0, 0, 0), 1, cv2.LINE_AA)

    stats_x = width - mr - 520
    stats_y = mt + 35
    for i, name in enumerate(names):
        arr = curves[name]
        text = f"{name.split()[0]}: mean {arr.mean():.4g}, std {arr.std():.4g}, min {arr.min():.4g}, max {arr.max():.4g}"
        cv2.putText(img, text, (stats_x, stats_y + i * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[name], 1, cv2.LINE_AA)

    cv2.putText(img, "intro activation value", (width // 2 - 150, height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, "density", (24, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), img)


def main():
    opt = parse(str(OPT_PATH), is_train=False)
    opt["dist"] = False
    sample_name, lq, _ = first_val_sample(opt)

    print("Run float intro")
    float_model = load_float_model(opt)
    float_intro = capture_module_output(float_model, float_model.intro, lq)
    del float_model
    torch.cuda.empty_cache()

    print("Run W8A8 intro act_quantizer")
    w8a8 = load_quant_model(opt, CKPT_W8A8, aq_bits=8, two_level=False)
    w8a8_intro = capture_module_output(w8a8, w8a8.intro.act_quantizer, lq)
    del w8a8
    torch.cuda.empty_cache()

    print("Run W8A8+mode intro act_quantizer")
    w8a8_mode = load_quant_model(opt, CKPT_W8A8_MODE, aq_bits=8, two_level=True)
    w8a8_mode_intro = capture_module_output(w8a8_mode, w8a8_mode.intro.act_quantizer, lq)
    del w8a8_mode
    torch.cuda.empty_cache()

    curves = {
        "Float intro output": float_intro,
        "W8A8 intro fake_quant output": w8a8_intro,
        "W8A8+mode intro fake_quant output": w8a8_mode_intro,
    }

    for name, arr in curves.items():
        npy_path = OUT_DIR / f"{sample_name}_{name.replace(' ', '_').replace('+', 'plus')}.npy"
        np.save(npy_path, arr)
        print(name, "shape", arr.shape, "mean", float(arr.mean()), "std", float(arr.std()), "min", float(arr.min()), "max", float(arr.max()))
        print("saved", npy_path)

    out_path = OUT_DIR / f"{sample_name}_intro_distribution.png"
    draw_hist_overlay(curves, out_path)
    print("saved", out_path)


if __name__ == "__main__":
    main()

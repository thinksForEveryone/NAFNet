import argparse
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


def capture_float_intro(model, x):
    store = {}

    def hook(_module, _inputs, output):
        arr = output.detach().float().cpu().reshape(-1).numpy()
        store["pre"] = arr
        store["post"] = arr

    handle = model.intro.register_forward_hook(hook)
    with torch.no_grad():
        model(x)
    handle.remove()
    return store


def capture_quant_intro(model, x):
    store = {}
    module = model.intro.act_quantizer

    def hook(_module, inputs, output):
        store["pre"] = inputs[0].detach().float().cpu().reshape(-1).numpy()
        store["post"] = output.detach().float().cpu().reshape(-1).numpy()

    handle = module.register_forward_hook(hook)
    with torch.no_grad():
        model(x)
    handle.remove()

    delta = getattr(module, "delta", None)
    if delta is not None:
        store["delta"] = float(delta.detach().float().abs().mean().cpu().item())
    else:
        store["delta"] = None
    store["qmax"] = int(module.n_levels // 2 - 1)
    return store


def robust_limits(series, low=0.03, high=99.97):
    vals = []
    for item in series:
        vals.append(item["pre"][np.isfinite(item["pre"])])
        vals.append(item["post"][np.isfinite(item["post"])])
    data = np.concatenate(vals)
    lo, hi = np.percentile(data, [low, high])
    pad = max((hi - lo) * 0.08, 1e-6)
    return float(lo - pad), float(hi + pad)


def quant_single_curve(x, delta, qmax):
    q = np.clip(np.round(x / delta), -qmax, qmax)
    return q * delta


def quant_mode_curve(x, delta, qmax):
    max_activation = delta * qmax
    inner = (x > -max_activation / 4) & (x < max_activation / 4)
    q_outer = np.round(x / delta)
    q_inner = np.round(x / (delta / 4.0))
    q = np.where(inner, q_inner, q_outer)
    q = np.clip(q, -qmax, qmax)
    return np.where(inner, q * (delta / 4.0), q * delta), inner


def draw_panel(canvas, rect, title, data, color, xmin, xmax, draw_mode):
    x0, y0, x1, y1 = rect
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (30, 30, 30), 2)
    cv2.putText(canvas, title, (x0, y0 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)

    def map_xy(x, y):
        px = x0 + (x - xmin) / (xmax - xmin) * (x1 - x0)
        py = y1 - (y - xmin) / (xmax - xmin) * (y1 - y0)
        return np.stack([px, py], axis=-1).astype(np.int32)

    for v in np.linspace(xmin, xmax, 7):
        p0 = map_xy(np.array([v]), np.array([xmin]))[0]
        p1 = map_xy(np.array([v]), np.array([xmax]))[0]
        cv2.line(canvas, tuple(p0), tuple(p1), (230, 230, 230), 1)
        cv2.putText(canvas, f"{v:.2g}", (p0[0] - 18, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)

        p0 = map_xy(np.array([xmin]), np.array([v]))[0]
        p1 = map_xy(np.array([xmax]), np.array([v]))[0]
        cv2.line(canvas, tuple(p0), tuple(p1), (230, 230, 230), 1)
        cv2.putText(canvas, f"{v:.2g}", (x0 - 58, p0[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv2.LINE_AA)

    line_x = np.linspace(xmin, xmax, 1200)
    diag = map_xy(line_x, line_x)
    cv2.polylines(canvas, [diag.reshape(-1, 1, 2)], False, (150, 150, 150), 1, cv2.LINE_AA)

    # Scatter real activation pairs.
    pre = data["pre"]
    post = data["post"]
    mask = np.isfinite(pre) & np.isfinite(post)
    pre = pre[mask]
    post = post[mask]
    max_points = 160000
    if pre.size > max_points:
        stride = max(1, pre.size // max_points)
        pre = pre[::stride][:max_points]
        post = post[::stride][:max_points]
    pts = map_xy(pre, post)
    inside = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    pts = pts[inside]
    for px, py in pts:
        canvas[py, px] = (canvas[py, px] * 0.45 + np.array(color) * 0.55).astype(np.uint8)

    # Overlay the fake-quant function using this layer's real delta.
    if draw_mode != "float" and data.get("delta") is not None:
        delta = data["delta"]
        qmax = data["qmax"]
        if draw_mode == "single":
            curve_y = quant_single_curve(line_x, delta, qmax)
        else:
            curve_y, inner = quant_mode_curve(line_x, delta, qmax)
            inner_bound = delta * qmax / 4.0
            for xb in (-inner_bound, inner_bound):
                if xmin <= xb <= xmax:
                    p0 = map_xy(np.array([xb]), np.array([xmin]))[0]
                    p1 = map_xy(np.array([xb]), np.array([xmax]))[0]
                    cv2.line(canvas, tuple(p0), tuple(p1), (40, 40, 220), 1, cv2.LINE_AA)
        curve = map_xy(line_x, curve_y)
        cv2.polylines(canvas, [curve.reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)

    stats = f"mean {data['post'].mean():.4g}  std {data['post'].std():.4g}"
    cv2.putText(canvas, stats, (x0 + 16, y0 + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
    if data.get("delta") is not None:
        cv2.putText(canvas, f"delta {data['delta']:.5g}", (x0 + 16, y0 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


def draw_xy_figure(items, out_path):
    width, height = 2100, 760
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    xmin, xmax = robust_limits([item[1] for item in items])

    cv2.putText(canvas, "Intro Fake-Quant Mapping: x=before fake_quant, y=after fake_quant", (70, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, "gray diagonal is y=x; colored dots are real activation samples; colored line is quant function", (70, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)

    panel_w, panel_h = 610, 540
    top = 125
    lefts = [105, 765, 1425]
    colors = [(120, 120, 120), (180, 95, 20), (40, 40, 210)]
    modes = ["float", "single", "mode"]
    for (name, data), left, color, mode in zip(items, lefts, colors, modes):
        draw_panel(canvas, (left, top, left + panel_w, top + panel_h), name, data, color, xmin, xmax, mode)

    cv2.putText(canvas, "activation before fake_quant", (840, height - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, "after", (22, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)


def run_index(opt, index):
    sample_name, lq, _ = first_val_sample(opt, index=index)
    print(f"Process validation index {index}: {sample_name}")

    print("Run float intro")
    float_model = load_float_model(opt)
    float_data = capture_float_intro(float_model, lq)
    del float_model
    torch.cuda.empty_cache()

    print("Run W8A8 intro")
    w8a8 = load_quant_model(opt, CKPT_W8A8, aq_bits=8, two_level=False)
    w8a8_data = capture_quant_intro(w8a8, lq)
    del w8a8
    torch.cuda.empty_cache()

    print("Run W8A8+mode intro")
    w8a8_mode = load_quant_model(opt, CKPT_W8A8_MODE, aq_bits=8, two_level=True)
    w8a8_mode_data = capture_quant_intro(w8a8_mode, lq)
    del w8a8_mode
    torch.cuda.empty_cache()

    items = [
        ("Float intro output", float_data),
        ("W8A8 intro fake_quant output", w8a8_data),
        ("W8A8+mode intro fake_quant output", w8a8_mode_data),
    ]

    for name, data in items:
        stem = name.replace(" ", "_").replace("+", "plus")
        np.savez_compressed(OUT_DIR / f"{sample_name}_{stem}_xy.npz", pre=data["pre"], post=data["post"])
        print(name, "pre", data["pre"].shape, "post mean", float(data["post"].mean()), "post std", float(data["post"].std()), "delta", data.get("delta"))

    out = OUT_DIR / f"{sample_name}_intro_fake_quant_xy.png"
    draw_xy_figure(items, out)
    print("saved", out)


def main():
    parser = argparse.ArgumentParser(
        description="Plot intro fake-quant mappings for selected GoPro validation images")
    parser.add_argument(
        "--indices",
        nargs="+",
        type=int,
        default=[0],
        help="Validation dataset indices to process, for example: --indices 0 10 100")
    args = parser.parse_args()

    opt = parse(str(OPT_PATH), is_train=False)
    opt["dist"] = False
    for index in args.indices:
        run_index(opt, index)


if __name__ == "__main__":
    main()

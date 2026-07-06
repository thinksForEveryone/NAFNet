import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path("/home/cht/NAFNet/NAFNetMain")
sys.path.append(str(ROOT))

from tools.visual_compare_quant import (
    CKPT_W8A8,
    CKPT_W8A8_MODE,
    OPT_PATH,
    first_val_sample,
    load_float_model,
    load_quant_model,
    parse,
)

OUT_DIR = ROOT / "analysis_outputs/operator_distribution"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sample_flat(tensor, max_keep=500000):
    flat = tensor.detach().float().reshape(-1)
    if flat.numel() > max_keep:
        stride = max(1, flat.numel() // max_keep)
        flat = flat[::stride][:max_keep]
    return flat.cpu().numpy()


def capture_outputs(model, lq, is_quant=False):
    block = model.encoders[0][0]
    store = {}

    def save(name):
        def hook(_module, _inputs, output):
            store[name] = sample_flat(output)

        return hook

    # norm1 output: float is raw LayerNorm output; quant is QuantModule output after act fake_quant.
    h1 = block.norm1.register_forward_hook(save("LayerNorm"))
    # sg output: output of first SimpleGate in the first block.
    h2 = block.sg1.register_forward_hook(save("SimpleGate"))
    with torch.no_grad():
        model(lq)
    h1.remove()
    h2.remove()

    missing = [k for k in ("LayerNorm", "SimpleGate") if k not in store]
    if missing:
        raise RuntimeError(f"missing hook outputs: {missing}")
    return store


def robust_range(arrays, low=0.05, high=99.95):
    data = np.concatenate([a[np.isfinite(a)] for a in arrays])
    xmin, xmax = np.percentile(data, [low, high])
    if xmin == xmax:
        xmin -= 1.0
        xmax += 1.0
    pad = (xmax - xmin) * 0.08
    return float(xmin - pad), float(xmax + pad)


def draw_hist_panel(canvas, rect, title, curves, colors, bins=180):
    x0, y0, x1, y1 = rect
    names = list(curves.keys())
    xmin, xmax = robust_range([curves[n] for n in names])
    hists = {}
    max_count = 0
    for name in names:
        arr = curves[name]
        arr = arr[np.isfinite(arr)]
        hist, edges = np.histogram(arr, bins=bins, range=(xmin, xmax))
        hists[name] = (hist.astype(np.float32), edges)
        max_count = max(max_count, int(hist.max()))
    ymax = max_count * 1.15 if max_count > 0 else 1.0

    def map_xy(x, y):
        px = x0 + (x - xmin) / (xmax - xmin) * (x1 - x0)
        py = y1 - y / ymax * (y1 - y0)
        return np.stack([px, py], axis=-1).astype(np.int32)

    cv2.rectangle(canvas, (x0, y0), (x1, y1), (30, 30, 30), 2)
    cv2.putText(canvas, title, (x0, y0 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2, cv2.LINE_AA)

    for xv in np.linspace(xmin, xmax, 8):
        p0 = map_xy(np.array([xv]), np.array([0.0]))[0]
        p1 = map_xy(np.array([xv]), np.array([ymax]))[0]
        cv2.line(canvas, tuple(p0), tuple(p1), (228, 228, 228), 1)
        cv2.putText(canvas, f"{xv:.3g}", (p0[0] - 28, y1 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (75, 75, 75), 1, cv2.LINE_AA)
    for yv in np.linspace(0, ymax, 6):
        p0 = map_xy(np.array([xmin]), np.array([yv]))[0]
        p1 = map_xy(np.array([xmax]), np.array([yv]))[0]
        cv2.line(canvas, tuple(p0), tuple(p1), (228, 228, 228), 1)
        cv2.putText(canvas, f"{yv:.0f}", (x0 - 72, p0[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (75, 75, 75), 1, cv2.LINE_AA)

    for name in names:
        hist, edges = hists[name]
        centers = (edges[:-1] + edges[1:]) / 2
        pts = map_xy(centers, hist)
        cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, colors[name], 3, cv2.LINE_AA)

    legend_x, legend_y = x0 + 22, y0 + 34
    for i, name in enumerate(names):
        yy = legend_y + i * 38
        cv2.line(canvas, (legend_x, yy), (legend_x + 54, yy), colors[name], 5, cv2.LINE_AA)
        cv2.putText(canvas, name, (legend_x + 70, yy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)

    stats_x = x1 - 520
    stats_y = y0 + 34
    for i, name in enumerate(names):
        arr = curves[name]
        text = f"{name.split()[0]} mean {arr.mean():.4g}, std {arr.std():.4g}, min {arr.min():.4g}, max {arr.max():.4g}"
        cv2.putText(canvas, text, (stats_x, stats_y + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.47, colors[name], 1, cv2.LINE_AA)


def draw_figure(all_outputs, sample_name):
    colors = {
        "Float": (120, 120, 120),
        "W8A8": (180, 95, 20),
        "W8A8+mode": (40, 40, 210),
    }
    width, height = 1750, 1450
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "LayerNorm and SimpleGate Activation Distribution", (80, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, "first encoder block: encoders.0.0.norm1 output and encoders.0.0.sg1 output; y-axis is count/frequency", (80, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)

    for op, rect in [
        ("LayerNorm", (125, 160, 1650, 650)),
        ("SimpleGate", (125, 840, 1650, 1330)),
    ]:
        curves = {model_name: all_outputs[model_name][op] for model_name in ("Float", "W8A8", "W8A8+mode")}
        draw_hist_panel(canvas, rect, op, curves, colors)

    cv2.putText(canvas, "activation value", (785, height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, "count", (28, 760), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 0, 0), 2, cv2.LINE_AA)
    out = OUT_DIR / f"{sample_name}_layernorm_simplegate_distribution.png"
    cv2.imwrite(str(out), canvas)
    print("saved", out)


def main():
    opt = parse(str(OPT_PATH), is_train=False)
    opt["dist"] = False
    sample_name, lq, _ = first_val_sample(opt)

    outputs = {}

    print("Run float")
    model = load_float_model(opt)
    outputs["Float"] = capture_outputs(model, lq, is_quant=False)
    del model
    torch.cuda.empty_cache()

    print("Run W8A8")
    model = load_quant_model(opt, CKPT_W8A8, aq_bits=8, two_level=False)
    outputs["W8A8"] = capture_outputs(model, lq, is_quant=True)
    del model
    torch.cuda.empty_cache()

    print("Run W8A8+mode")
    model = load_quant_model(opt, CKPT_W8A8_MODE, aq_bits=8, two_level=True)
    outputs["W8A8+mode"] = capture_outputs(model, lq, is_quant=True)
    del model
    torch.cuda.empty_cache()

    for model_name, ops in outputs.items():
        for op, arr in ops.items():
            path = OUT_DIR / f"{sample_name}_{model_name.replace('+', 'plus')}_{op}.npy"
            np.save(path, arr)
            print(model_name, op, "shape", arr.shape, "mean", float(arr.mean()), "std", float(arr.std()), "min", float(arr.min()), "max", float(arr.max()))
            print("saved", path)

    draw_figure(outputs, sample_name)


if __name__ == "__main__":
    main()

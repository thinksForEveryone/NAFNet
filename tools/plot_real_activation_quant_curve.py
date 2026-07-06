import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path("/home/cht/NAFNet/NAFNetMain")
sys.path.append(str(ROOT))

from quant.quant_layer import UniformAffineQuantizer
from tools.visual_compare_quant import CKPT_W8A8_MODE, OPT_PATH, first_val_sample, load_quant_model, parse

OUT_DIR = ROOT / "analysis_outputs/quant_curve"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def quant_single(x, delta, qmax):
    q = np.clip(np.round(x / delta), -qmax, qmax)
    return q * delta


def quant_two_level(x, delta, qmax):
    max_activation = delta * qmax
    inner = (x > -max_activation / 4) & (x < max_activation / 4)
    q_outer = np.round(x / delta)
    q_inner = np.round(x / (delta / 4.0))
    q = np.where(inner, q_inner, q_outer)
    q = np.clip(q, -qmax, qmax)
    return np.where(inner, q * (delta / 4.0), q * delta)


def xy_mapper(width, height, ml, mr, mt, mb, xmin, xmax, ymin, ymax):
    def map_xy(x, y):
        px = ml + (x - xmin) / (xmax - xmin) * (width - ml - mr)
        py = height - mb - (y - ymin) / (ymax - ymin) * (height - mt - mb)
        return np.stack([px, py], axis=-1).astype(np.int32)

    return map_xy


def draw_real_curve(stat):
    width, height = 1800, 1150
    ml, mr, mt, mb = 135, 60, 95, 140
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    x_min = float(stat["x_min"])
    x_max = float(stat["x_max"])
    delta = float(abs(stat["delta"]))
    qmax = int(stat["qmax"])
    layer = stat["name"]
    inner_bound = delta * qmax / 4.0

    pad = max((x_max - x_min) * 0.04, delta * 2)
    xmin, xmax = x_min - pad, x_max + pad
    x = np.linspace(xmin, xmax, 9000)
    y_single = quant_single(x, delta, qmax)
    y_two = quant_two_level(x, delta, qmax)
    ymin = min(float(y_single.min()), float(y_two.min()), xmin)
    ymax = max(float(y_single.max()), float(y_two.max()), xmax)
    ypad = max((ymax - ymin) * 0.04, delta * 2)
    ymin -= ypad
    ymax += ypad
    map_xy = xy_mapper(width, height, ml, mr, mt, mb, xmin, xmax, ymin, ymax)

    cv2.putText(img, "Real Activation Fake-Quant Function", (ml, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, f"layer: {layer}", (ml, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(
        img,
        f"delta={delta:.6g}  qmax={qmax}  x=[{x_min:.5g}, {x_max:.5g}]  inner=+-{inner_bound:.5g}  outer_ratio={stat['outer_ratio']:.2%}",
        (ml + 640, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    cv2.rectangle(img, (ml, mt), (width - mr, height - mb), (30, 30, 30), 2)
    for xv in np.linspace(xmin, xmax, 9):
        p0 = map_xy(np.array([xv]), np.array([ymin]))[0]
        p1 = map_xy(np.array([xv]), np.array([ymax]))[0]
        cv2.line(img, tuple(p0), tuple(p1), (225, 225, 225), 1)
        cv2.putText(img, f"{xv:.3g}", (p0[0] - 32, height - mb + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70, 70, 70), 1, cv2.LINE_AA)
    for yv in np.linspace(ymin, ymax, 9):
        p0 = map_xy(np.array([xmin]), np.array([yv]))[0]
        p1 = map_xy(np.array([xmax]), np.array([yv]))[0]
        cv2.line(img, tuple(p0), tuple(p1), (225, 225, 225), 1)
        cv2.putText(img, f"{yv:.3g}", (35, p0[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70, 70, 70), 1, cv2.LINE_AA)

    def line(arr_x, arr_y, color, thickness=1):
        pts = map_xy(arr_x, arr_y)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA)

    def step(arr_x, arr_y, color, thickness=1):
        pts = map_xy(arr_x, arr_y)
        draw_pts = []
        for i in range(len(pts) - 1):
            draw_pts.append(pts[i])
            draw_pts.append(np.array([pts[i + 1, 0], pts[i, 1]], dtype=np.int32))
        draw_pts.append(pts[-1])
        draw_pts = np.asarray(draw_pts, dtype=np.int32)
        cv2.polylines(img, [draw_pts.reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA)

    # Inner region shading and boundary lines.
    p0 = map_xy(np.array([max(-inner_bound, xmin)]), np.array([ymin]))[0]
    p1 = map_xy(np.array([min(inner_bound, xmax)]), np.array([ymax]))[0]
    overlay = img.copy()
    cv2.rectangle(overlay, (p0[0], p1[1]), (p1[0], p0[1]), (60, 60, 220), -1)
    img[:] = cv2.addWeighted(overlay, 0.11, img, 0.89, 0)
    for xb in (-inner_bound, inner_bound):
        if xmin <= xb <= xmax:
            p0 = map_xy(np.array([xb]), np.array([ymin]))[0]
            p1 = map_xy(np.array([xb]), np.array([ymax]))[0]
            cv2.line(img, tuple(p0), tuple(p1), (40, 40, 220), 1, cv2.LINE_AA)

    line(x, x, (150, 150, 150), 1)
    step(x, y_single, (180, 95, 20), 1)
    step(x, y_two, (40, 40, 210), 1)

    # Histogram of real x distribution at the bottom of plotting area.
    sample = stat["sample"]
    hist, edges = np.histogram(sample, bins=90, range=(xmin, xmax))
    hist = hist.astype(np.float32)
    if hist.max() > 0:
        hist = hist / hist.max()
    base_y = height - mb - 8
    hist_h = 120
    for h, x0, x1 in zip(hist, edges[:-1], edges[1:]):
        p0 = map_xy(np.array([x0]), np.array([ymin]))[0]
        p1 = map_xy(np.array([x1]), np.array([ymin]))[0]
        cv2.rectangle(img, (p0[0], base_y - int(h * hist_h)), (p1[0], base_y), (220, 220, 220), -1)

    legend = [
        ("float y=x", (150, 150, 150)),
        ("single fake-quant: round(x/delta)*delta", (180, 95, 20)),
        ("two-level fake-quant: inner delta/4, outer delta", (40, 40, 210)),
        ("gray bars: real activation input distribution", (180, 180, 180)),
    ]
    x0, y0 = ml + 18, mt + 30
    for i, (text, color) in enumerate(legend):
        yy = y0 + i * 34
        cv2.line(img, (x0, yy), (x0 + 46, yy), color, 4, cv2.LINE_AA)
        cv2.putText(img, text, (x0 + 58, yy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.putText(img, "float activation x", (width // 2 - 130, height - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, "fake-quant output y", (16, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)

    safe_name = layer.replace(".", "_")
    out = OUT_DIR / f"real_activation_quant_curve_{safe_name}.png"
    cv2.imwrite(str(out), img)
    print(out)


def main():
    opt = parse(str(OPT_PATH), is_train=False)
    opt["dist"] = False
    _, lq, _ = first_val_sample(opt)
    model = load_quant_model(opt, CKPT_W8A8_MODE, aq_bits=8, two_level=True)

    stats = []
    hooks = []

    def make_hook(name, module):
        def hook(_module, inputs, output):
            x = inputs[0].detach()
            if not hasattr(module, "delta") or module.delta is None:
                return
            delta_t = module.delta.detach().float().abs()
            if delta_t.numel() != 1:
                return
            delta = float(delta_t.item())
            if not np.isfinite(delta) or delta <= 0:
                return
            qmax = int(module.n_levels // 2 - 1)
            inner_bound = delta * qmax / 4.0
            flat = x.float().reshape(-1)
            outer_ratio = float((flat.abs() >= inner_bound).float().mean().item())
            sat_ratio = float((flat.abs() >= delta * qmax).float().mean().item())
            max_keep = 250000
            if flat.numel() > max_keep:
                idx = torch.linspace(0, flat.numel() - 1, max_keep, device=flat.device).long()
                sample = flat[idx].cpu().numpy()
            else:
                sample = flat.cpu().numpy()
            stats.append(
                {
                    "name": name,
                    "delta": delta,
                    "qmax": qmax,
                    "x_min": float(flat.min().item()),
                    "x_max": float(flat.max().item()),
                    "outer_ratio": outer_ratio,
                    "sat_ratio": sat_ratio,
                    "sample": sample,
                }
            )

        return hook

    for name, module in model.named_modules():
        if isinstance(module, UniformAffineQuantizer) and getattr(module, "leaf_param", False):
            hooks.append(module.register_forward_hook(make_hook(name, module)))

    with torch.no_grad():
        model(lq)

    for h in hooks:
        h.remove()

    if not stats:
        raise RuntimeError("No activation quantizer stats captured")

    # Prefer a layer whose real data crosses the inner/outer boundary and is not mostly saturated.
    candidates = [s for s in stats if s["outer_ratio"] > 0.01 and s["sat_ratio"] < 0.25]
    if not candidates:
        candidates = stats
    chosen = sorted(candidates, key=lambda s: (abs(s["outer_ratio"] - 0.25), -abs(s["x_max"] - s["x_min"])))[0]
    print("chosen layer:", chosen["name"])
    print("delta:", chosen["delta"], "x_min:", chosen["x_min"], "x_max:", chosen["x_max"], "outer_ratio:", chosen["outer_ratio"])
    draw_real_curve(chosen)


if __name__ == "__main__":
    main()

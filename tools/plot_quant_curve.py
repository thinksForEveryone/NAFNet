from pathlib import Path

import cv2
import numpy as np

OUT_DIR = Path("analysis_outputs/quant_curve")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def quant_single(x, delta, qmax):
    q = np.clip(np.round(x / delta), -qmax, qmax)
    return q * delta, q


def quant_two_level(x, delta, qmax):
    max_activation = delta * qmax
    inner = (x > -max_activation / 4) & (x < max_activation / 4)
    q_outer = np.round(x / delta)
    q_inner = np.round(x / (delta / 4.0))
    q = np.where(inner, q_inner, q_outer)
    q = np.clip(q, -qmax, qmax)
    y = np.where(inner, q * (delta / 4.0), q * delta)
    return y, q, inner


class Canvas:
    def __init__(self, width=1600, height=1100, margin_left=120, margin_right=50, margin_top=90, margin_bottom=110):
        self.width = width
        self.height = height
        self.ml = margin_left
        self.mr = margin_right
        self.mt = margin_top
        self.mb = margin_bottom
        self.img = np.full((height, width, 3), 255, dtype=np.uint8)

    def frame(self, title, x_label, y_label):
        cv2.rectangle(self.img, (self.ml, self.mt), (self.width - self.mr, self.height - self.mb), (30, 30, 30), 2)
        cv2.putText(self.img, title, (self.ml, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(self.img, x_label, (self.width // 2 - 160, self.height - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(self.img, y_label, (18, self.height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)

    def mapper(self, xmin, xmax, ymin, ymax):
        def map_xy(x, y):
            px = self.ml + (x - xmin) / (xmax - xmin) * (self.width - self.ml - self.mr)
            py = self.height - self.mb - (y - ymin) / (ymax - ymin) * (self.height - self.mt - self.mb)
            return np.stack([px, py], axis=-1).astype(np.int32)

        return map_xy

    def grid(self, xmin, xmax, ymin, ymax, x_ticks=8, y_ticks=8):
        map_xy = self.mapper(xmin, xmax, ymin, ymax)
        for xv in np.linspace(xmin, xmax, x_ticks + 1):
            p0 = map_xy(np.array([xv]), np.array([ymin]))[0]
            p1 = map_xy(np.array([xv]), np.array([ymax]))[0]
            cv2.line(self.img, tuple(p0), tuple(p1), (225, 225, 225), 1)
            cv2.putText(self.img, f"{xv:.0f}", (p0[0] - 22, self.height - self.mb + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1, cv2.LINE_AA)
        for yv in np.linspace(ymin, ymax, y_ticks + 1):
            p0 = map_xy(np.array([xmin]), np.array([yv]))[0]
            p1 = map_xy(np.array([xmax]), np.array([yv]))[0]
            cv2.line(self.img, tuple(p0), tuple(p1), (225, 225, 225), 1)
            cv2.putText(self.img, f"{yv:.0f}", (35, p0[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1, cv2.LINE_AA)

    def line(self, x, y, xmin, xmax, ymin, ymax, color, thickness=2):
        pts = self.mapper(xmin, xmax, ymin, ymax)(x, y)
        cv2.polylines(self.img, [pts.reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA)

    def step(self, x, y, xmin, xmax, ymin, ymax, color, thickness=2):
        px = self.mapper(xmin, xmax, ymin, ymax)(x, y)
        pts = []
        for i in range(len(px) - 1):
            pts.append(px[i])
            pts.append(np.array([px[i + 1, 0], px[i, 1]], dtype=np.int32))
        pts.append(px[-1])
        pts = np.array(pts, dtype=np.int32)
        cv2.polylines(self.img, [pts.reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA)

    def vspan(self, x0, x1, xmin, xmax, ymin, ymax, color):
        p0 = self.mapper(xmin, xmax, ymin, ymax)(np.array([x0]), np.array([ymin]))[0]
        p1 = self.mapper(xmin, xmax, ymin, ymax)(np.array([x1]), np.array([ymax]))[0]
        overlay = self.img.copy()
        cv2.rectangle(overlay, (p0[0], p1[1]), (p1[0], p0[1]), color, -1)
        self.img[:] = cv2.addWeighted(overlay, 0.14, self.img, 0.86, 0)

    def legend(self, items):
        x0, y0 = self.ml + 18, self.mt + 25
        for i, (name, color) in enumerate(items):
            y = y0 + i * 35
            cv2.line(self.img, (x0, y), (x0 + 44, y), color, 4, cv2.LINE_AA)
            cv2.putText(self.img, name, (x0 + 58, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)


def draw_main(n_bits=8, delta=1.0):
    qmax = 2 ** (n_bits - 1) - 1
    xmax = 1.15 * delta * qmax
    xmin = -xmax
    x = np.linspace(xmin, xmax, 4500)
    y_single, _ = quant_single(x, delta, qmax)
    y_two, _, _ = quant_two_level(x, delta, qmax)
    inner_bound = delta * qmax / 4.0

    c = Canvas()
    c.frame(f"Activation Quantization Function  qmax={qmax}  delta={delta:g}", "float activation x", "dequantized y")
    c.grid(xmin, xmax, xmin, xmax)
    c.vspan(-inner_bound, inner_bound, xmin, xmax, xmin, xmax, (60, 60, 220))
    c.line(x, x, xmin, xmax, xmin, xmax, (160, 160, 160), 2)
    c.step(x, y_single, xmin, xmax, xmin, xmax, (180, 95, 20), 1)
    c.step(x, y_two, xmin, xmax, xmin, xmax, (40, 40, 210), 1)
    c.legend([
        ("float y=x", (160, 160, 160)),
        ("single scale: step = delta", (180, 95, 20)),
        ("two-level mode: inner step = delta/4, outer step = delta", (40, 40, 210)),
        ("shaded region: inner mode", (60, 60, 220)),
    ])
    out = OUT_DIR / f"quant_curve_a{n_bits}_delta{delta:g}.png"
    cv2.imwrite(str(out), c.img)
    print(out)


def draw_error(n_bits=8, delta=1.0):
    qmax = 2 ** (n_bits - 1) - 1
    xmax = 1.15 * delta * qmax
    xmin = -xmax
    x = np.linspace(xmin, xmax, 4500)
    y_single, _ = quant_single(x, delta, qmax)
    y_two, _, _ = quant_two_level(x, delta, qmax)
    inner_bound = delta * qmax / 4.0
    err_lim = delta * 0.7

    c = Canvas(height=850)
    c.frame("Quantization Error  dequant(x) - x", "float activation x", "error")
    c.grid(xmin, xmax, -err_lim, err_lim, y_ticks=6)
    c.vspan(-inner_bound, inner_bound, xmin, xmax, -err_lim, err_lim, (60, 60, 220))
    c.line(x, np.zeros_like(x), xmin, xmax, -err_lim, err_lim, (120, 120, 120), 1)
    c.line(x, y_single - x, xmin, xmax, -err_lim, err_lim, (180, 95, 20), 1)
    c.line(x, y_two - x, xmin, xmax, -err_lim, err_lim, (40, 40, 210), 1)
    c.legend([
        ("single scale error", (180, 95, 20)),
        ("two-level mode error", (40, 40, 210)),
    ])
    out = OUT_DIR / f"quant_error_a{n_bits}_delta{delta:g}.png"
    cv2.imwrite(str(out), c.img)
    print(out)


def draw_zoom(n_bits=8, delta=1.0):
    qmax = 2 ** (n_bits - 1) - 1
    inner_bound = delta * qmax / 4.0
    xmin = -inner_bound * 1.22
    xmax = inner_bound * 1.22
    x = np.linspace(xmin, xmax, 3500)
    y_single, _ = quant_single(x, delta, qmax)
    y_two, _, _ = quant_two_level(x, delta, qmax)

    c = Canvas(width=1600, height=900)
    c.frame("Zoom Around Inner Mode Region", "float activation x", "dequantized y")
    c.grid(xmin, xmax, xmin, xmax)
    c.vspan(-inner_bound, inner_bound, xmin, xmax, xmin, xmax, (60, 60, 220))
    c.line(x, x, xmin, xmax, xmin, xmax, (160, 160, 160), 2)
    c.step(x, y_single, xmin, xmax, xmin, xmax, (180, 95, 20), 1)
    c.step(x, y_two, xmin, xmax, xmin, xmax, (40, 40, 210), 1)
    c.legend([
        ("float y=x", (160, 160, 160)),
        ("single scale", (180, 95, 20)),
        ("two-level mode", (40, 40, 210)),
    ])
    out = OUT_DIR / f"quant_curve_zoom_a{n_bits}_delta{delta:g}.png"
    cv2.imwrite(str(out), c.img)
    print(out)


def draw_float_domain(delta=0.05, x_abs=1.2):
    n_bits = 8
    qmax = 2 ** (n_bits - 1) - 1
    xmin = -x_abs
    xmax = x_abs
    x = np.linspace(xmin, xmax, 6000)
    y_single, _ = quant_single(x, delta, qmax)
    y_two, _, _ = quant_two_level(x, delta, qmax)
    inner_bound = delta * qmax / 4.0

    c = Canvas(width=1700, height=950)
    c.frame(f"Float-Domain View  delta={delta:g}  x in [{xmin:g}, {xmax:g}]", "float activation x", "dequantized y")
    c.grid(xmin, xmax, xmin, xmax, x_ticks=8, y_ticks=8)
    c.vspan(max(-inner_bound, xmin), min(inner_bound, xmax), xmin, xmax, xmin, xmax, (60, 60, 220))
    c.line(x, x, xmin, xmax, xmin, xmax, (150, 150, 150), 1)
    c.step(x, y_single, xmin, xmax, xmin, xmax, (180, 95, 20), 1)
    c.step(x, y_two, xmin, xmax, xmin, xmax, (40, 40, 210), 1)
    c.legend([
        ("float y=x", (150, 150, 150)),
        ("single scale: step = delta", (180, 95, 20)),
        ("two-level mode: inner step = delta/4", (40, 40, 210)),
    ])
    out = OUT_DIR / f"quant_curve_float_domain_delta{delta:g}.png"
    cv2.imwrite(str(out), c.img)
    print(out)


if __name__ == "__main__":
    draw_main(n_bits=8, delta=1.0)
    draw_error(n_bits=8, delta=1.0)
    draw_zoom(n_bits=8, delta=1.0)
    draw_float_domain(delta=0.05, x_abs=1.2)

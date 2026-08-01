import sys
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path("/home/cht/NAFNet/NAFNetMain")
sys.path.append(str(ROOT))

from basicsr.utils.options import parse
from tools.visual_compare_quant import MODEL_JOB_PRESETS, TASK_OPT_PATHS, load_float_model, load_quant_model
from quant.quant_layer import QuantModule


OUT_ROOT = ROOT / "analysis_outputs/operator_distribution"
HIST_BINS = 256
ERROR_BINS = 256
SKIP_ZERO_COUNT_BINS = True
CURVE_THICKNESS = 2
CURVE_ALPHA = 0.55


FIRST_NAFBLOCK_LAYERS = [
    "norm1",
    "conv1",
    "conv2",
    "sg1",
    "sca.0",
    "sca.1",
    "mul_att",
    "conv3",
    "add_block1",
    "norm2",
    "conv4",
    "sg2",
    "conv5",
    "add_block2",
]


def draw_polyline_alpha(img, pts, color, thickness=CURVE_THICKNESS, alpha=CURVE_ALPHA):
    """Draw a visually-subpixel line by alpha-blending a thicker anti-aliased line."""
    overlay = img.copy()
    cv2.polylines(overlay, [pts], False, color, thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def maybe_skip_zero_bins(values, counts):
    if not SKIP_ZERO_COUNT_BINS:
        return values, counts
    keep = counts > 0
    if np.any(keep):
        return values[keep], counts[keep]
    return values, counts


def read_image_as_tensor(image_path):
    image_path = Path(image_path)
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    image_name = image_path.parent.name if image_path.stem.lower() == "input" else image_path.stem
    return tensor.cuda(), image_name


def resolve_input_image_path(image_task, image_index, image_path_override=None):
    if image_path_override:
        return Path(image_path_override)

    image_task = image_task.lower()
    base = ROOT / "analysis_outputs" / "visual_compare_quant" / image_task
    pattern = f"idx{image_index:04d}_*"
    matches = sorted(base.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"Cannot find visual_compare input folder: {base}/{pattern}\n"
            f"先用 tools/visual_compare_quant.py 生成对应 index 的对比图，或者设置 IMAGE_PATH_OVERRIDE。"
        )

    image_paths = []
    for folder in matches:
        image_path = folder / "Input.png"
        if image_path.exists():
            image_paths.append(image_path)

    if not image_paths:
        raise FileNotFoundError(
            f"Found folders {matches}, but none contains Input.png.\n"
            f"可以设置 IMAGE_PATH_OVERRIDE 指向任意单张图片。"
        )
    if len(image_paths) > 1:
        print(f"warning: multiple Input.png matched index {image_index}, use first: {image_paths[0]}")
    return image_paths[0]


def select_model_job(task, variant):
    task = task.lower()
    variant = variant.lower()
    if task not in MODEL_JOB_PRESETS:
        raise KeyError(f"Unknown task: {task}. Available: {list(MODEL_JOB_PRESETS)}")

    jobs = deepcopy(MODEL_JOB_PRESETS[task])
    if variant in {"mode", "two_level", "w8a8_mode", "w8a8+mode"}:
        for job in jobs:
            if job.get("two_level", False) and job.get("aq_bits", 8) == 8:
                return job
    elif variant in {"w8a8", "uniform"}:
        for job in jobs:
            if (not job.get("two_level", False)) and job.get("wq_bits", 8) == 8 and job.get("aq_bits", 8) == 8:
                return job
    elif variant in {"w8a16", "a16"}:
        for job in jobs:
            if (not job.get("two_level", False)) and job.get("wq_bits", 8) == 8 and job.get("aq_bits", 8) == 16:
                return job
    else:
        raise KeyError("MODEL_VARIANT must be one of: 'w8a8', 'mode', 'w8a16'")

    raise RuntimeError(f"No matched model job for task={task}, variant={variant}. Jobs: {jobs}")


def get_first_nafblock(model):
    return model.encoders[0][0]


def get_nested_module(module, dotted_name):
    cur = module
    for part in dotted_name.split("."):
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur


def quant_grid_count(output, module):
    """Count how many activation values fall on each quantized grid point.

    For normal W8A8, x-axis is k * delta.
    For two-level mode, central region uses delta / 4 while outer region uses delta.
    """
    quantizer = getattr(module, "act_quantizer", None)
    use_quant = getattr(module, "use_act_quant", False)
    disable_quant = getattr(module, "disable_act_quant", False)
    if quantizer is None or not use_quant or disable_quant or quantizer.delta is None:
        return fallback_hist_count(output)

    with torch.no_grad():
        x = output.detach().float().reshape(-1)
        x = x[torch.isfinite(x)]
        if x.numel() == 0:
            return np.array([0.0], dtype=np.float32), np.array([0], dtype=np.int64), "empty"

        delta_t = quantizer.delta.detach().float()
        if delta_t.numel() != 1:
            # Activation quantization here should be tensor-wise. If it ever becomes
            # channel-wise, use a robust histogram fallback instead of mixing scales.
            return fallback_hist_count(output)

        delta = float(delta_t.item())
        if abs(delta) < 1e-12:
            return fallback_hist_count(output)

        max_code = quantizer.n_levels // 2 - 1
        offset = max_code

        if getattr(quantizer, "two_level", False):
            # The quantizer uses a finer delta/4 grid in the center region.
            max_activation = delta * max_code
            center_limit = max_activation / 4
            center_mask = x.abs() <= center_limit + 1e-12

            fine_code = torch.round(x[center_mask] / (delta / 4)).clamp(-max_code, max_code).long()
            coarse_code = torch.round(x[~center_mask] / delta).clamp(-max_code, max_code).long()

            values = []
            counts = []
            if fine_code.numel() > 0:
                fine_count = torch.bincount(fine_code + offset, minlength=2 * max_code + 1).cpu().numpy()
                fine_values = (np.arange(-max_code, max_code + 1, dtype=np.float64) * delta / 4)
                keep = fine_count > 0
                values.append(fine_values[keep])
                counts.append(fine_count[keep])
            if coarse_code.numel() > 0:
                coarse_count = torch.bincount(coarse_code + offset, minlength=2 * max_code + 1).cpu().numpy()
                coarse_values = (np.arange(-max_code, max_code + 1, dtype=np.float64) * delta)
                keep = coarse_count > 0
                values.append(coarse_values[keep])
                counts.append(coarse_count[keep])

            values = np.concatenate(values)
            counts = np.concatenate(counts)
            # Merge overlapping grid locations such as 0.
            keys = np.round(values, decimals=12)
            uniq, inv = np.unique(keys, return_inverse=True)
            merged = np.zeros_like(uniq, dtype=np.int64)
            np.add.at(merged, inv, counts.astype(np.int64))
            order = np.argsort(uniq)
            return uniq[order].astype(np.float64), merged[order], f"two-level act quant, delta={delta:.4g}"

        code = torch.round(x / delta).clamp(-max_code, max_code).long()
        count = torch.bincount(code + offset, minlength=2 * max_code + 1).cpu().numpy()
        values = np.arange(-max_code, max_code + 1, dtype=np.float64) * delta
        keep = count > 0
        return values[keep], count[keep].astype(np.int64), f"uniform act quant, delta={delta:.4g}"


def fallback_hist_count(output, bins=256):
    with torch.no_grad():
        x = output.detach().float()
        finite = x[torch.isfinite(x)]
        if finite.numel() == 0:
            return np.array([0.0], dtype=np.float32), np.array([0], dtype=np.int64), "empty"
        xmin = float(finite.min().item())
        xmax = float(finite.max().item())
        if xmin == xmax:
            return np.array([xmin], dtype=np.float32), np.array([finite.numel()], dtype=np.int64), "single-value fallback"
        hist = torch.histc(finite, bins=bins, min=xmin, max=xmax).cpu().numpy().astype(np.int64)
        centers = np.linspace(xmin, xmax, bins)
        return centers, hist, "hist fallback/no act quantizer"


def activation_range_item(output):
    with torch.no_grad():
        x = output.detach().float()
        finite = x[torch.isfinite(x)]
        if finite.numel() == 0:
            return {"min": 0.0, "max": 0.0, "numel": 0}
        return {
            "min": float(finite.min().item()),
            "max": float(finite.max().item()),
            "numel": int(finite.numel()),
        }


def activation_hist_item(output, hist_range, bins=HIST_BINS, note="shared-bin activation histogram"):
    with torch.no_grad():
        x = output.detach().float()
        finite = x[torch.isfinite(x)]
        if finite.numel() == 0:
            return {
                "values": np.array([0.0], dtype=np.float64),
                "counts": np.array([0], dtype=np.int64),
                "note": "empty",
                "numel": 0,
                "nonzero_bins": 0,
                "hist_range": (0.0, 0.0),
                "bins": bins,
            }

        xmin, xmax = hist_range
        xmin = float(xmin)
        xmax = float(xmax)
        if xmin == xmax:
            xmin -= 0.5
            xmax += 0.5

        hist = torch.histc(finite, bins=bins, min=xmin, max=xmax).cpu().numpy().astype(np.int64)
        edges = np.linspace(xmin, xmax, bins + 1, dtype=np.float64)
        centers = (edges[:-1] + edges[1:]) * 0.5
        centers, hist = maybe_skip_zero_bins(centers, hist)
        return {
            "values": centers,
            "counts": hist,
            "note": f"{note}, bins={bins}",
            "numel": int(finite.numel()),
            "nonzero_bins": int(np.count_nonzero(hist)),
            "hist_range": (xmin, xmax),
            "bins": bins,
        }


def activation_values_item(output):
    with torch.no_grad():
        x = output.detach().float()
        finite = x[torch.isfinite(x)]
        if finite.numel() == 0:
            return np.array([], dtype=np.float32)
        return finite.reshape(-1).cpu().numpy().astype(np.float32, copy=False)


def capture_first_block_grid_counts(model, image_tensor):
    block = get_first_nafblock(model)
    stats = {}
    hooks = []

    def make_hook(layer_name, module):
        def hook(_module, _inputs, output):
            if isinstance(output, (tuple, list)):
                return
            values, counts, note = quant_grid_count(output, module)
            stats[layer_name] = {
                "values": values,
                "counts": counts,
                "note": note,
                "numel": int(counts.sum()),
                "nonzero_grids": int(np.count_nonzero(counts)),
            }

        return hook

    for layer_name in FIRST_NAFBLOCK_LAYERS:
        module = get_nested_module(block, layer_name)
        if not isinstance(module, QuantModule):
            print(f"skip {layer_name}: not QuantModule ({type(module).__name__})")
            continue
        hooks.append(module.register_forward_hook(make_hook(layer_name, module)))

    with torch.no_grad():
        model(image_tensor)

    for hook in hooks:
        hook.remove()

    missing = [name for name in FIRST_NAFBLOCK_LAYERS if name not in stats]
    if missing:
        print(f"warning: missing layer outputs: {missing}")
    return stats


def capture_quant_first_block_ranges(model, image_tensor):
    block = get_first_nafblock(model)
    stats = {}
    hooks = []

    def make_hook(layer_name):
        def hook(_module, _inputs, output):
            if isinstance(output, (tuple, list)):
                return
            stats[layer_name] = activation_range_item(output)

        return hook

    for layer_name in FIRST_NAFBLOCK_LAYERS:
        module = get_nested_module(block, layer_name)
        if not isinstance(module, QuantModule):
            print(f"skip {layer_name}: not QuantModule ({type(module).__name__})")
            continue
        hooks.append(module.register_forward_hook(make_hook(layer_name)))

    with torch.no_grad():
        model(image_tensor)

    for hook in hooks:
        hook.remove()

    missing = [name for name in FIRST_NAFBLOCK_LAYERS if name not in stats]
    if missing:
        print(f"warning: missing layer ranges: {missing}")
    return stats


def capture_quant_first_block_hist_counts(model, image_tensor, hist_ranges, bins=HIST_BINS, note="dequant activation hist"):
    block = get_first_nafblock(model)
    stats = {}
    hooks = []

    def make_hook(layer_name):
        def hook(_module, _inputs, output):
            if isinstance(output, (tuple, list)):
                return
            stats[layer_name] = activation_hist_item(output, hist_ranges[layer_name], bins=bins, note=note)

        return hook

    for layer_name in FIRST_NAFBLOCK_LAYERS:
        module = get_nested_module(block, layer_name)
        if not isinstance(module, QuantModule):
            print(f"skip {layer_name}: not QuantModule ({type(module).__name__})")
            continue
        hooks.append(module.register_forward_hook(make_hook(layer_name)))

    with torch.no_grad():
        model(image_tensor)

    for hook in hooks:
        hook.remove()

    missing = [name for name in FIRST_NAFBLOCK_LAYERS if name not in stats]
    if missing:
        print(f"warning: missing layer histograms: {missing}")
    return stats


def capture_quant_first_block_values(model, image_tensor):
    block = get_first_nafblock(model)
    values = {}
    hooks = []

    def make_hook(layer_name):
        def hook(_module, _inputs, output):
            if isinstance(output, (tuple, list)):
                return
            values[layer_name] = activation_values_item(output)

        return hook

    for layer_name in FIRST_NAFBLOCK_LAYERS:
        module = get_nested_module(block, layer_name)
        if not isinstance(module, QuantModule):
            print(f"skip {layer_name}: not QuantModule ({type(module).__name__})")
            continue
        hooks.append(module.register_forward_hook(make_hook(layer_name)))

    with torch.no_grad():
        model(image_tensor)

    for hook in hooks:
        hook.remove()

    missing = [name for name in FIRST_NAFBLOCK_LAYERS if name not in values]
    if missing:
        print(f"warning: missing layer values: {missing}")
    return values


def replay_float_first_block(model, image_tensor, record):
    with torch.no_grad():
        inp = model.check_image_size(image_tensor)
        block_in = model.intro(inp)
        block = get_first_nafblock(model)

        x = block.norm1(block_in)
        record("norm1", x)

        x = block.conv1(x)
        record("conv1", x)

        x = block.conv2(x)
        record("conv2", x)

        x = block.sg(x)
        record("sg1", x)

        sca0 = block.sca[0](x)
        record("sca.0", sca0)

        sca1 = block.sca[1](sca0)
        record("sca.1", sca1)

        x = x * sca1
        record("mul_att", x)

        x = block.conv3(x)
        record("conv3", x)

        x = block.dropout1(x)
        y = block_in + x * block.beta
        record("add_block1", y)

        x = block.norm2(y)
        record("norm2", x)

        x = block.conv4(x)
        record("conv4", x)

        x = block.sg(x)
        record("sg2", x)

        x = block.conv5(x)
        record("conv5", x)

        x = block.dropout2(x)
        out = y + x * block.gamma
        record("add_block2", out)


def capture_float_first_block_ranges(model, image_tensor):
    stats = {}

    def record(layer_name, output):
        stats[layer_name] = activation_range_item(output)

    replay_float_first_block(model, image_tensor, record)
    return stats


def capture_float_first_block_hist_counts(model, image_tensor, hist_ranges, bins=HIST_BINS):
    stats = {}

    def record(layer_name, output):
        stats[layer_name] = activation_hist_item(
            output,
            hist_ranges[layer_name],
            bins=bins,
            note="float activation hist",
        )

    replay_float_first_block(model, image_tensor, record)
    return stats


def capture_float_first_block_values(model, image_tensor):
    values = {}

    def record(layer_name, output):
        values[layer_name] = activation_values_item(output)

    replay_float_first_block(model, image_tensor, record)
    return values


def merge_hist_ranges(all_ranges):
    merged = {}
    for layer_name in FIRST_NAFBLOCK_LAYERS:
        mins = []
        maxs = []
        for variant_ranges in all_ranges.values():
            item = variant_ranges.get(layer_name)
            if item is None or item.get("numel", 0) == 0:
                continue
            mins.append(item["min"])
            maxs.append(item["max"])
        if not mins:
            continue
        xmin = float(min(mins))
        xmax = float(max(maxs))
        if xmin == xmax:
            xmin -= 0.5
            xmax += 0.5
        pad = (xmax - xmin) * 0.02
        merged[layer_name] = (xmin - pad, xmax + pad)
    return merged


def build_error_hist_stats(float_values, quant_values_by_variant, bins=ERROR_BINS):
    error_values_by_layer = {}
    for layer_name in FIRST_NAFBLOCK_LAYERS:
        ref = float_values.get(layer_name)
        if ref is None or ref.size == 0:
            continue
        layer_errors = {}
        for variant, quant_values in quant_values_by_variant.items():
            q = quant_values.get(layer_name)
            if q is None or q.size == 0:
                continue
            if q.shape != ref.shape:
                print(f"warning: skip error {variant}/{layer_name}, shape mismatch: {q.shape} vs {ref.shape}")
                continue
            layer_errors[variant] = q - ref
        if layer_errors:
            error_values_by_layer[layer_name] = layer_errors

    error_stats = {variant: {} for variant in quant_values_by_variant}
    for layer_name, layer_errors in error_values_by_layer.items():
        all_err = np.concatenate([err[np.isfinite(err)] for err in layer_errors.values()])
        if all_err.size == 0:
            continue
        xmin = float(all_err.min())
        xmax = float(all_err.max())
        if xmin == xmax:
            xmin -= 0.5
            xmax += 0.5
        # Use symmetric x-axis around zero so positive/negative errors are visually comparable.
        absmax = max(abs(xmin), abs(xmax))
        if absmax < 1e-12:
            absmax = 1e-12
        hist_range = (-absmax, absmax)
        edges = np.linspace(hist_range[0], hist_range[1], bins + 1, dtype=np.float64)
        centers = (edges[:-1] + edges[1:]) * 0.5

        for variant, err in layer_errors.items():
            err = err[np.isfinite(err)]
            counts, _ = np.histogram(err, bins=edges)
            centers_kept, counts_kept = maybe_skip_zero_bins(centers, counts.astype(np.int64))
            error_stats[variant][layer_name] = {
                "values": centers_kept,
                "counts": counts_kept,
                "note": f"{variant}-float error hist, bins={bins}",
                "numel": int(err.size),
                "nonzero_bins": int(np.count_nonzero(counts_kept)),
                "mean": float(err.mean()) if err.size else 0.0,
                "mae": float(np.mean(np.abs(err))) if err.size else 0.0,
                "max_abs": float(np.max(np.abs(err))) if err.size else 0.0,
                "hist_range": hist_range,
                "bins": bins,
            }

    return error_stats


def save_layer_csv(stats, out_dir, variant):
    csv_dir = out_dir / variant
    csv_dir.mkdir(parents=True, exist_ok=True)
    for layer_name, item in stats.items():
        safe = layer_name.replace(".", "_")
        arr = np.stack([item["values"], item["counts"]], axis=1)
        path = csv_dir / f"{safe}_activation_hist.csv"
        np.savetxt(path, arr, delimiter=",", header="activation_value,count", comments="")
        print("saved", path)


def save_error_csv(error_stats, out_dir):
    err_dir = out_dir / "error_vs_float"
    for variant, stats in error_stats.items():
        csv_dir = err_dir / variant
        csv_dir.mkdir(parents=True, exist_ok=True)
        for layer_name, item in stats.items():
            safe = layer_name.replace(".", "_")
            arr = np.stack([item["values"], item["counts"]], axis=1)
            path = csv_dir / f"{safe}_error_hist.csv"
            np.savetxt(path, arr, delimiter=",", header="activation_error,count", comments="")
            print("saved", path)


def plot_stats(all_stats, task, variants, image_name, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [v.lower() for v in variants]
    names = [
        name for name in FIRST_NAFBLOCK_LAYERS
        if any(name in all_stats.get(variant, {}) for variant in variants)
    ]
    ncols = 3
    nrows = int(np.ceil(len(names) / ncols))
    panel_w, panel_h = 610, 410
    margin_top = 110
    canvas = np.full((margin_top + nrows * panel_h + 40, ncols * panel_w + 40, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "First NAFBlock activation histogram (shared bins)", (30, 42), font, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"task={task}, variants={','.join(variants)}, image={image_name}", (30, 78), font, 0.65, (0, 0, 0), 1, cv2.LINE_AA)

    colors = {
        "float": (0, 0, 0),
        "w8a8": (220, 90, 40),
        "mode": (40, 80, 220),
        "w8a16": (40, 150, 70),
    }

    def draw_one(ax_rect, layer_name):
        x0, y0, x1, y1 = ax_rect
        layer_items = {
            variant: all_stats[variant][layer_name]
            for variant in variants
            if layer_name in all_stats.get(variant, {})
        }
        if not layer_items:
            return
        prepared = {}
        xs = []
        ys = []
        for variant, item in layer_items.items():
            values = item["values"]
            counts = item["counts"].astype(np.float64)
            finite = np.isfinite(values) & np.isfinite(counts)
            values = values[finite]
            counts = counts[finite]
            if values.size == 0:
                continue
            prepared[variant] = (values, counts, item)
            xs.append(values)
            ys.append(counts)
        if not prepared:
            return
        all_x = np.concatenate(xs)
        all_y = np.concatenate(ys)
        xmin, xmax = float(all_x.min()), float(all_x.max())
        ymax = float(all_y.max())
        if xmin == xmax:
            xmin -= 1.0
            xmax += 1.0
        if ymax <= 0:
            ymax = 1.0
        xpad = (xmax - xmin) * 0.06
        xmin -= xpad
        xmax += xpad
        ymax *= 1.15

        plot_x0, plot_y0 = x0 + 76, y0 + 82
        plot_x1, plot_y1 = x1 - 24, y1 - 58

        cv2.rectangle(canvas, (plot_x0, plot_y0), (plot_x1, plot_y1), (25, 25, 25), 1)
        cv2.putText(canvas, layer_name, (x0 + 18, y0 + 26), font, 0.62, (0, 0, 0), 1, cv2.LINE_AA)

        legend_scale = 0.39
        legend_y = y0 + 50
        for legend_i, variant in enumerate(variants):
            if variant not in prepared:
                continue
            _, _, item = prepared[variant]
            color = colors.get(variant, (80, 80, 80))
            text = f"{variant}: {item['nonzero_bins']} bins, {item['note'].split(',')[-1].strip()}"
            text_size = cv2.getTextSize(text, font, legend_scale, 1)[0]
            text_x = max(x0 + 18, x1 - text_size[0] - 18)
            yy = legend_y + legend_i * 18
            cv2.line(canvas, (text_x - 28, yy - 4), (text_x - 8, yy - 4), color, 3, cv2.LINE_AA)
            cv2.putText(canvas, text, (text_x, yy), font, legend_scale, color, 1, cv2.LINE_AA)

        def map_xy(x, y):
            px = plot_x0 + (x - xmin) / (xmax - xmin) * (plot_x1 - plot_x0)
            py = plot_y1 - y / ymax * (plot_y1 - plot_y0)
            return np.stack([px, py], axis=-1).astype(np.int32)

        for xv in np.linspace(xmin, xmax, 5):
            p0 = map_xy(np.array([xv]), np.array([0.0]))[0]
            p1 = map_xy(np.array([xv]), np.array([ymax]))[0]
            cv2.line(canvas, tuple(p0), tuple(p1), (230, 230, 230), 1)
            cv2.putText(canvas, f"{xv:.2g}", (p0[0] - 22, plot_y1 + 22), font, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
        for yv in np.linspace(0, ymax, 5):
            p0 = map_xy(np.array([xmin]), np.array([yv]))[0]
            p1 = map_xy(np.array([xmax]), np.array([yv]))[0]
            cv2.line(canvas, tuple(p0), tuple(p1), (230, 230, 230), 1)
            cv2.putText(canvas, f"{yv:.1g}", (x0 + 6, p0[1] + 4), font, 0.36, (80, 80, 80), 1, cv2.LINE_AA)

        draw_order = [variant for variant in variants if variant != "float"]
        if "float" in variants:
            draw_order.append("float")

        for variant in draw_order:
            if variant not in prepared:
                continue
            values, counts, _item = prepared[variant]
            color = colors.get(variant, (80, 80, 80))
            pts = map_xy(values, counts).reshape(-1, 1, 2)
            draw_polyline_alpha(canvas, pts, color)

        cv2.putText(canvas, "activation value", (plot_x0 + 150, y1 - 18), font, 0.44, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, "count", (x0 + 12, plot_y0 - 10), font, 0.44, (0, 0, 0), 1, cv2.LINE_AA)

    for i, layer_name in enumerate(names):
        r = i // ncols
        c = i % ncols
        x0 = 20 + c * panel_w
        y0 = margin_top + r * panel_h
        draw_one((x0, y0, x0 + panel_w - 18, y0 + panel_h - 18), layer_name)

    variant_tag = "_".join(variants)
    out_png = out_dir / f"{image_name}_{task}_{variant_tag}_first_nafblock_activation_hist.png"
    cv2.imwrite(str(out_png), canvas)
    print("saved", out_png)
    return out_png


def plot_error_stats(error_stats, task, variants, image_name, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [v.lower() for v in variants if v.lower() != "float"]
    names = [
        name for name in FIRST_NAFBLOCK_LAYERS
        if any(name in error_stats.get(variant, {}) for variant in variants)
    ]
    if not names:
        print("warning: no error stats to plot")
        return None

    ncols = 3
    nrows = int(np.ceil(len(names) / ncols))
    panel_w, panel_h = 610, 410
    margin_top = 110
    canvas = np.full((margin_top + nrows * panel_h + 40, ncols * panel_w + 40, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "First NAFBlock activation error histogram vs float", (30, 42), font, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"task={task}, error=quant_activation-float_activation, image={image_name}", (30, 78), font, 0.65, (0, 0, 0), 1, cv2.LINE_AA)

    colors = {
        "w8a8": (220, 90, 40),
        "mode": (40, 80, 220),
        "w8a16": (40, 150, 70),
    }

    def draw_one(ax_rect, layer_name):
        x0, y0, x1, y1 = ax_rect
        layer_items = {
            variant: error_stats[variant][layer_name]
            for variant in variants
            if layer_name in error_stats.get(variant, {})
        }
        if not layer_items:
            return

        prepared = {}
        xs = []
        ys = []
        for variant, item in layer_items.items():
            values = item["values"]
            counts = item["counts"].astype(np.float64)
            finite = np.isfinite(values) & np.isfinite(counts)
            values = values[finite]
            counts = counts[finite]
            if values.size == 0:
                continue
            prepared[variant] = (values, counts, item)
            xs.append(values)
            ys.append(counts)
        if not prepared:
            return

        all_x = np.concatenate(xs)
        all_y = np.concatenate(ys)
        xmin, xmax = float(all_x.min()), float(all_x.max())
        ymax = float(all_y.max())
        if xmin == xmax:
            xmin -= 1.0
            xmax += 1.0
        if ymax <= 0:
            ymax = 1.0
        xpad = (xmax - xmin) * 0.06
        xmin -= xpad
        xmax += xpad
        ymax *= 1.15

        plot_x0, plot_y0 = x0 + 76, y0 + 82
        plot_x1, plot_y1 = x1 - 24, y1 - 58

        cv2.rectangle(canvas, (plot_x0, plot_y0), (plot_x1, plot_y1), (25, 25, 25), 1)
        cv2.putText(canvas, layer_name, (x0 + 18, y0 + 26), font, 0.62, (0, 0, 0), 1, cv2.LINE_AA)

        legend_scale = 0.37
        legend_y = y0 + 50
        for legend_i, variant in enumerate(variants):
            if variant not in prepared:
                continue
            _, _, item = prepared[variant]
            color = colors.get(variant, (80, 80, 80))
            text = f"{variant}: MAE={item['mae']:.3g}, max={item['max_abs']:.3g}"
            text_size = cv2.getTextSize(text, font, legend_scale, 1)[0]
            text_x = max(x0 + 18, x1 - text_size[0] - 18)
            yy = legend_y + legend_i * 18
            cv2.line(canvas, (text_x - 28, yy - 4), (text_x - 8, yy - 4), color, 2, cv2.LINE_AA)
            cv2.putText(canvas, text, (text_x, yy), font, legend_scale, color, 1, cv2.LINE_AA)

        def map_xy(x, y):
            px = plot_x0 + (x - xmin) / (xmax - xmin) * (plot_x1 - plot_x0)
            py = plot_y1 - y / ymax * (plot_y1 - plot_y0)
            return np.stack([px, py], axis=-1).astype(np.int32)

        # zero-error reference line
        if xmin < 0 < xmax:
            p0 = map_xy(np.array([0.0]), np.array([0.0]))[0]
            p1 = map_xy(np.array([0.0]), np.array([ymax]))[0]
            cv2.line(canvas, tuple(p0), tuple(p1), (160, 160, 160), 1, cv2.LINE_AA)

        for xv in np.linspace(xmin, xmax, 5):
            p0 = map_xy(np.array([xv]), np.array([0.0]))[0]
            p1 = map_xy(np.array([xv]), np.array([ymax]))[0]
            cv2.line(canvas, tuple(p0), tuple(p1), (230, 230, 230), 1)
            cv2.putText(canvas, f"{xv:.2g}", (p0[0] - 22, plot_y1 + 22), font, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
        for yv in np.linspace(0, ymax, 5):
            p0 = map_xy(np.array([xmin]), np.array([yv]))[0]
            p1 = map_xy(np.array([xmax]), np.array([yv]))[0]
            cv2.line(canvas, tuple(p0), tuple(p1), (230, 230, 230), 1)
            cv2.putText(canvas, f"{yv:.1g}", (x0 + 6, p0[1] + 4), font, 0.36, (80, 80, 80), 1, cv2.LINE_AA)

        for variant in variants:
            if variant not in prepared:
                continue
            values, counts, _item = prepared[variant]
            color = colors.get(variant, (80, 80, 80))
            pts = map_xy(values, counts).reshape(-1, 1, 2)
            draw_polyline_alpha(canvas, pts, color)

        cv2.putText(canvas, "activation error", (plot_x0 + 150, y1 - 18), font, 0.44, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, "count", (x0 + 12, plot_y0 - 10), font, 0.44, (0, 0, 0), 1, cv2.LINE_AA)

    for i, layer_name in enumerate(names):
        r = i // ncols
        c = i % ncols
        x0 = 20 + c * panel_w
        y0 = margin_top + r * panel_h
        draw_one((x0, y0, x0 + panel_w - 18, y0 + panel_h - 18), layer_name)

    variant_tag = "_".join(variants)
    out_png = out_dir / f"{image_name}_{task}_{variant_tag}_first_nafblock_activation_error_vs_float.png"
    cv2.imwrite(str(out_png), canvas)
    print("saved", out_png)
    return out_png


def normalize_variants(model_variants):
    if isinstance(model_variants, str):
        model_variants = [model_variants]
    variants = []
    for variant in model_variants:
        variant = variant.lower()
        if variant in {"float", "fp32", "fp"}:
            variant = "float"
        elif variant in {"mode", "two_level", "w8a8_mode", "w8a8+mode"}:
            variant = "mode"
        elif variant in {"w8a8", "uniform"}:
            variant = "w8a8"
        elif variant in {"w8a16", "a16"}:
            variant = "w8a16"
        else:
            raise KeyError("MODEL_VARIANTS must contain only: 'float', 'w8a8', 'mode', 'w8a16'")
        if variant not in variants:
            variants.append(variant)
    return variants


def main(image_path, model_task, model_variants):
    model_task = model_task.lower()
    model_variants = normalize_variants(model_variants)
    if model_task not in TASK_OPT_PATHS:
        raise KeyError(f"MODEL_TASK must be one of {list(TASK_OPT_PATHS)}")

    opt = parse(str(TASK_OPT_PATHS[model_task]), is_train=False)
    opt["dist"] = False
    image_tensor, image_name = read_image_as_tensor(image_path)

    out_dir = OUT_ROOT / model_task / "_".join(model_variants) / image_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"image: {image_path}")
    print(f"task: {model_task}")
    print(f"variants: {model_variants}")
    print(f"output: {out_dir}")

    print("\nPass 1/2: collect shared histogram ranges")
    all_ranges = {}
    for variant in model_variants:
        print(f"\nCollect range: {variant}")
        if variant == "float":
            print("model label: Float")
            print(f"ckpt: {opt['path']['pretrain_network_g']}")
            model = load_float_model(opt)
            all_ranges[variant] = capture_float_first_block_ranges(model, image_tensor)
        else:
            job = select_model_job(model_task, variant)
            print(f"model label: {job['label']}")
            print(f"ckpt: {job['ckpt']}")
            model = load_quant_model(
                opt,
                job["ckpt"],
                wq_bits=job.get("wq_bits", 8),
                aq_bits=job.get("aq_bits", 8),
                two_level=job.get("two_level", False),
            )
            all_ranges[variant] = capture_quant_first_block_ranges(model, image_tensor)
        del model
        torch.cuda.empty_cache()

    hist_ranges = merge_hist_ranges(all_ranges)
    if not hist_ranges:
        raise RuntimeError("No activation ranges were collected.")

    print("\nPass 2/2: draw activation histograms with shared bins")
    all_stats = {}
    for variant in model_variants:
        print(f"\nRun variant: {variant}")
        if variant == "float":
            print("model label: Float")
            print(f"ckpt: {opt['path']['pretrain_network_g']}")
            model = load_float_model(opt)
            all_stats[variant] = capture_float_first_block_hist_counts(
                model,
                image_tensor,
                hist_ranges,
                bins=HIST_BINS,
            )
        else:
            job = select_model_job(model_task, variant)
            print(f"model label: {job['label']}")
            print(f"ckpt: {job['ckpt']}")
            model = load_quant_model(
                opt,
                job["ckpt"],
                wq_bits=job.get("wq_bits", 8),
                aq_bits=job.get("aq_bits", 8),
                two_level=job.get("two_level", False),
            )
            all_stats[variant] = capture_quant_first_block_hist_counts(
                model,
                image_tensor,
                hist_ranges,
                bins=HIST_BINS,
                note="dequant activation hist",
            )
        del model
        torch.cuda.empty_cache()
        save_layer_csv(all_stats[variant], out_dir, variant)

    plot_stats(all_stats, model_task, model_variants, image_name, out_dir)

    error_variants = [variant for variant in model_variants if variant != "float"]
    if "float" in model_variants and error_variants:
        print("\nPass 3/3: draw activation error histograms against float")
        print("\nCollect float reference activations")
        model = load_float_model(opt)
        float_values = capture_float_first_block_values(model, image_tensor)
        del model
        torch.cuda.empty_cache()

        quant_values_by_variant = {}
        for variant in error_variants:
            print(f"\nCollect error activations: {variant}")
            job = select_model_job(model_task, variant)
            print(f"model label: {job['label']}")
            print(f"ckpt: {job['ckpt']}")
            model = load_quant_model(
                opt,
                job["ckpt"],
                wq_bits=job.get("wq_bits", 8),
                aq_bits=job.get("aq_bits", 8),
                two_level=job.get("two_level", False),
            )
            quant_values_by_variant[variant] = capture_quant_first_block_values(model, image_tensor)
            del model
            torch.cuda.empty_cache()

        error_stats = build_error_hist_stats(float_values, quant_values_by_variant, bins=ERROR_BINS)
        save_error_csv(error_stats, out_dir)
        plot_error_stats(error_stats, model_task, error_variants, image_name, out_dir)


if __name__ == "__main__":
    # 1. 模型任务：'gopro' / 'denoise' / 'lowlight'
    MODEL_TASK = "lowlight"

    # 2. 图片选择：默认从
    #    analysis_outputs/visual_compare_quant/{IMAGE_TASK}/idxXXXX_*/Input.png
    #    自动找图。一般 IMAGE_TASK 跟 MODEL_TASK 保持一致即可。
    IMAGE_TASK = MODEL_TASK
    IMAGE_INDEX = 0

    # 如果想手动指定任意单张图，就填完整路径；不用时保持 None。
    IMAGE_PATH_OVERRIDE = None

    IMAGE_PATH = resolve_input_image_path(
        image_task=IMAGE_TASK,
        image_index=IMAGE_INDEX,
        image_path_override=IMAGE_PATH_OVERRIDE,
    )

    # 3. 模型变体：可以画一个、两个、三个或四个。
    #    float -> full precision NAFNet
    #    w8a8 -> uniform W8A8
    #    mode -> two-level / mode W8A8
    #    w8a16 -> uniform W8A16
    MODEL_VARIANTS = ["float", "w8a8", "mode", "w8a16"]

    main(
        image_path=IMAGE_PATH,
        model_task=MODEL_TASK,
        model_variants=MODEL_VARIANTS,
    )

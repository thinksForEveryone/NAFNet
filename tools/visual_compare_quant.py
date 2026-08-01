import sys
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.append('/home/cht/NAFNet/NAFNetMain')

from basicsr.data import create_dataset
from basicsr.metrics import calculate_psnr, calculate_ssim
from basicsr.models.archs.NAFNet_arch import NAFNetLocal
from basicsr.utils import imwrite, tensor2img
from basicsr.utils.options import parse
from quant.adaptive_rounding import AdaRoundQuantizer
from quant.quant_layer import QuantModule, UniformAffineQuantizer
from quant.quant_model import QuantModel

ROOT = Path('/home/cht/NAFNet/NAFNetMain')

TASK_OPT_PATHS = {
    'gopro': ROOT / 'options/test/GoPro/NAFNet-width32-quant.yml',
    'denoise': ROOT / 'options/test/Denoise/NAFNet-width32-quant.yml',
    'lowlight': ROOT / 'options/test/LowLight/NAFNet-width32-quant.yml',
}

MODEL_JOB_PRESETS = {
    'gopro': [
        {
            'label': 'GoPro W8A8',
            'ckpt': ROOT / 'experiments_quant/NAFNet-GoPro-width32-quant_0703_w8a8_addBlock/qnafnet_w8a8_uniform_0703_w8a8_addBlock.pth',
            'wq_bits': 8,
            'aq_bits': 8,
            'two_level': False,
        },
        {
            'label': 'GoPro W8A16',
            'ckpt': ROOT / 'experiments_quant/NAFNet-GoPro-width32-quant_0703_w8a16_addBlock/qnafnet_w8a8_uniform_0703_w8a16_addBlock.pth',
            'wq_bits': 8,
            'aq_bits': 16,
            'two_level': False,
        },
        {
            'label': 'GoPro W8A8+mode',
            'ckpt': ROOT / 'experiments_quant/NAFNet-GoPro-width32-quant_0704_w8a8_mode_addBlock/qnafnet_w8a8_two_level_0704_w8a8_mode_addBlock.pth',
            'wq_bits': 8,
            'aq_bits': 8,
            'two_level': True,
        },
    ],
    'denoise': [
        {
            'label': 'Denoise W8A8 two-level',
            'ckpt': ROOT / 'experiments_quant/NAFNet-denoise-width32-quant_denoise_sidd_w8a8_addBlock/qnafnet_w8a8_two_level_denoise_sidd_w8a8_addBlock.pth',
            'wq_bits': 8,
            'aq_bits': 8,
            'two_level': True,
        },
        {
            'label': 'Denoise W8A8 uniform',
            'ckpt': ROOT / 'experiments_quant/NAFNet-denoise-width32-quant_denoise_sidd_w8a8_uniform_addBlock/qnafnet_w8a8_uniform_denoise_sidd_w8a8_uniform_addBlock.pth',
            'wq_bits': 8,
            'aq_bits': 8,
            'two_level': False,
        },
        {
            'label': 'Denoise W8A16 uniform',
            'ckpt': ROOT / 'experiments_quant/NAFNet-denoise-width32-quant_denoise_sidd_w8a16_uniform_addBlock/qnafnet_w8a8_uniform_denoise_sidd_w8a16_uniform_addBlock.pth',
            'wq_bits': 8,
            'aq_bits': 16,
            'two_level': False,
        },
    ],
    'lowlight': [
        {
            'label': 'LowLight W8A8 two-level',
            'ckpt': ROOT / 'experiments_quant/NAFNet-lowlight-width32-quant_LowLight_w8a8_addBlock/qnafnet_w8a8_two_level_LowLight_w8a8_addBlock.pth',
            'wq_bits': 8,
            'aq_bits': 8,
            'two_level': True,
        },
        {
            'label': 'LowLight W8A8 uniform',
            'ckpt': ROOT / 'experiments_quant/NAFNet-lowlight-width32-quant_LowLight_w8a8_uniform_addBlock/qnafnet_w8a8_uniform_LowLight_w8a8_uniform_addBlock.pth',
            'wq_bits': 8,
            'aq_bits': 8,
            'two_level': False,
        },
        {
            'label': 'LowLight W8A16 uniform',
            'ckpt': ROOT / 'experiments_quant/NAFNet-lowlight-width32-quant_LowLight_w8a16_uniform_addBlock/qnafnet_w8a8_uniform_LowLight_w8a16_uniform_addBlock.pth',
            'wq_bits': 8,
            'aq_bits': 16,
            'two_level': False,
        },
    ],
}


def load_float_model(opt):
    net_opt = deepcopy(opt['network_g'])
    net_opt.pop('type')
    model = NAFNetLocal(**net_opt)
    ckpt = torch.load(opt['path']['pretrain_network_g'], map_location='cpu')
    model.load_state_dict(ckpt['params'], strict=True)
    model.cuda().eval()
    return model


def register_missing_checkpoint_keys(model, checkpoint):
    model_keys = set(model.state_dict().keys())
    for key, value in checkpoint.items():
        if key in model_keys:
            continue
        parts = key.split('.')
        parent_keys, attr_name = parts[:-1], parts[-1]
        module = model
        for pk in parent_keys:
            module = getattr(module, pk)
        if hasattr(module, attr_name):
            delattr(module, attr_name)
        if 'alpha' in attr_name:
            module.register_parameter(attr_name, torch.nn.Parameter(torch.zeros_like(value)))
        else:
            module.register_buffer(attr_name, torch.zeros_like(value))


def remap_legacy_checkpoint_keys(checkpoint):
    remapped = {}
    for key, value in checkpoint.items():
        key = key.replace('.beta.', '.add_block1.')
        key = key.replace('.gamma.', '.add_block2.')
        if key in remapped:
            raise KeyError(f'Duplicate checkpoint key after legacy remap: {key}')
        remapped[key] = value
    return remapped


def prepare_adaround_modules(model):
    for module in model.modules():
        if hasattr(module, 'org_weight') and module.org_weight is not None:
            module.weight_quantizer = AdaRoundQuantizer(
                uaq=module.weight_quantizer,
                weight_tensor=module.org_weight.data,
                round_mode='learned_hard_sigmoid',
            )


def disable_missing_activation_quantizers(model):
    disabled = []
    for name, module in model.named_modules():
        if not isinstance(module, QuantModule):
            continue
        if module.act_quantizer.delta is None:
            module.disable_act_quant = True
            disabled.append(name)
    if disabled:
        preview = ', '.join(disabled[:12])
        suffix = ', ...' if len(disabled) > 12 else ''
        print(f'Disabled activation quantization without checkpoint delta '
              f'for {len(disabled)} modules: {preview}{suffix}')


def load_quant_model(opt, ckpt_path, wq_bits=8, aq_bits=8, two_level=False):
    ckpt_path = Path(ckpt_path)
    net_opt = deepcopy(opt['network_g'])
    net_opt.pop('type')
    float_backbone = NAFNetLocal(**net_opt)
    pretrained = torch.load(opt['path']['pretrain_network_g'], map_location='cpu')['params']
    float_backbone.load_state_dict(pretrained, strict=True)

    wq_params = {
        'n_bits': wq_bits,
        'symmetric': True,
        'channel_wise': True,
        'scale_method': 'mse',
        'inited': True,
    }
    aq_params = {
        'n_bits': aq_bits,
        'symmetric': True,
        'channel_wise': False,
        'scale_method': 'mse',
        'leaf_param': True,
        'inited': True,
        'two_level': two_level,
    }
    wq_ln_params = {
        'n_bits': wq_bits,
        'symmetric': True,
        'channel_wise': False,
        'scale_method': 'mse',
        'inited': True,
    }
    model = QuantModel(
        model=float_backbone,
        weight_quant_params=wq_params,
        act_quant_params=aq_params,
        wq_ln_params=wq_ln_params,
        enc_blk_nums=opt['network_g']['enc_blk_nums'],
        middle_blk_num=1,
        dec_blk_nums=opt['network_g']['dec_blk_nums'],
    )
    for name, module in model.named_modules():
        if isinstance(module, UniformAffineQuantizer):
            module.layer_name = name

    model.set_quant_state(weight_quant=True, act_quant=True)
    prepare_adaround_modules(model)
    checkpoint = torch.load(str(ckpt_path), map_location='cuda')
    checkpoint = remap_legacy_checkpoint_keys(checkpoint)
    register_missing_checkpoint_keys(model, checkpoint)
    model.load_state_dict(checkpoint, strict=True)
    disable_missing_activation_quantizers(model)
    for module in model.modules():
        if isinstance(module, AdaRoundQuantizer):
            module.soft_targets = False
    model.cuda().eval()
    return model


def pick_dataset_opt(opt, dataset_phase=None, dataset_overrides=None):
    dataset_overrides = dataset_overrides or {}
    if dataset_phase is not None:
        if dataset_phase not in opt['datasets']:
            raise KeyError(f'{dataset_phase} not found in opt["datasets"]. '
                           f'Available: {list(opt["datasets"])}')
        dataset_opt = deepcopy(opt['datasets'][dataset_phase])
    else:
        dataset_opt = None
        for phase, candidate in sorted(opt['datasets'].items()):
            if 'train' not in phase:
                dataset_opt = deepcopy(candidate)
                break
        if dataset_opt is None:
            raise RuntimeError('No non-train dataset found in options')

    dataset_opt['phase'] = 'val'
    for key, value in dataset_overrides.items():
        if value is not None:
            dataset_opt[key] = str(value) if isinstance(value, Path) else value
    return dataset_opt


def build_indices(dataset_len, sample_indices=None, num_images=1, start_index=0, index_stride=1):
    if sample_indices is not None:
        indices = list(sample_indices)
    else:
        indices = [start_index + i * index_stride for i in range(num_images)]
    bad = [idx for idx in indices if idx < 0 or idx >= dataset_len]
    if bad:
        raise IndexError(f'Invalid sample indices {bad}; valid range is [0, {dataset_len - 1}]')
    return indices


def get_sample(dataset, index):
    data = dataset[index]
    lq = data['lq'].unsqueeze(0).cuda()
    gt = data['gt'].unsqueeze(0).cuda()
    lq_path = data.get('lq_path', f'sample_{index:06d}')
    sample_name = Path(lq_path).stem
    return sample_name, lq, gt, lq_path, data.get('gt_path', None)


def run_model(model, lq):
    with torch.no_grad():
        out = model(lq)
    return out.clamp(0, 1)


def safe_name(name):
    return str(name).replace('+', 'plus').replace('/', '_').replace(' ', '_')


def save_panel(images, labels, out_path, ncols=2, gap=16):
    tiles = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    for img, label in zip(images, labels):
        tile = img.copy()
        h, w = tile.shape[:2]
        label_lines = str(label).split('\n')
        font_scale = min(max(0.45, w / 1350), 0.68)
        thickness = 1
        max_text_width = max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in label_lines)
        while max_text_width > w - 20 and font_scale > 0.25:
            font_scale -= 0.03
            max_text_width = max(cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in label_lines)

        text_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in label_lines]
        line_h = max(size[1] for size in text_sizes) + 8
        bar_h = max(34, h // 24, line_h * len(label_lines) + 10)
        bar = np.full((bar_h, w, 3), 255, dtype=np.uint8)
        start_y = (bar_h - line_h * len(label_lines)) // 2
        for line_i, line in enumerate(label_lines):
            text_h = text_sizes[line_i][1]
            y = start_y + line_i * line_h + text_h + 2
            cv2.putText(bar, line, (10, y), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
        tile = np.concatenate([bar, tile], axis=0)
        if gap > 0:
            tile = cv2.copyMakeBorder(
                tile,
                gap,
                gap,
                gap,
                gap,
                borderType=cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
        tiles.append(tile)

    max_h = max(tile.shape[0] for tile in tiles)
    max_w = max(tile.shape[1] for tile in tiles)
    aligned_tiles = []
    for tile in tiles:
        pad_bottom = max_h - tile.shape[0]
        pad_right = max_w - tile.shape[1]
        if pad_bottom > 0 or pad_right > 0:
            tile = cv2.copyMakeBorder(
                tile,
                0,
                pad_bottom,
                0,
                pad_right,
                borderType=cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
        aligned_tiles.append(tile)
    tiles = aligned_tiles

    nrows = int(np.ceil(len(tiles) / ncols))
    blank = np.full_like(tiles[0], 255)
    rows = []
    for r in range(nrows):
        row_tiles = tiles[r * ncols:(r + 1) * ncols]
        while len(row_tiles) < ncols:
            row_tiles.append(blank.copy())
        rows.append(np.concatenate(row_tiles, axis=1))
    panel = np.concatenate(rows, axis=0)
    imwrite(panel, str(out_path))


def load_models(opt, model_jobs, include_input=True, include_float=True, include_gt=True):
    models = []
    order = []

    if include_input:
        order.append('Input')

    if include_float:
        print('Load Float')
        models.append(('Float', load_float_model(opt)))
        order.append('Float')

    for job in model_jobs:
        label = job['label']
        ckpt = job['ckpt']
        wq_bits = job.get('wq_bits', 8)
        aq_bits = job.get('aq_bits', 8)
        two_level = job.get('two_level', False)
        print(f'Load {label}: {ckpt}')
        model = load_quant_model(opt, ckpt, wq_bits=wq_bits, aq_bits=aq_bits, two_level=two_level)
        models.append((label, model))
        order.append(label)

    if include_gt:
        order.append('GT')

    return models, order


def resolve_model_jobs(model_jobs):
    if isinstance(model_jobs, str):
        if model_jobs not in MODEL_JOB_PRESETS:
            raise KeyError(f'Unknown MODEL_JOBS preset: {model_jobs}. '
                           f'Available: {list(MODEL_JOB_PRESETS)}')
        return deepcopy(MODEL_JOB_PRESETS[model_jobs])
    return deepcopy(model_jobs)


def save_one_sample(sample_idx, sample_name, lq, gt, lq_path, gt_path, models, order, out_dir, panel_ncols, panel_gap):
    sample_dir = out_dir / f'idx{sample_idx:04d}_{safe_name(sample_name)}'
    sample_dir.mkdir(parents=True, exist_ok=True)

    outputs = {'Input': lq, 'GT': gt}
    for label, model in models:
        print(f'Run sample {sample_idx} - {label}')
        outputs[label] = run_model(model, lq)

    imgs = {}
    metrics = {}
    gt_img = tensor2img([outputs['GT']])
    metric_lines = [
        f'index: {sample_idx}',
        f'lq_path: {lq_path}',
        f'gt_path: {gt_path}',
        '',
        'label,psnr,ssim',
    ]

    for label in order:
        imgs[label] = tensor2img([outputs[label]])
        if label == 'GT':
            metrics[label] = None
            metric_lines.append(f'{label},,')
        else:
            psnr = calculate_psnr(imgs[label], gt_img, crop_border=0, test_y_channel=False)
            ssim = calculate_ssim(imgs[label], gt_img, crop_border=0, test_y_channel=False)
            metrics[label] = (psnr, ssim)
            metric_lines.append(f'{label},{psnr:.6f},{ssim:.6f}')

        out_file = sample_dir / f'{safe_name(label)}.png'
        imwrite(imgs[label], str(out_file))
        print('saved', out_file)

    (sample_dir / 'metrics.csv').write_text('\n'.join(metric_lines) + '\n')

    panel_labels = []
    for label in order:
        if metrics[label] is None:
            panel_labels.append(label)
        else:
            psnr, ssim = metrics[label]
            panel_labels.append(f'{label}\nPSNR {psnr:.2f}  SSIM {ssim:.4f}')

    panel_path = sample_dir / f'{safe_name(sample_name)}_compare_panel.png'
    save_panel([imgs[label] for label in order], panel_labels, panel_path, ncols=panel_ncols, gap=panel_gap)
    print('saved', panel_path)


def main(
    task,
    model_jobs,
    sample_indices,
    panel_ncols,
    panel_gap=16,
    num_images=1,
    start_index=0,
    index_stride=1,
    dataset_phase=None,
    dataset_overrides=None,
    include_input=True,
    include_float=True,
    include_gt=True,
):
    if task not in TASK_OPT_PATHS:
        raise KeyError(f'Unknown TASK: {task}. Available: {list(TASK_OPT_PATHS)}')

    opt_path = TASK_OPT_PATHS[task]
    out_dir = ROOT / f'analysis_outputs/visual_compare_quant/{task}'
    model_jobs = resolve_model_jobs(model_jobs)

    out_dir.mkdir(parents=True, exist_ok=True)

    opt = parse(str(opt_path), is_train=False)
    opt['dist'] = False
    dataset_opt = pick_dataset_opt(opt, dataset_phase=dataset_phase, dataset_overrides=dataset_overrides)
    dataset = create_dataset(dataset_opt)
    indices = build_indices(
        len(dataset),
        sample_indices=sample_indices,
        num_images=num_images,
        start_index=start_index,
        index_stride=index_stride,
    )
    print(f'Task: {task}')
    print(f'Option: {opt_path}')
    print(f'Output dir: {out_dir}')
    print(f'Dataset length: {len(dataset)}')
    print(f'Compare indices: {indices}')

    models, order = load_models(
        opt,
        model_jobs,
        include_input=include_input,
        include_float=include_float,
        include_gt=include_gt,
    )
    try:
        for idx in indices:
            sample_name, lq, gt, lq_path, gt_path = get_sample(dataset, idx)
            print(f'\n=== sample index {idx}: {lq_path} ===')
            save_one_sample(
                idx,
                sample_name,
                lq,
                gt,
                lq_path,
                gt_path,
                models,
                order,
                out_dir,
                panel_ncols,
                panel_gap,
            )
    finally:
        for _, model in models:
            del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    # 1. 任务选择：'gopro' / 'denoise' / 'lowlight'
    TASK = 'lowlight'

    # 2. 模型选择：
    #    填 'gopro' / 'denoise' / 'lowlight' 会自动使用上面的预设模型组。
    #    如果想临时自定义模型，也可以把 MODEL_JOBS 改成 list[dict]。
    MODEL_JOBS = 'lowlight'

    # 3. 图片编号：按测试集 dataset[index] 抽取。
    #    例如 [0, 10, 398] 就会比较第 0、10、398 张。
    # SAMPLE_INDICES = [0,1,2,3,4,5,6,7,8,9,10,11,21]
    SAMPLE_INDICES = [0,1,11,21,200,300,600,700,800,900,1100,1111,1150]


    # 4. 拼接图每行几张。模型多时建议 3 或 4。
    PANEL_NCOLS = 3

    # 5. 图与图之间的白色间隔，单位像素。
    PANEL_GAP = 16

    main(
        task=TASK,
        model_jobs=MODEL_JOBS,
        sample_indices=SAMPLE_INDICES,
        panel_ncols=PANEL_NCOLS,
        panel_gap=PANEL_GAP,
    )

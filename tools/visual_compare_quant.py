
import os
import sys
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.append('/home/cht/NAFNet/NAFNetMain')

from basicsr.data import create_dataset
from basicsr.models.archs.NAFNet_arch import NAFNetLocal
from basicsr.utils import tensor2img, imwrite
from basicsr.metrics import calculate_psnr, calculate_ssim
from basicsr.utils.options import parse
from quant.adaptive_rounding import AdaRoundQuantizer
from quant.quant_layer import QuantModule, UniformAffineQuantizer
from quant.quant_model import QuantModel

ROOT = Path('/home/cht/NAFNet/NAFNetMain')
OPT_PATH = ROOT / 'options/test/GoPro/NAFNet-width32-quant.yml'
OUT_DIR = ROOT / 'analysis_outputs/single_image_compare'

CKPT_W8A8 = ROOT / 'experiments/NAFNet-GoPro-width32-quant_archived_20260615_171826/qnafnet_w8a8_final.pth'
CKPT_W8A8_MODE = ROOT / 'experiments_quant/NAFNet-GoPro-width32-quant_0616/qnafnet_w8a8_final.pth'
CKPT_W8A16 = ROOT / 'experiments_quant/NAFNet-GoPro-width32-quant_0620/qnafnet_w8a16_final.pth'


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


def load_quant_model(opt, ckpt_path: Path, aq_bits: int, two_level: bool):
    net_opt = deepcopy(opt['network_g'])
    net_opt.pop('type')
    float_backbone = NAFNetLocal(**net_opt)
    pretrained = torch.load(opt['path']['pretrain_network_g'], map_location='cpu')['params']
    float_backbone.load_state_dict(pretrained, strict=True)

    wq_params = {'n_bits': 8, 'symmetric': True, 'channel_wise': True, 'scale_method': 'mse', 'inited': True}
    aq_params = {
        'n_bits': aq_bits,
        'symmetric': True,
        'channel_wise': False,
        'scale_method': 'mse',
        'leaf_param': True,
        'inited': True,
        'two_level': two_level,
    }
    wq_ln_params = {'n_bits': 8, 'symmetric': True, 'channel_wise': False, 'scale_method': 'mse', 'inited': True}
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


def first_val_sample(opt, index=0):
    val_opt = None
    for phase, dataset_opt in sorted(opt['datasets'].items()):
        if 'train' not in phase:
            val_opt = deepcopy(dataset_opt)
            break
    if val_opt is None:
        raise RuntimeError('No val dataset found in options')
    val_opt['phase'] = 'val'
    dataset = create_dataset(val_opt)
    if index < 0 or index >= len(dataset):
        raise IndexError(f'Validation index {index} is outside [0, {len(dataset) - 1}]')
    data = dataset[index]
    lq = data['lq'].unsqueeze(0).cuda()
    gt = data['gt'].unsqueeze(0).cuda()
    name = Path(data.get('lq_path', 'sample_000')).stem
    return name, lq, gt


def run_model(model, lq):
    with torch.no_grad():
        out = model(lq)
    return out.clamp(0, 1)


def save_panel(images, labels, out_path, ncols=2):
    tiles = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    for img, label in zip(images, labels):
        tile = img.copy()
        h, w = tile.shape[:2]
        bar_h = max(34, h // 24)
        bar = np.full((bar_h, w, 3), 255, dtype=np.uint8)
        font_scale = min(max(0.45, w / 1350), 0.68)
        thickness = 1
        text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
        while text_size[0] > w - 20 and font_scale > 0.34:
            font_scale -= 0.03
            text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
        y = (bar_h + text_size[1]) // 2 - 2
        cv2.putText(bar, label, (10, y), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
        tiles.append(np.concatenate([bar, tile], axis=0))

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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    opt = parse(str(OPT_PATH), is_train=False)
    opt['dist'] = False

    sample_name, lq, gt = first_val_sample(opt)
    outputs = {'Input': lq, 'GT': gt}

    print('Run float')
    float_model = load_float_model(opt)
    outputs['Float'] = run_model(float_model, lq)
    del float_model
    torch.cuda.empty_cache()

    jobs = [
        ('W8A8', CKPT_W8A8, 8, False),
        ('W8A8+mode', CKPT_W8A8_MODE, 8, True),
        ('W8A16', CKPT_W8A16, 16, False),
    ]
    for label, ckpt, aq_bits, two_level in jobs:
        print(f'Run {label}: {ckpt}')
        model = load_quant_model(opt, ckpt, aq_bits=aq_bits, two_level=two_level)
        outputs[label] = run_model(model, lq)
        del model
        torch.cuda.empty_cache()

    order = ['Input', 'Float', 'W8A8', 'W8A8+mode', 'W8A16', 'GT']
    imgs = {}
    metrics = {}
    gt_img = tensor2img([outputs['GT']])
    for label in order:
        imgs[label] = tensor2img([outputs[label]])
        if label == 'GT':
            metrics[label] = None
        else:
            psnr = calculate_psnr(imgs[label], gt_img, crop_border=0, test_y_channel=False)
            ssim = calculate_ssim(imgs[label], gt_img, crop_border=0, test_y_channel=False)
            metrics[label] = (psnr, ssim)
        safe_label = label.replace('+', 'plus').replace('/', '_')
        out_file = OUT_DIR / f'{sample_name}_{safe_label}.png'
        imwrite(imgs[label], str(out_file))
        print('saved', out_file)

    panel_labels = []
    for label in order:
        if metrics[label] is None:
            panel_labels.append(label)
        else:
            psnr, ssim = metrics[label]
            panel_labels.append(f'{label}  PSNR {psnr:.2f}  SSIM {ssim:.4f}')

    panel_path = OUT_DIR / f'{sample_name}_compare_panel.png'
    save_panel([imgs[label] for label in order], panel_labels, panel_path, ncols=2)
    print('saved', panel_path)


if __name__ == '__main__':
    main()

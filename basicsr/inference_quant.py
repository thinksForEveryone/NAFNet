# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from BasicSR (https://github.com/xinntao/BasicSR)
# Copyright 2018-2020 BasicSR Authors
# ------------------------------------------------------------------------
import logging
import torch
from os import path as osp
import sys
from tqdm import tqdm

from copy import deepcopy
sys.path.append("/home/cht/NAFNet/NAFNetMain")
import os
from basicsr.utils.dist_util import get_dist_info
sys.path.append(os.path.join(os.path.dirname(__file__)))
import torch
from basicsr.utils import get_root_logger, imwrite, tensor2img,set_random_seed

# from basicsr.utils import (MessageLogger, check_resume, get_env_info,
#                            get_root_logger, get_time_str, init_tb_logger,
#                            init_wandb_logger, make_exp_dirs, mkdir_and_rename,
#                            set_random_seed)

import torch.nn as nn
import argparse
import os
import random
import numpy as np
import time
from quant import *
from quant.quant_model import QuantModel
from quant.quant_block import *

from quant.layer_recon import *
from quant.block_recon import *
from collections import OrderedDict
from basicsr.models.archs.NAFNet_arch import NAFNetLocal,NAFBlock
from basicsr.metrics import calculate_psnr, calculate_ssim
from basicsr.data import create_dataloader, create_dataset
from basicsr.models import create_model
from basicsr.train import parse_options,parse
from basicsr.utils import (get_env_info, get_root_logger, get_time_str,
                           make_exp_dirs)
from basicsr.utils.options import dict2str
from quant.main_imagenet import *

from itertools import islice

device = torch.device('cuda')

class Image_grids:
    def __init__(self):
        self.crop_size_h = 256
        self.crop_size_w = 256

    def grids(self, data):
        b, c, h, w = data['gt'].size()
        self.original_size = (b, c, h, w)

        assert b == 1

        #adaptive step_i, step_j
        num_row = (h - 1) // self.crop_size_h + 1
        num_col = (w - 1) // self.crop_size_w + 1

        import math
        step_j = self.crop_size_w if num_col == 1 else math.ceil((w - self.crop_size_w) / (num_col - 1) - 1e-8)
        step_i = self.crop_size_h if num_row == 1 else math.ceil((h - self.crop_size_h) / (num_row - 1) - 1e-8)

        scale = 1
        step_i = step_i//scale*scale
        step_j = step_j//scale*scale

        parts_lq = []
        idxes = []

        i = 0  # 0~h-1
        last_i = False
        while i < h and not last_i:
            j = 0
            if i + self.crop_size_h >= h:
                i = h - self.crop_size_h
                last_i = True

            last_j = False
            while j < w and not last_j:
                if j + self.crop_size_w >= w:
                    j = w - self.crop_size_w
                    last_j = True
                parts_lq.append(data['lq'][:, :, i // scale :(i + self.crop_size_h) // scale, j // scale:(j + self.crop_size_w) // scale])

                idxes.append({'i': i, 'j': j})
                j = j + step_j
            i = i + step_i

        self.idxes = idxes
        return torch.cat(parts_lq, dim=0)


    def grids_inverse(self,outs):
        preds = torch.zeros(self.original_size).to('cuda')
        b, c, h, w = self.original_size

        count_mt = torch.zeros((b, 1, h, w)).to('cuda')


        for cnt, each_idx in enumerate(self.idxes):
            i = each_idx['i']
            j = each_idx['j']
            preds[0, :, i: i + self.crop_size_h, j: j + self.crop_size_w] += outs[cnt]
            count_mt[0, 0, i: i + self.crop_size_h, j: j + self.crop_size_w] += 1.

        return (preds / count_mt).to('cuda')







def validate_quant(model, dataloader, num_batches=None):
    model.eval()
    device = next(model.parameters()).device

    # --- 1. 初始化累加器 ---
    total_psnr = 0.0
    total_ssim = 0.0
    count = 0  # 记录处理了多少张图

    total_iters = len(dataloader)
    if num_batches is not None:
        total_iters = min(total_iters, num_batches)

    print(f"正在计算 PSNR/SSIM (快速模式)...")
    # skipped_dataloader = islice(enumerate(dataloader), 128, None)
    pbar = tqdm(enumerate(dataloader), total=total_iters, desc="Validating", unit="batch")

    with torch.no_grad():
        for idx, val_data in pbar:
            if isinstance(val_data, tuple):
                val_data = val_data[1]
            if num_batches is not None and idx >= num_batches:
                break
            #切割图片
            # image_factory = Image_grids()
            # val_data['lq'] = image_factory.grids(val_data)

            img_lq = val_data['lq'].to(device)
            img_gt = val_data['gt'].to(device)
            # print(img_lq.shape)
            output = model(img_lq)
            #图片恢复
            # output = image_factory.grids_inverse(output.to('cuda'))

            # --- 2. 这里的列表 [] 其实可以去掉，直接传 tensor 即可 ---
            # 如果 batch_size > 1，这里需要小心，tensor2img 可能会把它们拼成一张大图
            # 建议验证时 batch_size 设为 1
            visuals_sr = tensor2img(output)
            visuals_gt = tensor2img(img_gt)

            current_psnr = calculate_psnr(visuals_sr, visuals_gt, crop_border=0, test_y_channel=False)
            current_ssim = calculate_ssim(visuals_sr, visuals_gt, crop_border=0, test_y_channel=False)

            # --- 3. 核心修正：累加 ---
            if np.isfinite(current_psnr):
                total_psnr += current_psnr
                total_ssim += current_ssim

                count += 1

            # total_psnr += current_psnr
            # total_ssim += current_ssim
            # count += 1

            # 进度条显示当前的平均分，而不是瞬时分，更有参考意义
            current_avg_psnr = total_psnr / count if count > 0 else 0
            current_avg_ssim = total_ssim / count if count > 0 else 0
            pbar.set_postfix({
                'Avg_PSNR': f'{current_avg_psnr:.4f}',
                'Avg_SSIM': f'{current_avg_ssim:.4f}'
            })

    pbar.close()

    # --- 4. 计算并返回平均值 ---
    if count == 0:
        return 0, 0

    avg_psnr = total_psnr / count
    avg_ssim = total_ssim / count

    print(f"\n验证完成! 平均 PSNR: {avg_psnr:.4f}, 平均 SSIM: {avg_ssim:.4f}")

    return avg_psnr, avg_ssim



def parse_cli_args():
    parser = argparse.ArgumentParser(description='NAFNet quantized inference')
    parser.add_argument(
        '--act-quant-mode',
        choices=('uniform', 'two_level'),
        default='two_level',
        help='Must match the mode used during PTQ training (default: two_level)')
    return parser.parse_args()


def main(yml_addr, model_path, act_quant_mode, disable_add_block_act_quant,
         wq_bits, aq_bits):
    # parse options, set distributed setting, set ramdom seed
    opt = parse(yml_addr)
    opt['dist'] = False
    opt['rank'], opt['world_size'] = get_dist_info()

    seed = opt.get('manual_seed')
    if seed is None:
        seed = random.randint(1, 10000)
        opt['manual_seed'] = seed
    set_random_seed(seed + opt['rank'])
    # opt = parse_options(is_train=False)
    torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    # mkdir and initialize loggers
    make_exp_dirs(opt)
    log_file = osp.join(opt['path']['log'],
                        f"test_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(
        logger_name='basicsr', log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(opt))

    # create test dataset and dataloader
    # 创建训练集和测试集的数据加载器
    train_loader = None
    test_loaders = []

    for phase, dataset_opt in sorted(opt['datasets'].items()):
        # 明确区分训练集和测试集
        if 'train' in phase:
            # 创建训练数据加载器用于量化校准
            dataset_opt['phase'] = 'train'
            train_set = create_dataset(dataset_opt)
            train_loader = create_dataloader(
                train_set,
                dataset_opt,
                num_gpu=opt['num_gpu'],
                dist=opt['dist'],
                sampler=None,
                seed=opt['manual_seed'])
            logger.info(
                f"Number of train images in {dataset_opt['name']}: {len(train_set)}")
        else:
            # 创建测试数据加载器用于验证
            test_set = create_dataset(dataset_opt)
            test_loader = create_dataloader(
                test_set,
                dataset_opt,
                num_gpu=opt['num_gpu'],
                dist=opt['dist'],
                sampler=None,
                seed=opt['manual_seed'])
            logger.info(
                f"Number of test images in {dataset_opt['name']}: {len(test_set)}")
            test_loaders.append(test_loader)

    # 确保有训练数据加载器用于校准（如果需要）
    if train_loader is None and len(test_loaders) > 0:
        # 如果没有训练集，使用测试集（但会打印警告）
        logger.warning("未找到训练集配置，将使用测试集进行校准（不推荐）")
        train_loader = test_loaders[0]

    # 确保有测试数据加载器用于验证
    if len(test_loaders) == 0:
        raise ValueError("未找到测试集配置！需要测试集进行验证。")

    # create model
    opt_qnn = deepcopy(opt['network_g'])
    opt_qnn.pop('type')
    nafcnn = NAFNetLocal(**opt_qnn)

    load_path = opt['path']['pretrain_network_g']
    print(load_path)
    load_net = torch.load(
            load_path, map_location=lambda storage, loc: storage)['params']
    nafcnn.load_state_dict(load_net,strict=True)

    seed_all()
    # build quantization parameters
    # 对称有符号量化：symmetric=True, zero_point=0, 量化范围 [-127, 127]
    wq_params = {'n_bits': wq_bits, 'symmetric': True, 'channel_wise': True, 'scale_method': 'mse','inited': True}
    aq_params = {
        'n_bits': aq_bits,
        'symmetric': True,
        'channel_wise': False,
        'scale_method': 'mse',
        'leaf_param': True,
        'inited': True,
        'two_level': act_quant_mode == 'two_level'
    }
    wq_ln_params = {'n_bits': 8, 'symmetric': True, 'channel_wise': False, 'scale_method': 'mse','inited': True}

    qnn = QuantModel(model=nafcnn, weight_quant_params=wq_params, act_quant_params=aq_params,wq_ln_params=wq_ln_params,
                     enc_blk_nums=opt['network_g']["enc_blk_nums"],middle_blk_num=1,dec_blk_nums=opt['network_g']["dec_blk_nums"])

    for name, module in qnn.named_modules():
        if isinstance(module, UniformAffineQuantizer):
            module.layer_name = name

    #或者得先初始化一下？？
    # 3. 加载量化权重
    print(f"3. 加载权重: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")

    # 注意：inference_quant.py 只需要加载已经量化好的模型，不需要校准数据
    # 这里只是为了初始化模型结构，使用一个样本即可
    cali_data = get_train_samples_tensor(train_loader, num_samples=1)
    print(cali_data.shape)  #torch.Size([1, 3, 720, 1280])


    #初始化 拿到权重的delta 后续需要注册一下权重
    # qnn.set_quant_state(weight_quant=True, act_quant=True)
    # with torch.no_grad():
    #     # 1. 拿到低质量图 (lq)，这是量化校准的输入 初始化
    #     input_tensor = cali_data.cuda()
    #     qnn.show_pbar = True
    #     print("=== 开始初始化量化参数 (Observer) ===")
    #     # _ = qnn(input_tensor.to(device)).to(device) # 你原来的代码
    #     _ = qnn(input_tensor.to(device))
    #     qnn.show_pbar = False
    qnn.set_quant_state(weight_quant=True, act_quant=True)
    #把weight改一下
    for m in qnn.modules():
        if isinstance(m, QuantModule) and m.org_weight is not None:
            m.weight_quantizer = AdaRoundQuantizer(
                uaq=m.weight_quantizer,
                weight_tensor=m.org_weight.data,
                round_mode='learned_hard_sigmoid'
            )
            # m.weight_quantizer.soft_targets = False

    checkpoint = torch.load(model_path, map_location='cuda')


# 1. 获取当前模型（空壳）里已有的 keys
    model_keys = set(qnn.state_dict().keys())

    # 2. 遍历 checkpoint（包含量化参数的权重文件）
    for key, value in checkpoint.items():
        if key not in model_keys:
            # 解析出模块路径和属性名，比如 'intro.weight_quantizer.alpha'
            # parent_keys = ['intro', 'weight_quantizer'], attr_name = 'alpha'
            parts = key.split('.')
            parent_keys, attr_name = parts[:-1], parts[-1]

            # 顺藤摸瓜找到那个对应的 quantizer 实例
            module = qnn
            for pk in parent_keys:
                module = getattr(module, pk)
            if hasattr(module, attr_name):
                delattr(module, attr_name)
            # 动态挖坑：是 alpha 就注册为 Parameter，其他（delta/zero_point）注册为 Buffer
            if 'alpha' in attr_name:
                module.register_parameter(attr_name, torch.nn.Parameter(torch.zeros_like(value)))
            else:
                module.register_buffer(attr_name, torch.zeros_like(value))



    qnn.load_state_dict(checkpoint, strict=True)

    # Older checkpoints do not contain the final image skip-add activation scale.
    # If it is missing, keep that final add in float to avoid delta=None during inference.
    if hasattr(qnn, "add") and qnn.add.act_quantizer.delta is None:
        print("WARNING: add.act_quantizer.delta is missing; disable final add activation quantization.")
        qnn.add.disable_act_quant = True

    if disable_add_block_act_quant:
        cnt = 0
        for name, m in qnn.named_modules():
            if isinstance(m, QuantModule) and "add_block" in name:
                m.disable_act_quant = True
                cnt += 1
        print(f"WARNING: disabled activation quantization for {cnt} add_block modules.")

    qnn.cuda()
    qnn.eval()

    print("\n✅ Validation Result -> PSNR: {:.4f}, SSIM: {:.4f}\n".format(*validate_quant(qnn,test_loaders[0])))



if __name__ == '__main__':
    # yml_address = 'options/test/LowLight/NAFNet-width32-quant.yml'
    # model_path = '/home/cht/NAFNet/NAFNetMain/experiments_quant/NAFNet-lowlight-width32-quant_LowLight_w8a8_addBlock/qnafnet_w8a8_two_level_LowLight_w8a8_addBlock.pth'
    # act_quant_mode = 'two_level'
    # wq_bits = 8
    # aq_bits = 8

    yml_address = 'options/test/LowLight/NAFNet-width32-quant.yml'
    model_path = '/home/cht/NAFNet/NAFNetMain/experiments_quant/NAFNet-lowlight-width32-quant_LowLight_w8a8_uniform_addBlock/qnafnet_w8a8_uniform_LowLight_w8a8_uniform_addBlock.pth'
    act_quant_mode = 'uniform'
    wq_bits = 8
    aq_bits = 8


    # yml_address = 'options/test/LowLight/NAFNet-width32-quant.yml'
    # model_path = '/home/cht/NAFNet/NAFNetMain/experiments_quant/NAFNet-lowlight-width32-quant_LowLight_w8a16_uniform_addBlock/qnafnet_w8a8_uniform_LowLight_w8a16_uniform_addBlock.pth'
    # act_quant_mode = 'uniform'
    # wq_bits = 8
    # aq_bits = 16



    disable_add_block_act_quant = False



    main(yml_addr=yml_address,
         model_path=model_path,
         act_quant_mode=act_quant_mode,
         disable_add_block_act_quant=disable_add_block_act_quant,
         wq_bits=wq_bits,
         aq_bits=aq_bits)



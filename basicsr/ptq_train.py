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
sys.path.append(os.path.join(os.path.dirname(__file__)))
import torch
from basicsr.utils import get_root_logger, imwrite, tensor2img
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
from basicsr.train import parse_options
from basicsr.utils import (get_env_info, get_root_logger, get_time_str,
                           make_exp_dirs)
from basicsr.utils.options import dict2str,parse
from quant.main_imagenet import *
device = torch.device('cuda')

def validate_quant(model, dataloader, num_batches=None):
    """
    快速验证量化模型的 PSNR/SSIM (带进度条版)
    """
    model.eval()
    device = next(model.parameters()).device

    total_psnr = 0.0
    total_ssim = 0.0
    count = 0

    # 1. 计算进度条的总长度
    # 如果指定了 num_batches，总长度就是 num_batches
    # 否则就是 dataloader 的总长度
    total_iters = len(dataloader)
    if num_batches is not None:
        total_iters = min(total_iters, num_batches)

    print(f"正在计算 PSNR/SSIM (快速模式)...")

    # 2. 创建进度条对象
    # desc: 进度条左边的文字
    # unit: 单位
    pbar = tqdm(enumerate(dataloader), total=total_iters, desc="Validating", unit="batch")

    with torch.no_grad():
        for idx, val_data in pbar:
            # 这里的 idx >= total_iters 判断要根据实际 total 来
            if num_batches is not None and idx >= num_batches:
                break

            # --- 数据准备 ---
            img_lq = val_data['lq'].to(device)
            img_gt = val_data['gt'].to(device)

            # --- 推理 ---
            output = model(img_lq)

            # --- 转图片 ---
            visuals_sr = tensor2img([output])
            visuals_gt = tensor2img([img_gt])

            # --- 算分 ---
            batch_psnr = 0.0
            batch_ssim = 0.0
            n_imgs = 0

            for sr, gt in zip(visuals_sr, visuals_gt):
                current_psnr = calculate_psnr(sr, gt, crop_border=0, test_y_channel=False)
                current_ssim = calculate_ssim(sr, gt, crop_border=0, test_y_channel=False)
                if np.isfinite(current_psnr):
                    total_psnr += current_psnr
                    total_ssim += current_ssim

                    batch_psnr += current_psnr
                    batch_ssim += current_ssim
                    count += 1
                    n_imgs += 1

            # --- 3. 实时更新进度条右侧的小尾巴 ---
            # 这样你就能看到当前跑出来的平均分是多少
            current_avg_psnr = total_psnr / count if count > 0 else 0
            current_avg_ssim = total_ssim / count if count > 0 else 0        
            # current_avg_psnr = total_psnr / count
            # current_avg_ssim = total_ssim / count

            # 显示格式：PSNR: 32.50 | SSIM: 0.9812
            pbar.set_postfix({
                'PSNR': f'{current_avg_psnr:.2f}',
                'SSIM': f'{current_avg_ssim:.4f}'
            })

    # 关闭进度条（虽然用 with 或者循环完会自动关，但显示调用更安全）
    pbar.close()

    avg_psnr = total_psnr / count if count > 0 else 0
    avg_ssim = total_ssim / count if count > 0 else 0


    return avg_psnr, avg_ssim



def parse_cli_args():
    parser = argparse.ArgumentParser(description='NAFNet post-training quantization')
    parser.add_argument(
        '--act-quant-mode',
        choices=('uniform', 'two_level'),
        default='two_level',
        help='Activation quantization format (default: two_level)')
    return parser.parse_args()


def main(yml_addr,act_quant_mode,model_save_dir,model_date, aq_bits,wq_bits):
    # parse options, set distributed setting, set ramdom seed
    opt = parse(yml_addr)
    torch.backends.cudnn.benchmark = True
    opt['dist'] = False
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
                dist   =opt['dist'],
                sampler=None,
                seed   =opt['manual_seed'])
            logger.info(
                f"Number of train images in {dataset_opt['name']}: {len(train_set)}")
        else:
            # 创建测试数据加载器用于验证
            test_set    = create_dataset(dataset_opt)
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

    # 确保有训练数据加载器用于校准
    if train_loader is None:
        raise ValueError("未找到训练集配置！量化校准需要训练集数据。")

    # 确保有测试数据加载器用于验证
    if len(test_loaders) == 0:
        raise ValueError("未找到测试集配置！需要测试集进行验证。")

    # create model
    opt_qnn = deepcopy(opt['network_g'])
    opt_qnn.pop('type')
    nafcnn = NAFNetLocal(**opt_qnn)
    print(nafcnn)
    #load model
    load_path = opt['path']['pretrain_network_g']
    print(load_path)
    load_net = torch.load(
            load_path, map_location=lambda storage, loc: storage)['params']
    nafcnn.load_state_dict(load_net,strict=True)

    seed_all()
    # nafcnn = model

    # build quantization parameters
    # 对称有符号量化：symmetric=True, zero_point=0, 量化范围 [-127, 127]
    wq_params = {'n_bits': wq_bits, 'symmetric': True, 'channel_wise': True, 'scale_method': 'mse'}
    aq_params = {
        'n_bits': aq_bits,
        'symmetric': True,
        'channel_wise': False,
        'scale_method': 'mse',
        'leaf_param': True,
        'two_level': act_quant_mode == 'two_level'
    }
    wq_ln_params = {'n_bits': 8, 'symmetric': True, 'channel_wise': False, 'scale_method': 'mse'}

    # wq_params = {'n_bits': 8, 'symmetric': True, 'channel_wise': True, 'scale_method': 'mse'}
    # aq_params = {'n_bits': 16, 'symmetric': True, 'channel_wise': False, 'scale_method': 'mse', 'leaf_param': True}
    # wq_ln_params = {'n_bits': 8, 'symmetric': True, 'channel_wise': False, 'scale_method': 'mse'}


    logger.info(f'Activation quantization mode: {act_quant_mode}')
    qnn = QuantModel(model=nafcnn, weight_quant_params=wq_params, act_quant_params=aq_params,wq_ln_params=wq_ln_params,
                     enc_blk_nums=opt['network_g']["enc_blk_nums"],middle_blk_num=1,dec_blk_nums=opt['network_g']["dec_blk_nums"])
    qnn.cuda()
    qnn.eval()
    qnn.set_quant_state(True, False)
    # 怎么 用这个test数据 输入是咋样的 这个是initial
    print('start load train data 128 patches')
    # 使用训练集进行量化校准（而不是测试集）
    cali_data = get_train_samples_tensor(train_loader, num_samples=128)
    print(cali_data.shape)
    #pool怎么切的 啥时候复原的？？？
    print('load train data 128 patches over')
    print('start init quantModule and cal delta')
    with torch.no_grad():
        # 1. 拿到低质量图 (lq)，这是量化校准的输入 初始化
        input_tensor = cali_data[:32].cuda()
        qnn.show_pbar = True
        print("=== 开始初始化量化参数 (Observer) ===")
        # _ = qnn(input_tensor.to(device)).to(device) # 你原来的代码
        _ = qnn(input_tensor.to(device))
        qnn.show_pbar = False

        print("\n=== 初始化完成 ===")
    print('init quantModule and cal delta over')
    print("\n✅ Validation Result -> PSNR: {:.4f}, SSIM: {:.4f}\n".format(*validate_quant(qnn,test_loaders[0],num_batches=4)))


    # Kwargs for weight rounding calibration
    #batch=1，每次就加载一张 然后iter=
    kwargs = dict(cali_data=cali_data, iters=10000, weight=0.01, asym=True,
                  b_range=(20, 2), warmup=0.2, act_quant=False, opt_mode='mse',batch_size=4)

    def recon_model(model: nn.Module):
        """
        Block reconstruction. For the first and last layers, we can only apply layer reconstruction.
        """
        for name, module in model.named_children():
            if isinstance(module, QuantModule):
                #add 无weight的跳连线 跳过weight的训练
                if module.org_weight is None and not kwargs.get("act_quant", False):
                    print('Ignore weight reconstruction of weightless add {}'.format(name))
                    continue

                if module.ignore_reconstruction is True:
                    print('Ignore reconstruction of layer {}'.format(name))
                    continue
                else:
                    print('Reconstruction for layer {}'.format(name))
                    layer_reconstruction(qnn, module, **kwargs)
            elif isinstance(module, NAFQuantBlock):
                if module.ignore_reconstruction is True:
                    print('Ignore reconstruction of block {}'.format(name))
                    continue
                else:
                    print('Reconstruction for NAFBlock {}'.format(name))
                    block_reconstruction(qnn, module, **kwargs)
            else:
                recon_model(module)

    # Start calibration
    recon_model(qnn)
    qnn.set_quant_state(weight_quant=True, act_quant=False)

    # 在 recon_model(qnn) 运行的过程中，为了逐层优化（reconstruction），代码内部会频繁地切换不同层或 block 的状态。
    #所以得统一set一下
    #这里写 评价指标 psnr
    print("\n✅ Validation Result -> PSNR: {:.4f}, SSIM: {:.4f}\n".format(*validate_quant(qnn,test_loaders[0],num_batches=500)))
    save_dir = model_save_dir
    os.makedirs(save_dir, exist_ok=True)


    save_filename = f"qnafnet_w8a32_iter{kwargs['iters']}_"+model_date+".pth"
    save_path = osp.join(save_dir, save_filename)
    # 注意：我们要保存 qnn 的 state_dict，因为它包含了优化后的权重 AND 量化参数(alpha/delta)
    torch.save(qnn.state_dict(), save_path)
    logger.info(f"Model saved to {save_path}")
    print(f"🎉 权重量化模型已保存: {save_path}")

    if True:
        # Initialize activation quantization parameters
        qnn.set_quant_state(True, True)
        with torch.no_grad():
            _ = qnn(cali_data[:32].to(device))
        # Disable output quantization because network output
        # Kwargs for activation rounding calibration
        kwargs = dict(cali_data=cali_data, iters=2500, act_quant=True, opt_mode='mse', lr=4e-4, p=2.4)
        recon_model(qnn)
        qnn.set_quant_state(weight_quant=True, act_quant=True)
        print("\n=== Start full W8A8 validation on full test set ===")
        psnr, ssim = validate_quant(qnn, test_loaders[0])
        print("\n✅ W8A8 Full Test Result -> PSNR: {:.4f}, SSIM: {:.4f}\n".format(psnr, ssim))

        save_filename = f"qnafnet_w8a8_{act_quant_mode}_{model_date}.pth"
        save_path = osp.join(save_dir, save_filename)
        torch.save(qnn.state_dict(), save_path)
        logger.info(f"Full Quantized Model saved to {save_path}")
        print(f"🎉🎉 全量化模型(W8A8)已保存: {save_path}")

if __name__ == '__main__':
    # yml_address = 'options/test/Denoise/NAFNet-width32-quant.yml'
    yml_address = 'options/test/LowLight/NAFNet-width32-quant.yml'
    act_quant_mode = 'uniform'
    # act_quant_mode = 'two_level'
    # model_date = "denoise_sidd_w8a16_uniform_addBlock"
    model_date = "LowLight_w8a16_uniform_addBlock"
    wq_bits = 8
    aq_bits = 16

    # model_save_dir = "/home/cht/NAFNet/NAFNetMain/experiments_quant/NAFNet-denoise-width32-quant_"+model_date
    model_save_dir = "/home/cht/NAFNet/NAFNetMain/experiments_quant/NAFNet-lowlight-width32-quant_"+model_date
    main(yml_addr=yml_address,act_quant_mode=act_quant_mode,model_save_dir=model_save_dir,model_date=model_date,
         wq_bits=wq_bits,aq_bits=aq_bits)

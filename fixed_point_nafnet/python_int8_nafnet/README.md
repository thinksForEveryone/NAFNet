# Python 版 8bit NAFNet 参考实现

这个目录是给后续 Verilog 对齐准备的 Python 参考版，目标不是复刻 PyTorch 训练脚本，而是把“量化参数、激活、偏置补偿、定点 scale”整理成更容易和硬件逐层对照的形式。

## 当前实现做了什么

- 第一层 `intro` 按项目文档里的无损方案实现：`uint8 -> int8 = uint8 - 128`
- 第一层在 MAC 域补入 `128 * sum(weight_int8)` 的 bias 补偿
- 第一层把原始 `fp32 bias` 也折叠到 INT32 累加域，公式是 `round(bias_fp32 / (delta_w / 255))`
- 第一层重定标系数按 `scale = delta_w / (255 * delta_out)` 计算，并额外导出 `M / 2^n` 近似
- 后续各个 `QuantModule` 使用“int8 权重 + 导出的 act delta”做 QAT 风格参考推理：
  - 权重来自 `exported_int8_params/weights_int8`
  - 权重 delta / 激活 delta 来自 `exported_int8_params/quantizers`
  - bias、LayerNorm bias 等未导出参数来自 checkpoint
- 会把每个量化模块的 int8 激活与元数据保存到 `demo_outputs/activations/`

## 新增：全定点版本

现在目录里还新增了一版“全网络整数域”参考实现：

- `python_int8_nafnet/full_fixed_point_nafnet.py`
- `python_int8_nafnet/run_full_fixed_demo.py`

这版会把下面这些中间算子也放进整数域里跑：

- `Conv / Down / Up`
- `SimpleGate`
- `SCA` 里的平均池化和 `1x1 Conv`
- `beta / gamma` 乘法
- 残差加法的定点对齐
- `LayerNorm` 的定点近似

实现方式上，它会把每个张量表示成：

- 整数张量 `q`
- 对应的标量 `scale`

然后所有重定标都尽量转成 `M / 2^n` 的形式，便于后续你直接映射到 Verilog。

## 和硬件的关系

- `intro` 这一层已经是明确的“硬件友好版本”，重点解决你提到的 `uint8 -> int8` 和第一层 bias 补偿
- 后续层为了优先把数据链路跑通，当前实现更接近“量化权重/激活驱动的参考模型”
- 对于存在 `SimpleGate`、逐元素乘法、残差加法、LayerNorm` 的 block，当前版本会保留 PyTorch/QAT 里的浮点中间表达，再把 `QuantModule` 输出重新量化为 int8
- 这意味着它已经适合作为“逐层对照、导出激活、验证量化参数”的软件参考，但还不是所有 block 都是纯整数 datapath

## 关于 bias 公式

目录里同时保留了两类 bias 信息：

- 真正用于 INT32 MAC 域对齐的 `bias_acc_int32`
- 你提到的 `round(bias_fp32 * delta_weight * delta_activate)` 形式，对应导出字段 `bias_user_requested`

第二种形式我也一起导出来了，方便你后面实验不同硬件映射方式；但当前参考推理真正使用的是前一种，因为它和 INT32 累加域的量纲一致。

## 已同步过来的数据

- 测试样本：`assets/test_pair/GOPR0384_11_00-000001_lq.png`
- 对应 GT：`assets/test_pair/GOPR0384_11_00-000001_gt.png`
- 量化参数：`assets/params/exported_int8_params/`

这些数据来自服务器 `cht@10.130.144.208:/home/cht/NAFNet/NAFNetMain/`

## 快速运行

```bash
python3 python_int8_nafnet/run_int8_demo.py
```

如果要跑全定点版：

```bash
python3 python_int8_nafnet/run_full_fixed_demo.py
```

默认会：

- 读取同步下来的 LQ/GT 样本
- 裁一块 `64x64` patch 做快速验证
- 跑一遍 8bit 参考模型
- 在 `python_int8_nafnet/demo_outputs/` 下保存输出图和各层激活日志

## 关键文件

- `python_int8_nafnet/int8_nafnet.py`：量化参考版主实现
- `python_int8_nafnet/run_int8_demo.py`：量化参考版运行脚本
- `python_int8_nafnet/full_fixed_point_nafnet.py`：全定点网络实现
- `python_int8_nafnet/run_full_fixed_demo.py`：全定点运行脚本
- `python_int8_nafnet/demo_outputs/activation_metadata.json`：量化参考版层级元数据输出

## 下一步建议

- 先用 `intro` 和 `downs/ups` 这些算子把 Verilog 通路打通
- 再把 `NAFBlock` 里的 `SimpleGate`、SCA、残差乘法逐个改成完全整数版
- 等你确定偏置格式以后，我可以继续把 `bias_user_requested` 那条线也并进主推理路径

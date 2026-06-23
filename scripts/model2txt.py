import torch
import numpy as np
import os

def export_model_parameters(state_dict, output_file="model_params_full_report.txt"):
    """
    将模型的所有参数完整导出到 txt 文件，不进行截断
    """
    # 如果加载的是完整的 checkpoint 字典，尝试提取 state_dict
    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("="*30 + "\n")
        f.write("   NAFNet 全量参数导出报告\n")
        f.write("="*30 + "\n\n")
        
        for key, value in state_dict.items():
            f.write(f"【参数名称】: {key}\n")
            
            # 搬运到 CPU 并转为 Numpy 
            data = value.detach().cpu().numpy()
            
            # 记录维度信息
            f.write(f"  - 形状 (Shape): {list(data.shape)}\n")
            f.write(f"  - 总参数量: {data.size}\n")
            
            # 导出全部数值
            f.write("  - 完整数值内容:\n")
            # 使用 flatten 确保无论几维都能完整输出，tolist 转换为标准 Python 列表字符串
            f.write(str(data.flatten().tolist()))
            
            f.write("\n" + "-"*50 + "\n\n")

    print(f"导出成功！文件已保存至: {os.path.abspath(output_file)}")

# --- 执行部分 ---
os.environ['CUDA_VISIBLE_DEVICES'] = "1"
MODEL_PATH = "/home/cht/NAFNet/NAFNetMain/experiments/NAFNet-GoPro-width32-quant/qnafnet_w8a8_final.pth"

print(f"正在加载权重: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"找不到模型文件: {MODEL_PATH}")

# 加载到 CUDA
checkpoint = torch.load(MODEL_PATH, map_location='cuda')

# 执行全量导出
export_model_parameters(checkpoint)
# import os

# # 设置环境变量
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# # 'alpha.hf-mirror.com'

# # 下载数据集
# os.system('huggingface-cli download --repo-type dataset --resume-download HF上的数据集名称 --local-dir 本地存放路径') # 现在huggingface-cli弃用了，使用下面的
# os.system('hf download --repo-type dataset HF上的数据集名称 --local-dir 本地存放路径')
from huggingface_hub import snapshot_download
import os

# --- 参数配置 ---
# 1. 指定想要保存到的本地文件夹路径 (如果不存在，会自动创建)
local_dataset_path = "/home/cht/NAFNet/NAFNetMain/datasets/tmp"
# 2. 指定你想要下载的数据集名称
dataset_path = "ofsoundof/LSDIR"

print(f"准备从 Hugging Face Hub 下载数据集: {dataset_path}")
print(f"将要保存到本地目录: {local_dataset_path}")

# --- 执行下载 ---
snapshot_download(
    repo_id=dataset_path,                     # 数据集在 Hub 上的 ID
    # repo_type="dataset",                      # 类型指定为 "dataset"
    local_dir=local_dataset_path,             # 本地保存路径
    local_dir_use_symlinks=False,             # 禁用符号链接，确保文件被完整下载和复制
    endpoint='https://hf-mirror.com',         # 使用镜像站点
    token=os.environ.get("HF_TOKEN"),
    allow_patterns=["val1.tar.gz"],  # 如果你只需要下载部分 split 文件
)

print("\n数据集下载完成！")

# --- 验证下载 ---
# 打印出下载目录中的所有文件，确认是否成功
print(f"\n'{local_dataset_path}' 目录中的文件列表:")
for filename in os.listdir(local_dataset_path):
    print(filename)


# import gdown
# # import gdown.download
# #train
# url = 'https://drive.google.com/uc?id=1tr4iyzAEFFOoMBvDAG0BcjAL-sFAePss'
# output_path = '/home/cht/NAFNet/NAFNetMain/datasets/tmp/'
# gdown.download(url, output_path+'gtPatchDLL.zip', quiet=False,resume=True)

# url = 'https://drive.google.com/uc?id=1KirDp3Hz0Seawk0Y6sFuPUrHdQ0jjhiq'
# output_path = '/home/cht/NAFNet/NAFNetMain/datasets/tmp/'
# gdown.download(url, output_path+'inputPatchDLL.zip', quiet=False,resume=True)

# #val
# url = 'https://drive.google.com/uc?id=1JEDScE1JkUA0AevGDr8L3HBWO5ebXZfl'
# output_path = '/home/cht/NAFNet/NAFNetMain/datasets/tmp/'
# gdown.download(url, output_path+'gtPatchDLL_val.zip', quiet=False,resume=True)


# url = 'https://drive.google.com/uc?id=1YB2Cp6VqJHx8IPhG62nPgsaYsamx69bo'
# output_path = '/home/cht/NAFNet/NAFNetMain/datasets/tmp/'
# gdown.download(url, output_path+'inputPatchDLL_val.zip', quiet=False,resume=True)

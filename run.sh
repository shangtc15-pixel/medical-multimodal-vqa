#运行 Python 脚本的 shell 脚本文件（run.sh），主要用于在 Linux 或类 Unix 系统中执行深度学习相关的任务

#这行命令用于激活名为 gfslt 的 Conda 环境。Conda 是一个开源的包管理器和环境管理器，通过激活特定的环境，
# 可以确保使用该环境中的 Python 版本和已安装的依赖包，避免不同项目之间的依赖冲突。
source activate gfslt
#将变量 gpus 设置为 1，表示在后续的命令中将使用 GPU 设备，具体来说，是使用设备 ID 为 0 的 GPU（因为 GPU 设备 ID 通常从 0 开始计数）。
# 在深度学习任务中，利用 GPU 可以加速计算。
gpus=1

#这行命令的作用是运行 inference.py 脚本，并通过 --path_config 参数指定配置文件的路径。
# CUDA_VISIBLE_DEVICES=$gpus 环境变量的设置限制了脚本只能看到和使用指定的 GPU（这里即设备 ID 为 1 的 GPU），这在有多块 GPU 的系统中很有用，可以控制脚本使用哪一块 GPU。

# CUDA_VISIBLE_DEVICES=$gpus python train.py --path_config config/idrid_regions/single/default_consistency.yaml
CUDA_VISIBLE_DEVICES=$gpus python inference.py --path_config config/idrid_regions/single/default_consistency.yaml




#gpus=0,1 表示使用设备 ID 为 0 和 1 的两块 GPU，n_gpus=2 表示 GPU 的数量为 2，port=10001 指定了多 GPU 训练时进程间通信的端口
# gpus=0,1
# n_gpus=2
# port=10001

# gpus=0
# n_gpus=1
# port=10001


# torch 1+    torch 1.13.0 已测试正常运行
# CUDA_VISIBLE_DEVICES=$gpus python -m torch.distributed.launch --nproc_per_node=$n_gpus \
#                                                               --master_port $port \
#                                                               multi_gpu.py \


# torch 2+     torch 2.1.2 已测试正常运行
# LOCAL_RANK=$gpus CUDA_VISIBLE_DEVICES=$gpus python -m torch.distributed.launch \
#                                                     --nproc_per_node=$n_gpus \
#                                                     --use-env \
#                                                     --master_port $port \
#                                                     multi_gpu.py \
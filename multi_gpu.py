#是一个用于多 GPU 分布式训练 ResNet 模型的 Python 脚本
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

#定义 init_distributed_mode 函数，用于初始化分布式训练模式。
def init_distributed_mode(args):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ["LOCAL_RANK"])
    elif "SLURM_PROCID" in os.environ:
        args.rank = int(os.environ["SLURM_PROCID"])
        args.gpu = args.rank % torch.cuda.device_count()
    else:
        print("Not using distributed mode")
        args.distributed = False
        return

    args.distributed = True

    torch.cuda.set_device(args.gpu)

    # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
    # torch.distributed.init_process_group(backend="nccl")
    # torch.distributed.init_process_group(backend="gloo")
    args.dist_backend = "nccl"  # 通信后端，nvidia GPU推荐使用NCCL
    print(
        "| distributed init (rank {}): {}".format(args.rank, args.dist_url), flush=True
    )
    dist.init_process_group(
        backend=args.dist_backend,
        init_method=args.dist_url,
        world_size=args.world_size,
        rank=args.rank,
    )
    dist.barrier()

#定义 set_random_seeds 函数，用于设置随机种子
def set_random_seeds(random_seed=0):

    torch.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)

#定义 evaluate 函数，用于评估模型在测试集上的准确率
def evaluate(model, device, test_loader):

    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for data in test_loader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total

    return accuracy

#定义 main 函数，设置训练的默认参数，并使用 argparse 解析命令行参数。
# 这些参数包括本地排名、训练轮数、批量大小、学习率、随机种子、模型保存目录和文件名、是否恢复训练、分布式训练的 URL 和世界大小等
def main():

    num_epochs_default = 200
    batch_size_default = 256  # 1024
    learning_rate_default = 0.1
    random_seed_default = 0
    model_dir_default = "saved_models"
    model_filename_default = "resnet_distributed.pth"

    # Each process runs on 1 GPU device specified by the local_rank argument.
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=0,
        help="Local rank. Necessary for using the torch.distributed.launch utility.",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        help="Number of training epochs.",
        default=num_epochs_default,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        help="Training batch size for one process.",
        default=batch_size_default,
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        help="Learning rate.",
        default=learning_rate_default,
    )
    parser.add_argument(
        "--random_seed", type=int, help="Random seed.", default=random_seed_default
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        help="Directory for saving models.",
        default=model_dir_default,
    )
    parser.add_argument(
        "--model_filename",
        type=str,
        help="Model filename.",
        default=model_filename_default,
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume training from saved checkpoint."
    )

    parser.add_argument(
        "--dist-url", default="env://", help="url used to set up distributed training"
    )

    # 开启的进程数(注意不是线程),不用设置该参数，会根据nproc_per_node自动设置
    parser.add_argument(
        "--world-size", default=2, type=int, help="number of distributed processes"
    )
    args = parser.parse_args()

    init_distributed_mode(args=args)

    local_rank = args.rank
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    random_seed = args.random_seed
    model_dir = args.model_dir
    model_filename = args.model_filename
    resume = args.resume

    # Create directories outside the PyTorch program
    # Do not create directory here because it is not multiprocess safe
    """
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    """
    model_filepath = os.path.join(model_dir, model_filename)
    os.makedirs(model_filepath, exist_ok=True)
    # We need to use seeds to make sure that the models initialized in different processes are the same
    set_random_seeds(random_seed=random_seed)

    # Encapsulate the model on the GPU assigned to the current process
    # model = torchvision.models.resnet18(pretrained=False)
    #models.resnet18,实例化一个未预训练的 ResNet-18 模型，将其移动到指定的设备（GPU）上，并使用 DistributedDataParallel 将其封装，以支持多 GPU 分布式训练。
    model = torchvision.models.resnet18(weights=None)

    device = torch.device("cuda:{}".format(local_rank))
    model = model.to(device)
    ddp_model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], output_device=local_rank
    )

    # We only save the model who uses device "cuda:0"
    # To resume, the device for the saved model would also be "cuda:0"
    if resume:
        map_location = {"cuda:0": "cuda:{}".format(local_rank)}
        ddp_model.load_state_dict(torch.load(model_filepath, map_location=map_location))

    # Prepare dataset and dataloader
    #定义数据预处理的转换操作，包括随机裁剪、随机水平翻转、张量化和标准化。加载 CIFAR-10 数据集的训练集和测试集，并应用定义的转换。
    transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    # Data should be prefetched
    # Download should be set to be False, because it is not multiprocess safe
    train_set = torchvision.datasets.CIFAR10(
        root="data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="data", train=False, download=True, transform=transform
    )

    # Restricts data loading to a subset of the dataset exclusive to the current process
    #为训练集创建一个 DistributedSampler，以确保每个 GPU 处理不同的数据子集。创建训练数据加载器和测试数据加载器，指定批量大小、采样器和工作进程数。
    train_sampler = DistributedSampler(dataset=train_set)

    train_loader = DataLoader(
        dataset=train_set, batch_size=batch_size, sampler=train_sampler, num_workers=8
    )
    # Test loader does not have to follow distributed sampling strategy
    test_loader = DataLoader(
        dataset=test_set, batch_size=128, shuffle=False, num_workers=8
    )

    #定义损失函数为交叉熵损失，优化器为随机梯度下降（SGD），并设置学习率、动量和权重衰减等参数。
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        ddp_model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-5
    )

    #记录训练开始时间。循环每个 epoch，在每个 epoch 开始时打印当前进程的本地排名和 epoch 信息。每 10 个 epoch，
    # 在主进程（local_rank 为 0 的进程）上评估模型并打印准确率。将模型设置为训练模式，遍历训练数据加载器，执行前向传播、计算损失、反向传播和优化步骤。最后，计算并打印训练总时间。
    st = time.time()
    # Loop over the dataset multiple times
    for epoch in range(num_epochs):

        print("Local Rank: {}, Epoch: {}, Training ...".format(local_rank, epoch))

        # Save and evaluate model routinely
        if epoch % 10 == 0:
            if local_rank == 0:
                accuracy = evaluate(
                    model=ddp_model, device=device, test_loader=test_loader
                )
                # torch.save(ddp_model.state_dict(), model_filepath)
                print("-" * 75)
                print("Epoch: {}, Accuracy: {}".format(epoch, accuracy))
                print("-" * 75)

        ddp_model.train()

        for data in train_loader:
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = ddp_model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    cost = time.time() - st
    if local_rank == 0:
        print("-" * 75)
        print("Epoch: {}, Cost: {:.2f}秒".format(epoch, cost))
        print("-" * 75)


if __name__ == "__main__":
    main()

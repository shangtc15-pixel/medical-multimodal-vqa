# Project:VQA
# Description:Main train file for VQA model
# Author:Sergio Tascon-Morales
# 这部分是代码的文档注释，描述了该项目是关于视觉问答（VQA）的，当前文件是 VQA 模型训练的主文件

# IMPORTANT: All configurations are made through the yaml config file which is located in config/<dataset>/<file>.yaml. The path to this file is
#           specified using CLI arguments, with --path_config <path_to_yaml_file> . If you don't use comet ml, set the parameter comet_ml to False
# 说明了所有配置都是通过 YAML 配置文件进行管理的，配置文件位于 config/<dataset>/<file>.yaml 路径下。可以通过命令行参数 --path_config <path_to_yaml_file> 指定配置文件路径。
# 如果不使用 Comet.ml，需要将参数 comet_ml 设置为 False。

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
import misc.io as io
from core.datasets import loaders_factory
from core.models import model_factory
from core.train_vault import criterions, optimizers, train_utils, looper, comet
import debugpy
import warnings

warnings.filterwarnings("ignore")
#忽略了代码运行过程中的警告信息，避免控制台被警告消息刷屏。
# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 10086))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as _:
#     pass
#5678 是 VS Code 调试配置中的默认连接端口。除非指定了主机和端口，否则主机默认为 127.0.0.1 。
#这部分代码是用于调试的，通过 debugpy 监听一个端口，等待调试器连接。在本例中，监听 localhost 的 10086 端口。如果调试器成功连接，则继续执行。如果发生异常，则忽略并继续运行。

# read config name from CLI argument --path_config
args = io.get_config_file_name()
#从命令行参数 --path_config 中读取配置名称,通过调用 io.get_config_file_name() 函数获取。

def main():
    # read config file,在主函数内部，使用 io.read_config() 函数读取之前获取到的配置文件路径所对应的配置内容，将其存储在 config 变量中。
    # 配置文件通常包含模型训练的各种参数和设置。
    config = io.read_config(args.path_config)

    # define device as gpu (if available) or cpu
    #根据配置文件中的 cuda 参数和系统是否支持 GPU，确定使用 GPU 或 CPU 作为训练设备。如果 config["cuda"] 为 True 且系统支持 CUDA，则使用 GPU，否则使用 CPU。
    device = torch.device(
        "cuda" if torch.cuda.is_available() and config["cuda"] else "cpu"
    )

    # load data
    #加载训练数据和验证数据。loaders_factory.get_vqa_loader() 函数根据提供的模式（“train” 或 “val”）、配置文件
    # 和是否打乱数据（训练数据打乱）来创建对应的数据加载器。同时，获取词汇表（问题和答案的词汇）以及未知答案的索引。
    train_loader, vocab_words, vocab_answers, index_unk_answer = (
        loaders_factory.get_vqa_loader("train", config, shuffle=True)
    )
    val_loader = loaders_factory.get_vqa_loader("val", config)

    # create model
    #通过调用 model_factory.get_vqa_model() 函数根据配置文件和词汇表创建 VQA 模型。这个函数会根据配置文件中的模型定义参数来实例化具体的模型架构。
    model = model_factory.get_vqa_model(config, vocab_words, vocab_answers)

    # load weights for the loss function. The weights are provided in the dataset. See the script compute_answer_weights.py to check how they were computed
    #检查配置文件中是否启用了加权损失函数。如果启用了，则调用 io.read_weights() 函数读取之前计算并保存的答案权重。
    # 这些权重通常用于在损失函数中对不同类别的样本赋予不同的权重，以处理类别不平衡等问题。如果没有启用加权损失或配置文件中没有相关设置，则 answer_weights 为 None。
    if "weighted_loss" in config:
        if config["weighted_loss"]:
            answer_weights = io.read_weights(
                config
            )  # if use of weights is required, read them from folder where they were previously saved using compute_answer_weights scripts
        else:
            answer_weights = None  # If false, just set variable to None
    else:
        answer_weights = None

    # create criterion
    #创建损失函数准则。criterions.get_criterion() 函数根据配置文件、设备类型、忽略的索引（未知答案索引）以及答案权重来创建相应的损失函数对象。
    # 损失函数用于衡量模型预测结果与真实标签之间的差异。
    criterion = criterions.get_criterion(
        config, device, ignore_index=index_unk_answer, weights=answer_weights
    )

    # create optimizer
    #通过 optimizers.get_optimizer() 函数根据配置文件和模型参数创建优化器。优化器用于更新模型参数以最小化损失函数.
    optimizer = optimizers.get_optimizer(config, model)

    # create LR scheduler
    #创建学习率调度器，使用 PyTorch 提供的 ReduceLROnPlateau。这个调度器会在监控指标（如验证损失）停止下降时，减少优化器的学习率，以帮助模型进一步收敛。
    scheduler = ReduceLROnPlateau(optimizer, "min")

    # initialize experiment
    #初始化实验相关的组件。train_utils.initialize_experiment() 函数根据配置文件、模型、优化器、配置文件路径以及是否监控指标越低越好的标志，返回实验的起始 epoch、Comet.ml 实验对象、早停对象、日志记录器和日志保存路径。
    start_epoch, comet_experiment, early_stopping, logbook, path_logs = (
        train_utils.initialize_experiment(
            config, model, optimizer, args.path_config, lower_is_better=True
        )
    )

    # log config info
    #使用日志记录器记录配置信息，将配置文件的内容以 “config” 为键记录到日志中，方便后续查看和分析。
    logbook.log_general_info("config", config)

    # decide which functions are used for training depending on number of possible answers (binary or not)
    #根据配置文件中可能答案的数量（是否为二元答案），通过 looper.get_looper_functions() 函数获取相应的训练和验证函数。不同的答案类型可能需要不同的训练和验证逻辑。
    train, validate = looper.get_looper_functions(config)

    # Consistency loss term
    #创建一致性损失项。criterions.ConsistencyLossTerm 是一个类，用于实现一致性损失，
    # 它根据配置文件和词汇表（将索引映射到单词）来初始化，旨在提高模型预测的一致性，增强泛化能力。
    consisterm = criterions.ConsistencyLossTerm(
        config, vocab_words=train_loader.dataset.map_index_word
    )

    # train loop
    #开始训练循环，从 start_epoch 到配置文件中指定的总 epoch 数。每个 epoch 表示对整个训练数据集的一次完整迭代。
    for epoch in range(start_epoch, config["epochs"] + 1):

        # train for one epoch
        #调用训练函数 train() 进行一个 epoch 的训练。
        train_epoch_metrics = train(
            train_loader,
            model,
            criterion,
            optimizer,
            device,
            epoch,
            config,
            logbook,
            comet_exp=comet_experiment,
            consistency_term=consisterm,
        )

        # log training metrics to comet, if required
       #如果启用了 Comet.ml 集成，则使用 comet.log_metrics() 函数将训练指标记录到 Comet.ml 实验中，方便后续在 Comet.ml 平台上查看和分析实验结果。
        comet.log_metrics(comet_experiment, train_epoch_metrics, epoch)

        # validate for one epoch
        #调用验证函数 validate() 进行一个 epoch 的验证
        val_epoch_metrics, val_results = validate(
            val_loader,
            model,
            criterion,
            device,
            epoch,
            config,
            logbook,
            comet_exp=comet_experiment,
            consistency_term=consisterm,
        )

        # log val metrics to comet, if required
        #如果启用了 Comet.ml，则将验证指标记录到 Comet.ml 实验中。
        comet.log_metrics(comet_experiment, val_epoch_metrics, epoch)

        # if val metric has stagnated, reduce LR
        #使用学习率调度器的 step() 方法，根据验证指标（由配置文件中的 metric_to_monitor 指定）来更新学习率。
        # 如果验证指标在一定 epoch 内没有改善，则减少学习率。
        scheduler.step(val_epoch_metrics[config["metric_to_monitor"]])

        # save validation answers for current epoch
        #调用 train_utils.save_results() 函数保存当前 epoch 的验证结果，包括验证答案等信息，保存路径由 path_logs 指定
        train_utils.save_results(val_results, epoch, config, path_logs)
        #将日志记录器中的内容保存到日志路径下，确保日志信息不会丢失。
        logbook.save_logbook(path_logs)
        #调用早停对象的 early_stopping() 方法，根据验证指标、监控的指标名称、模型、优化器和当前 epoch 来判断是否需要提前停止训练。
        # 如果验证指标在一定 epoch 内没有改善，则触发早停
        early_stopping(
            val_epoch_metrics, config["metric_to_monitor"], model, optimizer, epoch
        )

        # if patience was reached, stop train loop
        #检查是否满足早停条件，如果满足，则打印 “Early stopping” 信息并跳出训练循环，结束训练过程。
        if early_stopping.early_stop:
            print("Early stopping")
            break


if __name__ == "__main__":
    main()

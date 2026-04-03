# Project:
#   VQA
# Description:
#   Inference script
# Author: 
#   Sergio Tascon-Morales
"""
#inference.py 是一个用于执行 VQA（视觉问答）模型推理的脚本，主要功能包括：
模型加载与配置 ：从配置文件中读取参数，并加载训练好的 VQA 模型。
数据加载 ：加载训练集、验证集和测试集的数据。
推理过程 ：使用加载的模型对测试集、验证集和训练集进行推理，计算相应的指标和结果。
结果保存 ：将推理结果保存到指定的日志目录中。
"""
import os 
import yaml 
from os.path import join as jp
import comet_ml 
import numpy as np
import random
import torch 
import torch.nn as nn 
import misc.io as io
from misc import printer
from core.datasets import loaders_factory
from core.models import model_factory
from core.train_vault import criterions, optimizers, train_utils, looper, comet


# read config name from CLI argument --path_config
args = io.get_config_file_name()

def main():
    # read config file
    config = io.read_config(args.path_config)

    config['train_from'] = 'best' # set this parameter to best so that best model is loaded for validation part
    config['comet_ml'] = False

    device = torch.device('cuda' if torch.cuda.is_available() and config['cuda'] else 'cpu')

    # load data
    #使用数据加载器工厂 loaders_factory 加载训练集、验证集和测试集的数据，并获取词汇表和未知答案索引。
    train_loader, vocab_words, vocab_answers, index_unk_answer = loaders_factory.get_vqa_loader('train', config)
    
    val_loader = loaders_factory.get_vqa_loader('val', config)

    test_loader = loaders_factory.get_vqa_loader('test', config)

    # create model
    #根据配置文件和词汇表，创建 VQA 模型实例。
    model = model_factory.get_vqa_model(config, vocab_words, vocab_answers)

   #检查配置文件中是否启用了加权损失函数，如果启用则读取答案权重，否则设置权重为 None。
    if 'weighted_loss' in config:
        if config['weighted_loss']:
            answer_weights = io.read_weights(config) # if use of weights is required, read them from folder where they were previously saved using compute_answer_weights scripts
        else:
            answer_weights = None # If false, just set variable to None
    else:
        answer_weights = None

    # create criterion
    #根据配置文件、设备类型、忽略索引和权重创建损失函数准则
    criterion = criterions.get_criterion(config, device, ignore_index = index_unk_answer, weights=answer_weights)
    #创建一致性损失项，用于在推理过程中考虑答案的一致性。
    consisterm = criterions.ConsistencyLossTerm(config)

    # create optimizer
    #创建优化器实例。
    optimizer = optimizers.get_optimizer(config, model)
    #初始化实验，加载最佳模型权重，并获取最佳 epoch 等信息。
    best_epoch, _, _, _, path_logs = train_utils.initialize_experiment(config, model, optimizer, args.path_config, lower_is_better=True)

    # decide which functions are used for training depending on number of possible answers (binary or not)
    #获取测试和验证的循环函数，用于执行推理过程。
    _, test = looper.get_looper_functions(config, test=True)
    _, validate = looper.get_looper_functions(config)

    #打印一个分节标题，表示开始使用最佳模型进行推理。
    printer.print_section('Inference with best model')

    # infer test set
    #对测试集执行推理，计算指标和结果，并保存结果。
    metrics, results = test(test_loader, model, criterion, device, 0, config, None, consistency_term=consisterm) 
    print("Test set was evaluated for epoch", best_epoch-1, "which was the epoch with the lowest", config['metric_to_monitor'], "during training")
    print(metrics)
    train_utils.save_results(results, 0, config, path_logs) # test results saved as epoch 0

    printer.print_line()

    # Infer val set (again, for debugging purposes)
    #对验证集执行推理，计算指标和结果，并保存结果。
    metrics_val, results_val = validate(val_loader, model, criterion, device, 2000, config, None, consistency_term=consisterm)
    print("Metrics after inference on the val set, best epoch")
    print(metrics_val)
    train_utils.save_results(results_val, 2000, config, path_logs)

    printer.print_line()

    # produce results for the train data too, for the best epoch
    #对训练集执行推理，计算指标和结果，并保存结果。
    metrics_train, results_train = validate(train_loader, model, criterion, device, 1000, config, None, consistency_term=consisterm)
    print("Metrics after inference on the train set, best epoch")
    print(metrics_train)
    train_utils.save_results(results_train, 1000, config, path_logs)

    #打印一个分节标题，表示开始使用最后一个模型进行推理。更新配置以加载最后一个模型，并重新创建模型。
    printer.print_section('Inference with last model')

    # produce results for the train data, for the last epoch
    config['train_from'] = 'last'
    model = model_factory.get_vqa_model(config, vocab_words, vocab_answers)

    #重新创建损失函数准则和优化器，并初始化实验以加载最后一个模型的权重。
    # create criterion
    criterion = criterions.get_criterion(config, device, ignore_index = index_unk_answer)

    # create optimizer
    optimizer = optimizers.get_optimizer(config, model)

    # update model's weights
    best_epoch, _, _, _, path_logs = train_utils.initialize_experiment(config, model, optimizer, args.path_config, lower_is_better=True)

    #对验证集执行推理，计算指标和结果，并保存结果。
    metrics_val, results_val = validate(val_loader, model, criterion, device, 2001, config, None, consistency_term=consisterm)
    print("Metrics after inference on the val set, last epoch")
    print(metrics_val)
    train_utils.save_results(results_val, 2001, config, path_logs)

    printer.print_line()
    #对训练集执行推理，计算指标和结果，并保存结果。
    metrics_train, results_train = validate(train_loader, model, criterion, device, 1001, config, None, consistency_term=consisterm)
    print("Metrics after inference on the train set, last epoch")
    print(metrics_train)
    train_utils.save_results(results_train, 1001, config, path_logs)
#判断脚本是否作为主程序运行，如果是，则调用 main() 函数启动推理流程。
if __name__ == '__main__':
    main()
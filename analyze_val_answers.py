# Project:
#   VQA
# Description:
#   Script to analyze validation answers by question type
# Author: 
#   Sergio Tascon-Morales
'''
analyse-val-answer.py 是一个用于分析验证集答案的脚本，主要功能包括：
读取配置和数据 ：从配置文件中读取参数，加载验证集或测试集的问题 - 答案对、答案索引映射以及模型在最佳 epoch 的答案数据。
分组答案 ：根据问题类型对答案进行分组。
计算准确率 ：计算每个问题类型以及总体的准确率，并将结果返回。
'''
import os 
from os.path import join as jp
import torch 
import json
import pickle
import misc.io as io
from matplotlib import pyplot as plt
import random
import numpy as np
from PIL import Image
from misc import general
from plot import plot_factory

#导入所需的库和模块，为后续的文件操作、数据加载、准确率计算等提供支持。
# 定义了要展示的样本数量、目标问题类型和要分析的数据子集。
samples_to_show = 10
desired_q_type = 'inside'
subsi = 'val' # which subset to analyze. val or test. If test, inference answers (0) have to be available

# read config name from CLI argument --path_config
#从命令行参数中获取配置文件的名称，通过调用 io.get_config_file_name() 函数实现。
args = io.get_config_file_name()
#定义 acc 函数，用于计算预测答案和真实答案之间的准确率
def acc(pred, gt):
    return torch.eq(pred, gt).sum()/pred.shape[0]
#定义 get_pred_ans 函数，用于从预测数据中获取指定索引对应的答案。
def get_pred_ans(data, index):
    data_np = data.numpy()
    for i in range(data_np.shape[0]): # each row
        if data_np[i, 0] == index:
            return data_np[i, 1]

#定义 compute_accuracies 函数，构建日志路径和最佳检查点信息文件路径，并检查文件是否存在。
def compute_accuracies(config, config_file_name, subsi):
    # path to logs
    path_logs = jp(config['logs_dir'], config['dataset'], config_file_name)

    path_best_info = jp(path_logs, 'best_checkpoint_info.pt')
    if not os.path.exists(path_best_info):
        raise FileNotFoundError

    # read subset's qa pairs
    #构建问题 - 答案对文件路径，检查文件存在性，并加载文件内容。
    path_qa = jp(config['path_qa'], 'qa', subsi + 'qa.json')
    if not os.path.exists(path_qa):
        raise FileNotFoundError
    with open(path_qa, 'r') as f:
        qa_pairs_val = json.load(f)

    # read answer to index map
    #构建答案到索引映射文件路径，检查文件存在性，并加载文件内容。将映射反转为索引到答案的映射。
    path_map = jp(config['path_qa'], 'processed', 'map_answer_index.pickle')
    if not os.path.exists(path_map):
        raise FileNotFoundError
    with open(path_map, 'rb') as f:
        map_answer_index = pickle.load(f)
        map_index_answer = {v:k for k,v in map_answer_index.items()} # invert to have in inverted order

    # load info about best epoch
    #加载最佳 epoch 的信息，并根据分析的数据子集（验证集或测试集）加载相应的答案数据。
    info = torch.load(path_best_info)
    if subsi == 'val':
        answers_val_best_epoch = torch.load(jp(path_logs, 'answers', 'answers_epoch_' + str(info['epoch']) + '.pt'))
    elif subsi == 'test':
        answers_val_best_epoch = torch.load(jp(path_logs, 'answers', 'answers_epoch_0.pt'))

    # get gt and predicted answers for each question type
    #调用 general.group_answers_by_type 函数，将答案按问题类型进行分组，获取预测答案和真实答案的分组字典以及问题类型列表。
    dict_val_groups_pred, dict_val_groups_gt, q_types = general.group_answers_by_type(answers_val_best_epoch, qa_pairs_val, map_answer_index)

    # for each type, compute accuracy and print it
    #对每个问题类型，计算准确率并存储在字典中。同时累加正确回答的数量和总问题数。
    total_unique_questions = 0
    total_right = 0
    mazamorra = torch.zeros_like(answers_val_best_epoch)
    accuracies = {}
    for (question_type, ans_pred), (_, ans_gt) in zip(dict_val_groups_pred.items(), dict_val_groups_gt.items()):
        assert ans_pred.shape[0] == ans_gt.shape[0]
        accuracies[question_type] = 100*acc(ans_pred, ans_gt).item()
        total_right += torch.eq(ans_pred, ans_gt).sum().item()
        total_unique_questions += ans_gt.shape[0]
        #print(question_type, "{:.2f}".format(100*acc(ans_pred, ans_gt).item()))

    #计算总体准确率，并将其添加到准确率字典中，最后返回该字典。
    accuracies['overall'] = 100*(total_right/total_unique_questions)
    #print('Overall: ', "{:.2f}".format(100*acc(mazamorra[:,0], mazamorra[:,1]).item()))

    return accuracies

#定义主函数 main()，读取配置文件内容，获取配置文件名，调用 compute_accuracies 函数计算准确率，并打印结果。
def main():
    # read config file
    config = io.read_config(args.path_config)
    # get config file name
    config_file_name = args.path_config.split('/')[-1].split('.')[0]

    accuracies = compute_accuracies(config, config_file_name, subsi)

    print(accuracies)

if __name__ == '__main__':
    main()
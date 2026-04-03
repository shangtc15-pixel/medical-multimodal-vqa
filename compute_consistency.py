# Project:
#   VQA
# Description:
#   Script to compute consistency after having performed inference with a model 
# Author: 
#   Sergio Tascon-Morales
'''
#compute-consistency.py 是一个用于计算 VQA（视觉问答）模型推理结果一致性的脚本。其主要功能包括：
加载配置和数据 ：从配置文件中读取参数，加载推理结果和相关数据。
计算一致性 ：根据推理结果，计算模型在不同问题类型或数据子集上的一致性指标。
结果输出 ：打印一致性结果，帮助评估模型的稳定性和可靠性。
'''
import os 
from os.path import join as jp
import torch 
import json
import pickle
import misc.io as io
from matplotlib import pyplot as plt
from misc import printer
import numpy as np
from PIL import Image
from tqdm import tqdm
from metrics.metrics import consistency, consistencies_q2_q3
from collections import Counter
from misc import general, dirs
from plot import plot_factory as pf

#设置 PyTorch 的随机种子为 1234，确保脚本运行结果具有可重复性。
torch.manual_seed(1234) # use same seed for reproducibility
#定义 get_pred_ans 函数，用于从预测数据中获取指定索引对应的答案。
def get_pred_ans(data, index):
    data_np = data.numpy()
    for i in range(data_np.shape[0]): # each row
        if data_np[i, 0] == index:
            return data_np[i, 1]
#定义 add_predictions_to_qa_dict 函数，将预测结果添加到问题 - 答案字典中。使用 tqdm 显示进度条。
def add_predictions_to_qa_dict(data, predictions, mia):
    print("Adding precitions to qa dict ...")
    for e in tqdm(data):
        question_id = int(e['question_id'])
        ans_pred = get_pred_ans(predictions, question_id)
        e['pred'] = mia[ans_pred]
    return data
#从命令行参数中获取配置文件的名称，通过调用 io.get_config_file_name() 函数实现。
# read config name from CLI argument --path_config
args = io.get_config_file_name()
#定义 compute_consistency 函数，构建日志路径和不一致数据保存路径，并创建相应的文件夹。
def compute_consistency(config, config_file_name, q3_too=False):

    path_logs = jp(config['logs_dir'], 'idrid_regions_single', config_file_name)
    path_inconsistencies = jp(path_logs, 'inconsistencies')
    dirs.create_folder(path_inconsistencies)
    dirs.create_folders_within_folder(path_inconsistencies, ['zero', 'one', 'two'])

    # path to images and to masks
    #构建测试图像和掩码的路径。
    path_images = jp(config['path_img'], 'test')
    path_masks = jp(config['path_masks'], 'test', 'maskA')
    #构建最佳检查点信息文件路径，并检查文件是否存在，不存在则抛出异常。
    path_best_info = jp(path_logs, 'best_checkpoint_info.pt')
    if not os.path.exists(path_best_info):
        raise FileNotFoundError

    # read validation qa pairs
    #构建测试问题 - 答案对文件路径，检查文件存在性，并加载文件内容。
    path_qa = jp(config['path_qa'], 'qa', 'testqa.json')
    if not os.path.exists(path_qa):
        raise FileNotFoundError
    with open(path_qa, 'r') as f:
        qa_pairs_test = json.load(f)
    #构建答案到索引映射文件路径，检查文件存在性，并加载文件内容。将映射反转为索引到答案的映射。
    # read answer to index map
    path_map = jp(config['path_qa'], 'processed', 'map_answer_index.pickle')
    if not os.path.exists(path_map):
        raise FileNotFoundError
    with open(path_map, 'rb') as f:
        map_answer_index = pickle.load(f)
        map_index_answer = {v:k for k,v in map_answer_index.items()} # inver to have in inverted order
    #加载最佳 epoch 的测试答案数据。
    # load info about best epoch
    answers_test_best_epoch = torch.load(jp(path_logs, 'answers', 'answers_epoch_0.pt'))

    #将预测结果添加到问题 - 答案字典中。
    qa_pairs_test = add_predictions_to_qa_dict(qa_pairs_test, answers_test_best_epoch, map_index_answer)
    #根据是否计算 Q3 类型的一致性，调用相应的函数计算一致性指标并返回。若不计算 Q3 类型的一致性，
    # 则返回计算的一致性值乘以 100（转换为百分比）。
    if q3_too:
        c = consistencies_q2_q3(qa_pairs_test)
        return c
    else:
        c = consistency(qa_pairs_test)
        return c*100

    

#定义主函数 main()，读取配置文件内容，获取配置文件名，
# 调用 compute_consistency 函数计算一致性，并打印结果。
def main():
    # read config file
    config = io.read_config(args.path_config)
    # get config file name
    config_file_name = args.path_config.split('/')[-1].split('.')[0]
    # path to logs

    c = compute_consistency(config, config_file_name)
    print('Consistency:', "{:.2f} %".format(c))


if __name__ == '__main__':
    main()
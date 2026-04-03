# Project:
#   VQA
# Description:
#   Script to compute answer weights 
# Author: 
#   Sergio Tascon-Morales
'''
compute-answer-weight.py 是一个用于计算视觉问答（VQA）任务中答案权重的脚本。其主要功能是：
读取配置文件 ：从配置文件中获取路径和参数设置。
加载训练数据 ：从指定路径加载预处理后的训练数据。
统计答案频率 ：统计训练数据中每个答案的出现次数。
计算权重 ：根据答案的频率计算权重，用于在损失函数中对不同答案类别进行加权，以处理类别不平衡问题。
保存权重 ：将计算得到的权重保存到指定文件中，供后续训练使用。

'''
from os.path import join as jp
import torch 
import pickle
import misc.io as io
from misc import dirs
from collections import Counter

torch.manual_seed(1234) # use same seed for reproducibility

# read config name from CLI argument --path_config
#从命令行参数中获取配置文件的名称，通过调用 io.get_config_file_name() 函数实现。
args = io.get_config_file_name()
#定义主函数 main()，读取配置文件内容并存储在 config 变量中。
def main():
    # read config file
    config = io.read_config(args.path_config)

    #构建权重输出文件夹路径，并创建该文件夹（如果不存在）。指定权重输出文件的路径。
    path_output = jp(config['path_qa'], 'answer_weights')
    dirs.create_folder(path_output)
    path_output_file = jp(path_output, 'w.pt')
    #构建训练数据输入文件夹路径和文件路径。
    path_input = jp(config['path_qa'], 'processed')
    path_input_file = jp(path_input, 'trainset.pickle')

    # read train set
    #打开并加载训练数据文件，训练数据通常包含问题、答案等信息。
    with open(path_input_file, 'rb') as f:
        data = pickle.load(f)

    # group all answers
    #根据数据集类型（如 'gqa'），收集所有答案的索引。对于不同的数据集格式，答案可能存储在不同的键下，此处进行统一收集
    if config['dataset'] == 'gqa':
        answers = [e['ma_index'] for e in data] + [e['sa_index'] for e in data]
    else:
        answers = [e['answer_index'] for e in data]
    #使用 Counter 统计每个答案索引的出现次数，并获取按频率排序的答案列表。然后将列表转换为字典形式，方便后续操作。
    countings = Counter(answers).most_common()
    countings_dict = {e[0]:e[1] for e in countings}
    #初始化一个全零的张量用于存储权重，权重的数量与答案类别数一致。然后根据每个答案索引的出现次数填充权重张量。
    weights = torch.zeros(len(countings_dict))
    for i in range(weights.shape[0]):
        weights[i] = countings_dict[i]

    # normalize weights as suggested in https://discuss.pytorch.org/t/weights-in-weighted-loss-nn-crossentropyloss/69514
    #根据给定的URL中的建议，对权重进行归一化处理。
    # 这里采用的方法是将每个权重值设置为 1 减去该类别出现次数占总次数的比例，这样类别出现次数越多，其对应的权重值越小，反之亦然。
    weights = 1 - weights/weights.sum()

    # save weights to target file
    #将计算得到的权重张量保存到指定的输出文件中。
    torch.save(weights, path_output_file)

if __name__ == '__main__':
    main()
# Project:
#   VQA
# Description:
#   Dataset class for a classifier
# Author: 
#   Sergio Tascon-Morales
'''
该代码定义了一个用于视觉问答（VQA）任务的分类数据集类，
继承自PyTorch的Dataset基类。
其核心功能是整合视觉特征、掩膜数据及分类标签，
构建可供模型训练/测试的数据样本。
在初始化时接收数据子集标识（训练/验证/测试）、配置参数、预加载的视觉特征数据集和掩膜数据集，
通过read_data方法从指定路径的pickle文件中加载分类任务专用的元数据（包含图像名、答案标签及真值索引等信息）。
当通过索引访问数据时，__getitem__方法会基于当前样本的元数据，从独立的视觉特征集和掩膜集中检索对应的视觉张量和掩膜张量，
组合成包含视觉输入、掩膜标记及分类标签的字典对象。
特别地，在非测试场景下还会保留原始答案的索引值用于训练监督。数据集长度由分类元数据的条目数量决定，
完整实现了数据加载管道与多模态特征的关联匹配。

'''

from os.path import join as jp
import pickle
from torch.utils.data import Dataset
# 类定义与初始化
class ClassificationDataset(Dataset):
    def __init__(self, subset, config, dataset_visual, dataset_mask):
        #  # 初始化数据子集标识（train/val/test）、配置参数、视觉/掩膜数据集对象
        self.subset = subset
        self.config = config
        self.dataset_visual = dataset_visual
        self.dataset_mask = dataset_mask
        ## 构建分类任务元数据存储路径
        self.path_classif = jp(config['path_qa'], 'classif')
        ## 加载预处理好的分类元数据
        self.read_data(self.path_classif)

    ### 元数据加载方法
    def read_data(self, path_files):
        # # 根据子集名称动态拼接pickle文件路径（如 trainset.pickle）
        path_dataset = jp(path_files, self.subset + 'set.pickle')
        # 反序列化存储的问题-答案对、图像关联数据及标注索引
        with open(path_dataset, 'rb') as f:
                    self.dataset_classif = pickle.load(f)

    ### 数据样本生成逻辑
    def __getitem__(self, index):
        sample = {}

        # get qa pair,提取当前索引对应的元数据项
        item = self.dataset_classif[index]

        # get visual通过图像名从独立视觉数据集获取预处理特征张量
        visual = self.dataset_visual.get_by_name(item['image'])['visual']
        # # 通过掩膜ID从掩膜数据集加载分割掩膜
        mask = self.dataset_mask.get_by_name(item['mask'])['mask']
        # 构建多模态输入字典
        sample['visual'] = visual
        sample['maskA'] = mask
        # 标签处理逻辑：测试集仅需答案标签，训练/验证集附加原始标注索引
        if self.subset == 'test':
            sample['label'] = item['answer']
        else:
            sample['label'] = item['answer']
            sample['index_gt'] = item['index_gt']

        return sample

    ### 数据集规模获取
    def __len__(self):
        # 返回分类元数据条目总数，控制数据加载器迭代范围
        return len(self.dataset_classif)
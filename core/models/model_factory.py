# Project:
#   VQA
# Description:
#   Script for providing models
# Author: 
#   Sergio Tascon-Morales

'''
这段代码是视觉问答（VQA）模型的模型提供脚本，
提供了两个主要函数：获取视觉问答模型和获取视觉特征提取模型。它根据配置参数动态地创建和配置模型，
并在需要时将模型转换为数据并行模式并移动到 GPU 上。
'''

'''
导入模块：
torch.nn as nn：导入 PyTorch 的神经网络模块，用于构建和操作神经网络模型。
from . import models：导入项目中的 models 模块，该模块包含定义的各种 VQA 模型。
from .components import image：导入项目中的 image 模块，该模块包含图像特征提取相关的组件和函数。'''
import torch.nn as nn
from . import models
from .components import image

'''
定义 get_vqa_model 函数：
参数：
config：配置字典，包含模型的超参数和其他配置信息。
vocab_words：词汇表，包含所有可能的单词。
vocab_answers：答案词汇表，包含所有可能的答案。
功能：
使用 getattr 函数从 models 模块中动态获取指定的模型类。
根据配置参数、词汇表和答案词汇表创建模型实例。
'''
def get_vqa_model(config, vocab_words, vocab_answers):
    # function to provide a vqa model

    model = getattr(models, config['model'])(config, vocab_words, vocab_answers)

'''
数据并行和 CUDA 支持：
检查配置中是否启用了数据并行 (data_parallel) 和 CUDA 支持 (cuda)。
如果两者都启用，则将模型包装在 nn.DataParallel 中，以支持多 GPU 并行计算，并将模型移动到 GPU 上。
'''
    if config['data_parallel'] and config['cuda']:
        model = nn.DataParallel(model).cuda()

    return model

'''
定义 get_visual_model 函数：
参数：
config：配置字典，包含模型的超参数和其他配置信息。
功能：
调用 image.get_visual_feature_extractor 函数，根据配置创建视觉特征提取模型。

'''
def get_visual_model(config):
    # create model for visual feature extraction and move it to the gpu if required, after making it parallel, if required
    model = image.get_visual_feature_extractor(config)
'''
数据并行和 CUDA 支持：
检查配置中是否启用了数据并行 (data_parallel) 和 CUDA 支持 (cuda)。
如果两者都启用，则将模型包装在 nn.DataParallel 中，以支持多 GPU 并行计算，并将模型移动到 GPU 上。
'''
    if config['data_parallel'] and config['cuda']:
        model = nn.DataParallel(model).cuda()

    return model

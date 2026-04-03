# Project:
#   VQA
# Description:
#   Definitions for multimodal fusion schemes
# Author: 
#   Sergio Tascon-Morales
'''
这段代码主要实现了多模态融合方案，用于将两种不同模态的特征进行融合。它提供了获取融合器的函数和三种不同的融合方法类，分别是拼接融合、逐元素相乘融合和逐元素相加融合。
整体功能
代码定义了一个多模态融合模块，包含以下内容：
获取融合器的函数：get_fuser 根据指定的融合方法，返回相应的融合器实例和融合后的特征维度大小。
三种融合方法类：ConcatenationFusion、HadamardFusion 和 AdditionFusion，分别实现了特征拼接、逐元素相乘和逐元素相加的融合方式。
'''
from torch import nn
import torch

'''
获取融合器的函数
函数 get_fuser 用于根据指定的融合方法，返回相应的融合器实例和融合后的特征维度大小。
参数：
    fusion_method：指定融合方法的字符串，可以是 'cat'（拼接）、'mul'（逐元素相乘）或 'sum'（逐元素相加）。
    size_dim_1_a 和 size_dim1_b：分别是两个输入特征在第一个维度上的大小。
返回值：
    fuser：融合器实例。
    fused_size：融合后的特征在第一个维度上的大小。
函数逻辑：
    如果 fusion_method 包含 'cat'，则创建一个 ConcatenationFusion 实例，融合后的特征维度是两个输入维度之和。
    如果 fusion_method 包含 'mul'，则创建一个 HadamardFusion 实例，融合后的特征维度与第一个输入的维度相同。
    如果 fusion_method 包含 'sum'，则创建一个 AdditionFusion 实例，融合后的特征维度与第一个输入的维度相同。
    如果不支持所给定的融合方法，则抛出 ValueError 异常
'''
def get_fuser(fusion_method, size_dim_1_a, size_dim1_b):

    if 'cat' in fusion_method:
        fuser = ConcatenationFusion()
        fused_size = size_dim_1_a + size_dim1_b
    elif 'mul' in fusion_method:
        fuser = HadamardFusion()
        fused_size = size_dim_1_a
    elif 'sum' in fusion_method:
        fuser = AdditionFusion()
        fused_size = size_dim_1_a
    else:
        raise ValueError("Unsupported fusion method")

    return fuser, fused_size

'''
拼接融合类
类 ConcatenationFusion 实现了特征拼接的融合方式。
初始化方法：初始化时，将融合操作设置为 torch.cat。
前向传播方法：将两个输入张量在维度 1 上进行拼接，返回拼接后的张量。
'''

class ConcatenationFusion(nn.Module):
    # concatenates two [B, L] tensors
    def __init__(self):
        super().__init__()
        self.fuser = torch.cat
    def forward(self, x_1, x_2):
        return self.fuser((x_1, x_2), dim=1)  # [B, 2L]

'''
逐元素相乘融合类
类 HadamardFusion 实现了逐元素相乘的融合方式。
初始化方法：初始化时，将融合操作设置为 torch.mul。
前向传播方法：将两个输入张量逐元素相乘，返回相乘后的张量。
'''
class HadamardFusion(nn.Module):
    # Element-wise multiplication
    def __init__(self):
        super().__init__()
        self.fuser = torch.mul
    def forward(self, x_1, x_2):
        return self.fuser(x_1, x_2) # [B, L]

'''
逐元素相加融合类
类 AdditionFusion 实现了逐元素相加的融合方式。
初始化方法：初始化时，将融合操作设置为 torch.add。
前向传播方法：将两个输入张量逐元素相加，返回相加后的张量。
'''
class AdditionFusion(nn.Module):
    # Addition of two tensors
    def __init__(self):
        super().__init__()
        self.fuser = torch.add
    def forward(self, x_1, x_2):
        return self.fuser(x_1, x_2) # [B, L]
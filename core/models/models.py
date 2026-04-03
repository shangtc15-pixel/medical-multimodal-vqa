# Project:
#   VQA
# Description:
#   Model classes definition
# Author:
#   Sergio Tascon-Morales

'''
这段代码定义了用于视觉问答（VQA）任务的模型类，包括一个基础模型类和几个扩展模型类。以下是具体介绍：
整体功能
代码定义了多个模型类，用于处理视觉问答任务。
这些模型类集成了图像特征提取、文本特征提取、注意力机制、多模态特征融合和分类等功能。
基础模型类 VQA_Base 提供了标准的 VQA 处理流程，而扩展模型类 VQARS_1 和 SQuINT 则在基础类的基础上进行了功能扩展，以适应特定的 VQA 变体需求。此外，还定义了一个 CrossAttentionFusion 类，用于实现视觉和文本特征之间的交叉注意力融合。
'''

import torch
import torch.nn as nn
from torchvision import transforms
from .components.attention import apply_attention
from .components import image, text, attention, fusion, classification

'''
VQA_Base 类定义：继承自 nn.Module，为基础 VQA 模型类。
__init__ 方法：初始化模型的各个组件。
    属性初始化：从配置中获取视觉特征大小、问题特征大小、是否使用预提取视觉特征、是否使用注意力机制以及注意力量。
    视觉特征提取模块：如果未使用预提取特征，则调用 image.get_visual_feature_extractor 创建图像特征提取模块。
    文本特征提取模块：调用 text.get_text_feature_extractor 创建文本特征提取模块。
    注意力模块：如果使用注意力机制，则创建注意力模块并更新视觉特征大小；否则，创建平均池化层。
    多模态融合模块：调用 fusion.get_fuser 创建多模态融合模块。
    分类器：调用 classification.get_classfier 创建分类器。
forward 方法：定义前向传播过程。
    视觉特征提取：如果未使用预提取特征，则通过图像特征提取模块提取视觉特征。
    L2 归一化：对视觉特征进行 L2 归一化，以确保特征的数值稳定性。
    文本特征提取：通过文本特征提取模块提取文本特征。
    注意力应用：如果使用注意力机制，则应用注意力模块；否则，使用平均池化将视觉特征缩减为向量。
    多模态融合：将视觉特征和文本特征进行融合。
    分类：将融合后的特征传递给分类器，得到预测结果并返回。
'''
class VQA_Base(nn.Module):
    # base class for simple VQA model
    def __init__(self, config, vocab_words, vocab_answers):
        super().__init__()
        self.visual_feature_size = config["visual_feature_size"]
        self.question_feature_size = config["question_feature_size"]
        self.pre_visual = config["pre_extracted_visual_feat"]
        self.use_attention = config["attention"]
        self.number_of_glimpses = config["number_of_glimpses"]
        self.visual_size_before_fusion = (
            self.visual_feature_size
        )  # 2048 by default, changes if attention

        # Create modules for the model

        # 视觉特征提取模块创建 if necesary, create module for offline visual feature extraction
        if not self.pre_visual:
            self.image = image.get_visual_feature_extractor(config)

        # 文本特征提取模块创建 create module for text feature extraction
        self.text = text.get_text_feature_extractor(config, vocab_words)

        # if necessary, create attention module注意力机制模块创建
        if self.use_attention:
            self.visual_size_before_fusion = (
                self.number_of_glimpses * self.visual_feature_size
            )
            self.attention_mechanism = attention.get_attention_mechanism(config)
        else:
            self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

        # 多模态融合模块创建 create multimodal fusion module
        self.fuser, fused_size = fusion.get_fuser(
            config["fusion"], self.visual_size_before_fusion, self.question_feature_size
        )

        # 分类器创建create classifier
        self.classifer = classification.get_classfier(fused_size, config)

    def forward(self, v, q):
        # if required, extract visual features from visual input
        if not self.pre_visual:
            v = self.image(v)  # [B, 2048, 14, 14]

        # l2 norm
        v = v / (v.norm(p=2, dim=1, keepdim=True).expand_as(v) + 1e-8)

        # extract text features
        q = self.text(q)

        # if required, apply attention
        if self.use_attention:
            v = self.attention_mechanism(v, q)  # should apply attention too
        else:
            v = self.avgpool(v).squeeze_()  # [B, 2048]

        # apply multimodal fusion
        fused = self.fuser(v, q)

        # apply MLP
        x = self.classifer(fused)

        return x

'''
VQARS_1 类定义：继承自 VQA_Base，为区域-based VQA 模型，支持单个掩码。
__init__ 方法：调用父类的初始化方法，并创建 CrossAttentionFusion 模块。
forward 方法：覆盖父类的前向传播方法，增加对掩码的支持。
    视觉特征提取：将输入图像与掩码相乘，生成掩码图像，并提取视觉特征。
    其他步骤：与父类的前向传播方法类似，但使用掩码图像进行视觉特征提取。'''
class VQARS_1(VQA_Base):
    # First model for region-based VQA, with single mask. Input image is multiplied with the mask to produced a masked version which is sent to the model as normal
    def __init__(self, config, vocab_words, vocab_answers):
        # call mom
        super().__init__(config, vocab_words, vocab_answers)
        self.vq_fuser = CrossAttentionFusion().cuda()

    # override forward method to accept mask
    def forward(self, v, q, m):
        # if required, extract visual features from visual input
        if self.pre_visual:
            raise ValueError("This model does not allow pre-extracted features")
        else:
            v = self.image(torch.mul(v, m))  # [B, 2048]   MASK IS INCLUDED HERE

        # l2 norm
        v = v / (v.norm(p=2, dim=1, keepdim=True).expand_as(v) + 1e-8)
        # extract text features
        q = self.text(q)  # [B, 1024]

        # if required, apply attention
        if self.use_attention:
            v = self.attention_mechanism(v, q) # should apply attention too
        else:
            v = self.avgpool(v).squeeze_() # [B, 2048]

        # apply multimodal fusion
        fused = self.fuser(v, q)

        # fused = self.vq_fuser(v, q)
        # print(output.shape)  # [B, 1024]

        # apply MLP
        x = self.classifer(fused)

        return x

'''
SQuINT 类定义：继承自 VQARS_1，为 SQuINT 模型的实现。
__init__ 方法：调用父类的初始化方法。
forward 方法：覆盖父类的前向传播方法，增加返回注意力图的功能。
    视觉特征提取：将输入图像与掩码相乘，生成掩码图像，并提取视觉特征。
    注意力应用：应用注意力机制，并获取注意力图。
    其他步骤：与父类的前向传播方法类似，但返回注意力图。分析。
'''
class SQuINT(VQARS_1):
    # SQuINTed version of model 1. See Selvaraju et al. 2020 (CVPR). Re-implemented for comparison purposes, since their code is not open-source.
    def __init__(self, config, vocab_words, vocab_answers):
        super().__init__(config, vocab_words, vocab_answers)

    # override forward so that attention maps are returned too
    def forward(self, v, q, m):
        # if required, extract visual features from visual input
        if self.pre_visual:
            raise ValueError("This model does not allow pre-extracted features")
        else:
            v = self.image(torch.mul(v, m))  # [B, 2048, 14, 14]   MASK IS INCLUDED HERE

        # extract text features
        q = self.text(q)

        # if required, apply attention
        if self.use_attention:
            v, maps = self.attention_mechanism(
                v, q, return_maps=True
            )  # should apply attention too
        else:
            raise ValueError("Attention is necessary for SQuINT")

        # apply multimodal fusion
        fused = self.fuser(v, q)

        # apply MLP
        x = self.classifer(fused)

        return x, maps

'''
初始化方法：
    定义了一个多头注意力模块，用于视觉和文本特征之间的交叉注意力计算。
    包含一个文本特征投影层，将文本特征的维度转换为与视觉特征相同的维度。
前向传播方法：
    将视觉特征和文本特征转换为适合多头注意力模块的形状。
    使用多头注意力机制，以文本特征为查询，视觉特征为键和值，计算交叉注意力。
    返回注意力融合后的文本特征。
'''
class CrossAttentionFusion(nn.Module):
    # 定义交叉注意力融合类
    def __init__(self, dim=2048, heads=8):
        # # 初始化方法，dim为特征维度大小，默认为2048，heads为注意力头数，默认为8
        super().__init__()
        # # 创建多头注意力模块，用于计算交叉注意力，embed_dim为特征维度大小，num_heads为注意力头数
        self.multihead_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads)
        # self.v_proj = nn.Linear(2048, 1024).cuda()
        ## 创建线性层，将文本特征从1024维度投影到2048维度，以匹配视觉特征的维度
        self.q_proj = nn.Linear(1024, 2048).cuda()

    def forward(self, vision_feat, text_feat):
        # vision_feat = self.v_proj(vision_feat)  # [B, 512]
        ## 前向传播方法，vision_feat为视觉特征，text_feat为文本特征
        # 将文本特征投影到与视觉特征相同的维度
        text_feat = self.q_proj(text_feat)  # [B, 512]
        ## 文本特征维度转换，从1024→2048
        # 为视觉特征增加一个维度，以匹配多头注意力模块的输入要求，形状变为[1, B, 2048]
        vision_feat = vision_feat.unsqueeze(0)  # [1, B, 512]
        # # 为文本特征增加一个维度，以匹配多头注意力模块的输入要求，形状变为[1, B, 2048]
        text_feat = text_feat.unsqueeze(0)  # [1, B, 512]
        # # 计算交叉注意力，文本特征作为查询，视觉特征作为键和值，输出形状为[1, B, 2048]
        attn_output, _ = self.multihead_attn(
            text_feat, vision_feat, vision_feat
        )  # [1, B, 512]
        # # 移除多余的维度，返回融合后的文本特征，形状变为[B, 2048]
        return attn_output.squeeze(0)  # [B, 512]

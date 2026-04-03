# Project:
#   VQA
# Description:
#   Image feature extraction related functions and classes
# Author:
#   Sergio Tascon-Morales
'''
这段代码是用于视觉问答（VQA）任务的图像特征提取模块，提供了从图像中提取特征的相关函数和类。主要功能包括根据配置选择不同的特征提取模型（如 ResNet 和 DINO），并返回相应的特征提取器实例。以下是对代码的详细文字介绍：
整体功能
这段代码定义了一个图像特征提取模块，包含以下核心内容：
获取特征提取器的函数：get_visual_feature_extractor 根据配置参数选择并返回相应的图像特征提取模型实例。
特征提取类：
DINOExtractor：使用 DINO 模型进行特征提取，加载预训练模型并冻结参数。
ResNetExtractor 和 ResNetExtractor_：使用 ResNet 模型进行特征提取，加载预训练的 ResNet-152 模型，移除最后几层并冻结参数。
'''

from torch import nn
from torchvision import models
from transformers import AutoModel

'''
获取特征提取器的函数
函数 get_visual_feature_extractor 根据配置参数选择并返回相应的图像特征提取模型实例。它首先判断配置中指定的特征提取器类型，然后创建对应的模型实例并返回。
如果配置中指定的特征提取器包含 "resnet"，则创建 ResNetExtractor 实例。
如果配置中指定的特征提取器包含 "dino"，则创建 DINOExtractor 实例。
如果不支持所给定的特征提取器类型，则抛出 ValueError 异常。
'''
def get_visual_feature_extractor(config):
    if "resnet" in config["visual_extractor"]:
        model = ResNetExtractor(config["imagenet_weights"])

    # if "resnet" in config["visual_extractor"]:
    #     model = ResNetExtractor_(config["imagenet_weights"])

    elif "dino" in config["visual_extractor"]:
        model = DINOExtractor(config["dino_model_path"])

    else:
        raise ValueError("Unknown model for visual feature extraction")
    return model
'''
#DINO 提取器类
DINOExtractor 类使用 DINO 模型进行图像特征提取：
在初始化时，加载预训练的 DINO 模型，并冻结所有参数以防止在训练过程中更新。
前向传播方法提取图像的 CLS 特征，返回形状为 [B, 768] 的张量，其中 B 是批量大小。
'''
class DINOExtractor(nn.Module):
    def __init__(self, model_path):
        super().__init__()
        self.Spatial_Backbone = AutoModel.from_pretrained(model_path)
        for param in self.Spatial_Backbone.parameters():
            param.requires_grad = False

        # self.dim_proj = nn.Linear(self.Spatial_Backbone.config.hidden_size, 2048)

    def forward(self, x):
        dino_outputs = self.Spatial_Backbone(x)
        images_cls_feature = dino_outputs.pooler_output  # [B, 768]
        # images_cls_feature = self.dim_proj(images_cls_feature)  # [8, 50, 512]
        return images_cls_feature

'''
ResNet 提取器类（ResNetExtractor）
ResNetExtractor 类使用 ResNet-152 模型进行图像特征提取：
在初始化时，加载预训练的 ResNet-152 模型，移除最后两层（全局平均池化层和分类层），并冻结所有参数。
前向传播方法提取特征图，返回形状为 [B, 2048, 14, 14] 的张量，其中 B 是批量大小。
'''
class ResNetExtractor_(nn.Module):
    def __init__(self, imagenet):
        super().__init__()
        self.pre_trained = imagenet
        self.net_base = models.resnet152(pretrained=self.pre_trained)
        # modules = list(self.net_base.children())[:-2]  # ignore avgpool layer and classifier
        modules = list(self.net_base.children())[:-1]  # ignore avgpool layer and classifier
        self.extractor = nn.Sequential(*modules)
        # freeze weights
        for p in self.extractor.parameters():
            p.requires_grad = False

    def forward(self, x):
        # x = self.extractor(x)  # [B, 2048, 14, 14] if input is [B, 3, 448, 448]
        x = self.extractor(x).squeeze()  # [B, 2048, 14, 14] if input is [B, 3, 448, 448]
        return x

'''
ResNet 提取器类（ResNetExtractor_）
ResNetExtractor_ 类是 ResNetExtractor 的变体：
在初始化时，加载预训练的 ResNet-152 模型，移除最后一层（全局平均池化层和分类层），并冻结所有参数。
前向传播方法提取特征图，并使用 squeeze 方法移除多余的维度，返回形状为 [B, 2048, 14, 14] 的张量。
'''
class ResNetExtractor(nn.Module):
    def __init__(self, imagenet):
        super().__init__()
        self.pre_trained = imagenet
        self.net_base = models.resnet152(pretrained=self.pre_trained)
        modules = list(self.net_base.children())[:-2]  # ignore avgpool layer and classifier
        self.extractor = nn.Sequential(*modules)
        # freeze weights
        for p in self.extractor.parameters():
            p.requires_grad = False

    def forward(self, x):
        x = self.extractor(x)  # [B, 2048, 14, 14] if input is [B, 3, 448, 448]
        # x = self.extractor(x).squeeze()  # [B, 2048, 14, 14] if input is [B, 3, 448, 448]
        return x
    
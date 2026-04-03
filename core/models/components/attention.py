# Project:
#   VQA
# Description:
#   Attention related functions and classes
# Author: 
#   Sergio Tascon-Morales

'''
这段代码是与视觉问答（VQA）相关的注意力机制函数和类的定义，包括获取注意力机制的函数、应用注意力的函数，以及基础的注意力机制类和三个特殊注意力机制变体类。以下是整体功能和逐行解释：
整体功能
这段代码主要实现了与视觉问答相关的注意力机制，提供了以下功能：
1\通过 get_attention_mechanism 函数获取指定配置的注意力机制实例。
2\通过 apply_attention 函数将注意力应用于视觉特征。
3\定义了基础的注意力机制类 AttentionMechanismBase。
4\定义了三个特殊注意力机制类 AttentionMechanism_1、AttentionMechanism_2、AttentionMechanism_3，
它们继承自基础类并在其基础上进行了扩展，以适应不同的模型需求。
'''

'''
导入 fusion 模块，用于特征融合。
导入 utils 模块，提供工具函数。
导入 torch 模块的 nn，用于神经网络构建。
导入 torch.nn.functional（别名为 F），用于神经网络函数。
导入 torch 模块，用于张量操作。
'''
from . import fusion
from . import utils
from torch import nn
import torch.nn.functional as F
import torch

'''
获取注意力机制的函数
#从配置 config 中获取注意力机制的参数。
根据 special 参数的值，决定使用哪种注意力机制：
None：使用基础的注意力机制 AttentionMechanismBase。
'Att1'：使用特殊注意力机制 AttentionMechanism_1。
'Att2'：使用特殊注意力机制 AttentionMechanism_2。
'Att3'：使用特殊注意力机制 AttentionMechanism_3。
返回创建的注意力机制实例。
'''
def get_attention_mechanism(config, special=None):
    # get attention parameters
    visual_features_size = config['visual_feature_size']
    question_feature_size = config['question_feature_size']
    attention_middle_size = config['attention_middle_size']
    number_of_glimpses = config['number_of_glimpses']
    attention_fusion = config['attention_fusion']
    dropout_attention = config['attention_dropout']
    if special is None: # Normal attention mechanism
        attention = AttentionMechanismBase(visual_features_size, question_feature_size, attention_middle_size, number_of_glimpses, attention_fusion, drop=dropout_attention)
    elif special == 'Att1': # special attention mechanism 1
        attention = AttentionMechanism_1(visual_features_size, question_feature_size, attention_middle_size, number_of_glimpses, attention_fusion, drop=dropout_attention)
    elif special == 'Att2':
        attention = AttentionMechanism_2(visual_features_size, question_feature_size, attention_middle_size, number_of_glimpses, attention_fusion, drop=dropout_attention)
    elif special == 'Att3':
        attention = AttentionMechanism_3(visual_features_size, question_feature_size, attention_middle_size, number_of_glimpses, attention_fusion, drop=dropout_attention)
    return attention

'''
应用注意力的函数
获取视觉特征和注意力的维度信息。
将视觉特征和注意力进行向量化处理。
对注意力进行 softmax 操作，并添加一个维度。
将注意力应用于视觉特征，通过广播机制进行加权。
在空间维度上对加权后的特征进行求和。
返回处理后的特征，形状为 [b, glimpses*m]
'''

def apply_attention(visual_features, attention):
    # visual features has size [b, m, k, k]
    # attention has size [b, glimpses, k, k]
    b, m = visual_features.size()[:2] # batch size, number of feature maps
    glimpses = attention.size(1)
    visual_features = visual_features.view(b, 1, m, -1) # vectorize feature maps [b, 1, m, k*k]
    attention = attention.view(b, glimpses, -1) # vectorize attention maps [b, glimpses, k*k]
    attention = F.softmax(attention, dim = -1).unsqueeze(2) # [b, glimpses, 1, k*k]
    attended = attention*visual_features # use broadcasting to weight the feature maps
    attended = attended.sum(dim=-1) # sum in the spatial dimension [b, glimpses, m]
    return attended.view(b, -1) # return vectorized version with size [b, glimpses*m] 

'''
基础注意力机制类
初始化基础注意力机制类，设置卷积层、线性层、融合方法、激活函数、Dropout 层和最终的卷积层。
在 forward 方法中：
对视觉特征和问题特征进行处理，计算注意力向量。
如果需要返回注意力图，则保存当前的注意力图。
将计算得到的注意力向量应用到输入的视觉特征上。
根据是否需要返回注意力图，返回相应的结果。
'''
class AttentionMechanismBase(nn.Module):
    """Normal attention mechanism"""
    def __init__(self, visual_features_size, question_feature_size, attention_middle_size, glimpses, fusion_method, drop=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(visual_features_size, attention_middle_size, 1, bias=False)
        self.lin1 = nn.Linear(question_feature_size, attention_middle_size)
        self.fuser, self.size_after_fusion = fusion.get_fuser(fusion_method, attention_middle_size, attention_middle_size)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(drop)
        self.conv2 = nn.Conv2d(self.size_after_fusion, glimpses, 1)

    def forward(self, visual_features, question_features, return_maps=False):
        # first, compute attention vectors
        v = self.conv1(self.drop(visual_features))      # [B, 2048, 14, 14] ————> [B, 512, 14, 14]
        q = self.lin1(self.drop(question_features))     # [B, 512]
        q = utils.expand_like_2D(q, v)  # [B, 512, 14, 14]
        x = self.relu(self.fuser(v, q))         # [B, 512, 14, 14]
        x = self.conv2(self.drop(x))            # [B, 2, 14, 14]

        if return_maps: # if maps have to be returned, save them in a variable
            maps = x.clone()

        # then, apply attention vectors to input visual features
        x = apply_attention(visual_features, x)     # [256, 4096]

        if return_maps:
            return x, maps
        else:
            return x


'''
特殊注意力机制类 1
继承自基础注意力机制类，用于模型 VQARS_4。
重写 apply_attention 方法，在 softmax 操作之前应用掩码，仅对掩码保留的部分进行 softmax 操作。
重写 forward 方法，添加掩码参数，并在应用注意力时使用自定义的 apply_attention 方法。

'''
class AttentionMechanism_1(AttentionMechanismBase):
    """Attention mechanism for model VQARS_4 to include mask before softmax and then softmax only part that mask keeps"""
    def __init__(self, visual_features_size, question_feature_size, attention_middle_size, glimpses, fusion_method, drop=0.0):
        super().__init__(visual_features_size, question_feature_size, attention_middle_size, glimpses, fusion_method, drop=drop)

    # same as general function above but receiving mask and applying it before the softmax
    def apply_attention(self, visual_features, attention, mask):
        # visual features has size [b, m, k, k]
        # attention has size [b, glimpses, k, k]
        # mask has size [b, 1, k*k]
        b, m = visual_features.size()[:2] # batch size, number of feature maps
        glimpses = attention.size(1)
        visual_features = visual_features.view(b, 1, m, -1) # vectorize feature maps [b, 1, m, k*k]
        attention = attention.view(b, glimpses, -1) # vectorize attention maps [b, glimpses, k*k]
        attention = attention*mask #! Apply mask
        for i in range(glimpses):
            attention[:,i,:][mask.squeeze().to(torch.bool)] = F.softmax(attention[:,i,:][mask.squeeze().to(torch.bool)], dim=-1)
        attention.unsqueeze_(2)
        attended = attention*visual_features # use broadcasting to weight the feature maps
        attended = attended.sum(dim=-1) # sum in the spatial dimension [b, glimpses, m]
        return attended.view(b, -1) # return vectorized version with size [b, glimpses*m] 

    # override forward method
    def forward(self, visual_features, mask, question_features):
        # first, compute attention vectors
        v = self.conv1(self.drop(visual_features))
        q = self.lin1(self.drop(question_features))
        q = utils.expand_like_2D(q, v)
        x = self.relu(self.fuser(v, q))
        x = self.conv2(self.drop(x))

        # then, apply attention vectors to input visual features
        x = self.apply_attention(visual_features, x, mask)
        return x

'''
特殊注意力机制类 2
继承自基础注意力机制类，用于模型 VQARS_6。
重写 apply_attention 方法，在 softmax 操作之前应用掩码，仅对第一个一瞥（glimpse）应用掩码并进行 softmax 操作。
重写 forward 方法，添加掩码参数，并在应用注意力时使用自定义的 apply_attention 方法。
'''
lass AttentionMechanism_2(AttentionMechanismBase):
    """Attention mechanism for model VQARS_6 = VQARS_4 to include mask before softmax and then softmax only part that mask keeps"""
    def __init__(self, visual_features_size, question_feature_size, attention_middle_size, glimpses, fusion_method, drop=0.0):
        super().__init__(visual_features_size, question_feature_size, attention_middle_size, glimpses, fusion_method, drop=drop)

    # same as general function above but receiving mask and applying it before the softmax
    def apply_attention(self, visual_features, attention, mask):
        # visual features has size [b, m, k, k]
        # attention has size [b, glimpses, k, k]
        # mask has size [b, 1, k*k]
        b, m = visual_features.size()[:2] # batch size, number of feature maps
        glimpses = attention.size(1)
        visual_features = visual_features.view(b, 1, m, -1) # vectorize feature maps [b, 1, m, k*k]
        attention = attention.view(b, glimpses, -1) # vectorize attention maps [b, glimpses, k*k]
        attention[:,0,:] = attention[:,0,:]*mask.squeeze() # apply to first glimpse only
        attention[:,0,:][mask.squeeze().to(torch.bool)] = F.softmax(attention[:,0,:][mask.squeeze().to(torch.bool)], dim=-1) # again, only first glimpse
        attention.unsqueeze_(2)
        attended = attention*visual_features # use broadcasting to weight the feature maps
        attended = attended.sum(dim=-1) # sum in the spatial dimension [b, glimpses, m]
        return attended.view(b, -1) # return vectorized version with size [b, glimpses*m] 

    # override forward method
    def forward(self, visual_features, mask, question_features):
        # first, compute attention vectors
        v = self.conv1(self.drop(visual_features))
        q = self.lin1(self.drop(question_features))
        q = utils.expand_like_2D(q, v)
        x = self.relu(self.fuser(v, q))
        x = self.conv2(self.drop(x))

        # then, apply attention vectors to input visual features
        x = self.apply_attention(visual_features, x, mask)
        return x


'''
特殊注意力机制类 3
继承自基础注意力机制类，用于模型 VQARS_7。
重写 apply_attention 方法，在 softmax 操作之后应用掩码。
重写 forward 方法，添加掩码参数和 return_maps 参数，用于选择是否返回注意力图，并在应用注意力时使用自定义的 apply_attention 方法。
'''
class AttentionMechanism_3(AttentionMechanismBase):
    """Attention mechanism for model VQARS_7 to include mask after softmax and then softmax only part that mask keeps"""
    def __init__(self, visual_features_size, question_feature_size, attention_middle_size, glimpses, fusion_method, drop=0.0):
        super().__init__(visual_features_size, question_feature_size, attention_middle_size, glimpses, fusion_method, drop=drop)

    # same as general function above but receiving mask and applying it before the softmax
    def apply_attention(self, visual_features, attention, mask):
        # visual features has size [b, m, k, k]
        # attention has size [b, glimpses, k, k]
        # mask has size [b, 1, k*k]
        b, m = visual_features.size()[:2] # batch size, number of feature maps
        glimpses = attention.size(1)
        visual_features = visual_features.view(b, 1, m, -1) # vectorize feature maps [b, 1, m, k*k]
        attention = attention.view(b, glimpses, -1) # vectorize attention maps [b, glimpses, k*k]
        attention = F.softmax(attention, dim = -1) # [b, glimpses, k*k]
        attention = attention*mask #! Apply mask
        attention.unsqueeze_(2)
        attended = attention*visual_features # use broadcasting to weight the feature maps
        attended = attended.sum(dim=-1) # sum in the spatial dimension [b, glimpses, m]
        return attended.view(b, -1) # return vectorized version with size [b, glimpses*m] 

    # override forward method
    def forward(self, visual_features, mask, question_features, return_maps=False):
        # first, compute attention vectors
        v = self.conv1(self.drop(visual_features))
        q = self.lin1(self.drop(question_features))
        q = utils.expand_like_2D(q, v)
        x = self.relu(self.fuser(v, q))
        x = self.conv2(self.drop(x))

        if return_maps: # if maps have to be returned, save them in a variable
            maps = x.clone()

        # then, apply attention vectors to input visual features
        x = self.apply_attention(visual_features, x, mask)

        if return_maps:
            return x, maps
        else:
            return x
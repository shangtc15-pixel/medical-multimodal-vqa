# Project:
#   VQA
# Description:
#   Declaration of classifiers for final step of VQA
# Author: 
#   Sergio Tascon-Morales
'''
这段代码是视觉问答（VQA）项目中的分类器模块，负责实现最终的分类任务。它提供了以下功能：
获取分类器的函数：get_classifier 根据输入的特征维度和配置参数，创建并返回一个分类器实例。
分类器类：Classifier 是一个多层感知机（MLP），包含两层全连接层、激活函数、Dropout 层，用于将输入特征映射到输出类别。

'''

#导入 PyTorch 的神经网络模块 nn，用于构建神经网络模型。
from torch import nn

#定义一个函数 get_classifier，接收输入特征的维度 input_size 和配置字典 config，用于创建分类器。
def get_classfier(input_size, config):
    #从配置字典中获取分类器的隐藏层大小 classifier_hidden_size，并赋值给变量 hidden_size。
    hidden_size = config['classifier_hidden_size']
    #根据配置中的答案数量 num_answers，确定输出层的大小：如果是二分类任务（num_answers 为 2），输出大小为 1，这样可以使用 BCEWithLogitsLoss 损失函数。否则，输出大小为答案的数量。
    if config['num_answers'] == 2:
        output_size = 1 # if binary classification, output has one neuron and BCEWithLogitsLoss can be used
    else:
        output_size = config['num_answers']
    #从配置中获取分类器的 Dropout 比例 classifier_dropout，用于防止过拟合。
    dropout_percentage = config['classifier_dropout']

    # 创建一个 Classifier 实例，传入输入大小、隐藏层大小、输出大小和 Dropout 比例。
    classifier = Classifier(input_size, hidden_size, output_size, drop=dropout_percentage)
    #返回创建的分类器实例。
    return classifier
#定义一个继承自 nn.Module 的分类器类 Classifier
class Classifier(nn.Module):
    #定义类的初始化方法，接收输入大小 input_size、隐藏层大小 hidden_size、输出类别数 output_classes 和 Dropout 比例 drop。
    def __init__(self, input_size, hidden_size, output_classes, drop=0.0):
        #调用父类 nn.Module 的初始化方法。
        super().__init__()
        #初始化实例变量，存储输入大小、隐藏层大小和输出类别数。
        self.input_size = input_size
        self.hidden_size = hidden_size
        # self.input_size = self.hidden_size = 2048
        self.num_classes = output_classes
        #创建第一个 Dropout 层，用于在输入特征后进行 Dropout 操作。
        self.drop1 = nn.Dropout(drop)
        #创建第一层全连接层，将输入特征映射到隐藏层大小。
        self.fc1 = nn.Linear(self.input_size, self.hidden_size)
        #定义 ReLU 激活函数，用于引入非线性
        self.relu = nn.ReLU()
        #创建第二个 Dropout 层，用于在隐藏层输出后进行 Dropout 操作。
        self.drop2 = nn.Dropout(drop)
        #创建第二层全连接层，将隐藏层的输出映射到输出类别数。
        self.fc2 = nn.Linear(self.hidden_size, self.num_classes)

        # apply softmax here?

    #定义前向传播方法，接收输入张量 x。
    def forward(self, x):
        #对输入 x 应用第一个 Dropout 层，然后通过第一层全连接层。
        x = self.fc1(self.drop1(x))
        #对第一层的输出应用 ReLU 激活函数。
        x = self.relu(x)
        #对激活后的输出应用第二个 Dropout 层，然后通过第二层全连接层。
        x = self.fc2(self.drop2(x))
        #返回最终的输出张量，表示每个类别的预测分数。
        return x

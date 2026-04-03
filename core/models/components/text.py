# Project:
#   VQA
# Description:
#   Text feature extraction related functions and classes
# Author: 
#   Sergio Tascon-Morales
'''
这段代码是用于视觉问答（VQA）任务的文本特征提取模块，包含一个获取文本特征提取器的函数和一个基于LSTM的文本编码器类。以下是具体介绍：
整体功能
代码定义了一个文本特征提取模块，主要包含以下内容：
获取文本特征提取器的函数：get_text_feature_extractor 根据配置参数和词汇表创建并返回一个文本特征提取器实例。
LSTM编码器类：LSTMEncoder 使用LSTM网络对文本序列进行编码，将文本特征提取为固定大小的向量表示，适用于后续的特征融合和答案预测任务。
'''
from torch import nn

'''
获取文本特征提取器的函数
函数 get_text_feature_extractor 根据提供的配置参数和词汇表，实例化并返回一个 LSTMEncoder 对象，用于提取文本特征。
参数：
config：配置字典，包含模型的超参数。
vocab_words：词汇表，包含所有可能的单词。
返回值：
embedder：文本特征提取器实例。
函数逻辑：
从配置中获取词嵌入大小 word_embedding_size、LSTM 的层数 num_layers_LSTM 和问题特征大小 question_feature_size。
创建 LSTMEncoder 实例，传入上述参数和词汇表。
返回创建的 LSTMEncoder 实例。
'''
def get_text_feature_extractor(config, vocab_words):
    word_embedding_size = config['word_embedding_size']
    num_layers_LSTM = config['num_layers_LSTM']
    question_feature_size = config['question_feature_size']

    # instanciate the text encoder
    embedder = LSTMEncoder(word_embedding_size, num_layers_LSTM, question_feature_size, vocab_words)

    return embedder

'''
LSTM编码器类
LSTMEncoder 类是一个基于LSTM的文本特征提取器，用于将文本序列编码为固定大小的特征向量。
初始化方法：
接收词嵌入大小、LSTM 层数、LSTM 特征大小和词汇表作为参数。
创建词嵌入层 embedding，将词汇表中的词映射到词嵌入空间。
创建LSTM层 rnn，用于处理文本序列并提取特征。
前向传播方法：
接收输入的文本向量 question_vector，形状为 [B, max_question_length]，其中 B 是批量大小。
使用词嵌入层将文本向量转换为词嵌入表示，形状变为 [B, max_question_length, word_embedding_size]。
调整维度顺序，将序列维度放在前面，批量维度放在后面，形状变为 [max_question_length, B, word_embedding_size]。
调用 rnn.flatten_parameters() 方法，尝试消除关于权重不连续的警告。
将调整维度后的输入传递给LSTM层，获取最终的隐藏状态 cn。
返回压缩后的隐藏状态 cn.squeeze(0)，形状为 [B, lstm_features]，作为文本特征表示。
'''
class LSTMEncoder(nn.Module):

    def __init__(self, word_embedding_size, num_layers_LSTM, lstm_features, vocab_words):
        super().__init__()
        self.vocab_words = vocab_words
        self.word_embedding_size = word_embedding_size
        self.num_layers_LSTM = num_layers_LSTM
        self.lstm_features = lstm_features

        # create word embedding
        self.embedding = nn.Embedding(num_embeddings=len(self.vocab_words)+1, embedding_dim=self.word_embedding_size, padding_idx=0)

        # create sequence encoder
        self.rnn = nn.LSTM(input_size=self.word_embedding_size, hidden_size=self.lstm_features, num_layers=self.num_layers_LSTM)

    def forward(self, question_vector):
        # question vector should be [B, max_question_length]
        x = self.embedding(question_vector) # [B, max_question_length, word_embedding_size]
        x = x.transpose(0,1) # put sequence dimension first, batch dim second [max_question_length, B, word_embedding_size]
        self.rnn.flatten_parameters() # * attempt to remove warning about non contiguous weights.
        output, (hn, cn) = self.rnn(x) # output is [max_question_length, B, lstm_features], hn and cn are [1, B, lstm_features]
        return cn.squeeze(0)
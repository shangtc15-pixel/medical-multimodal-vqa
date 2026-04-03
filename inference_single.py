# Project:
#   VQA
# Description:
#   Inference for single image
# Author: 
#   Sergio Tascon-Morales
#inference-single.py 是一个用于对单张图像进行视觉问答（VQA）推理的脚本

import os
import yaml
from os.path import join as jp
import comet_ml
import numpy as np
import random
import torch 
import pickle
import torch.nn as nn 
import misc.io as io
from PIL import Image
from misc import printer
from core.datasets import loaders_factory, visual, nlp
from core.models import model_factory
from core.train_vault import criterions, optimizers, train_utils, looper, comet

# read config name from CLI argument --path_config
args = io.get_config_file_name(single=True)

def main():
    # read config file
    config = io.read_config(args.path_config)
    config['train_from'] = 'best' # set this parameter to best so that best model is loaded for validation part
    config['comet_ml'] = False
    #根据配置文件和设备可用性，设置设备为 GPU（如果有且配置允许）或 CPU。
    device = torch.device('cuda' if torch.cuda.is_available() and config['cuda'] else 'cpu')

    if device.type == 'cpu':
        config['num_workers'] = 1
        config['pin_memory'] = False
        config['data_parallel'] = False 
        config['cuda'] = False

    # now I have to generate dataloader with single sample
    #train_loader, vocab_words, vocab_answers, index_unk_answer = loaders_factory.get_vqa_loader('train', config)

    # read vocabs
    #构建词汇表文件的路径，并加载词汇表数据。词汇表将单词或答案映射到索引，用于问题和答案的编码和解码。
    path_processed = jp(config['path_qa'], 'processed')
    path_map_index_word = jp(path_processed, 'map_index_word.pickle')
    path_map_index_answer = jp(path_processed, 'map_index_answer.pickle')

    with open(path_map_index_word, 'rb') as f:
                vocab_words = pickle.load(f)
    with open(path_map_index_answer, 'rb') as f:
                vocab_answers = pickle.load(f)

    # Read and preprocess image
    #获取输入图像的路径，打开图像并转换为 RGB 格式。应用默认的图像变换（如调整大小、归一化等），
    # 并将图像数据添加一个新的维度以模拟批量数据。
    path_image = args.path_image
    img = Image.open(path_image).convert('RGB')
    tr = visual.default_transform(config['size'])
    img = tr(img).unsqueeze_(0)

    # Create binary image the size of the image (as mask for questions about whole image)
    #加载掩码图像，将其转换为 PyTorch 张量，并进行归一化处理，确保掩码值在 [0, 1] 范围内。
    mask = torch.from_numpy(np.array(Image.open(args.path_mask).convert('L'))).to(torch.float32).unsqueeze_(0).unsqueeze_(0)
    if torch.max(mask) >1: # normalize if necessary
        mask = mask/torch.max(mask)
    #mask = torch.ones(1,1, config['size'], config['size'], dtype=torch.float32)

    # Process question: tokenize, generate vector
    #获取输入问题，对其进行分词处理，添加未知词（UNK）标记，并将问题编码为索引序列。
    # 最后，将编码后的问题转换为 PyTorch 长整型张量，并添加批量维度。
    question = args.question
    tokens = nlp.tokenize_single_question(config['tokenizer'], question)
    tokens_UNK = nlp.add_UNK_token_single(tokens, list(vocab_words.values()))
    encoded_question = nlp.encode_single_question(tokens_UNK, {w:i for i,w in vocab_words.items()}, config['max_question_length'])
    question_sample = torch.LongTensor(encoded_question).unsqueeze_(0)

    # create model
    #根据配置文件和词汇表，创建 VQA 模型实例。
    model = model_factory.get_vqa_model(config, vocab_words, vocab_answers)

    # create optimizer
    #创建优化器实例
    optimizer = optimizers.get_optimizer(config, model)


    # load weights from best epoch
    #初始化实验，加载最佳模型权重，并获取最佳 epoch 等信息。
    best_epoch, _, _, _, path_logs = train_utils.initialize_experiment(config, model, optimizer, args.path_config, lower_is_better=True)

    # 将模型设置为评估模式，确保模型在推理时不进行 dropout 等训练时特有的操作。
    model.eval()

    #创建 Softmax 层实例，用于将模型输出转换为概率分布。在无梯度计算模式下，将图像、问题和掩码输入模型，获取输出。
    # 如果使用了 Squint 模型，则从输出中提取第一个元素（答案概率）。应用 Softmax 得到概率分布，并获取最大概率对应的索引作为预测结果。
    sm = nn.Softmax(dim=1)

    with torch.no_grad():
        output = model(img, question_sample, mask)
        if 'squint' in config: # squint returns output and att maps
            if config['squint']:
                output = output[0]
        probs = sm(output)
        _, pred = probs.max(dim=1)

    #根据预测结果的索引，从词汇表中获取对应的答案文本。
    answer_text = vocab_answers[pred]

    # print answer
    #打印推理结果摘要，包括图像路径、掩码路径、问题和预测答案。
    print('Summary')
    print('Image path:', path_image)
    print('Mask path:', args.path_mask)
    print('Question:', question)
    print('Answer:', answer_text)

if __name__ == '__main__':
    main()
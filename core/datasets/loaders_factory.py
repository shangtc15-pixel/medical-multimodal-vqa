# Project:
#   VQA
# Description:
#   Loaders creation
# Author:
#   Sergio Tascon-Morales

import numpy as np
from torch.utils.data import DataLoader
import collections
import torch
import random
from . import visual
from . import vqa, classif, nlp


def collater(batch):
    # f处理不同数据类型的批处理逻辑
    if torch.is_tensor(batch[0]):
        return torch.stack(batch, 0) # 张量直接堆叠
    elif (
        type(batch[0]).__module__ == np.__name__
        and type(batch[0]).__name__ == "ndarray"
    ):
        return torch.stack([torch.from_numpy(sample) for sample in batch], 0)# numpy数组转张量后堆叠
    elif isinstance(batch[0], int):
        return torch.LongTensor(batch)# 整数列表转LongTensor
    elif isinstance(batch[0], float):
        return torch.tensor(batch)  # # 浮点数列表转默认Tensor
    elif isinstance(batch[0], dict):
        res = dict.fromkeys(batch[0].keys())
        for k in res.keys():
            res[k] = [s[k] for s in batch]# 字典按key递归处理
        return {k: collater(v) for k, v in res.items()}
    elif isinstance(batch[0], collections.Iterable):
        return torch.tensor(
            batch, dtype=torch.int# 可迭代对象转整型张量
        )  # ! integers because only for all answers it gets here and the indices are integers
    else:
        raise ValueError(
            "Unknown type of samples in the batch. Add condition to collater function"
        )# 未知类型报错

#主/子问题批处理器 collater_mainsub()
#功能：处理包含主问题（main）和子问题（sub）的嵌套批次
def collater_mainsub(batch):
    # function to collate several samples of a batch
    new_batch = (
        []
    )  # I will put all samples in this new list (flatten everything) and then call the original collater function
    # TODO replace loops by new_batch = [e for tup in batch for e in tup] TEST FIRST
    if isinstance(
        batch[0], tuple  # 检查是否为元组结构
    ):  # each element of the batch should be a tuple with a main and a sub-question or two independent questions
        for elem in batch:
            for sample in elem:   # 解包嵌套结构
                new_batch.append(sample)   # 平铺到新列表
    return collater(new_batch)   ## 调用通用处理器

#分类数据加载器工厂 get_classif_loader()
#流程：
#加载视觉特征数据集（图片或预提取特征）
#加载区域掩膜数据集（如注意力掩膜）;组合成分类数据集;配置DataLoader参数
def get_classif_loader(subset, config, shuffle=False):

    # create visual dataset for images# 创建视觉数据集
    dataset_visual = visual.get_visual_dataset(subset, config)
    # 创建掩膜数据集（maskA类型）
    dataset_mask = visual.get_mask_dataset(subset, config, "maskA")
    # 实例化分类数据集
    dataset_classif = classif.ClassificationDataset(
        subset, config, dataset_visual, dataset_mask
    )
    # 构建DataLoader
    dataloader = DataLoader(
        dataset_classif,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"],
        collate_fn=collater,
    )
    return dataloader

#VQA数据加载器工厂 get_vqa_loader()

def get_vqa_loader(subset, config, shuffle=False):
    """Function to get a VQA loader. Creates a visual dataset, then the VQA dataset and then the dataloader"""

    # create visual dataset for images# 加载视觉数据
    dataset_visual = visual.get_visual_dataset(subset, config)

    # create vqa dataset depending on dataset name
    # 根据数据集类型选择处理逻辑
    #标准VQA2数据集
    if config["dataset"] == "vqa2":
        dataset_vqa = vqa.VQA2(subset, config, dataset_visual)

    elif config["dataset"] == "vqa2introspect":
        dataset_vqa = vqa.VQA2MainSub(subset, config, dataset_visual)
    elif config["dataset"] == "gqa":
        dataset_vqa = vqa.GQAMainSub(subset, config, dataset_visual)
    # 加载单区域掩膜
    elif (
        "idrid_regions_single" in config["dataset"]
        or "vqa2_regions_single" in config["dataset"]
    ):
        dataset_mask = visual.get_mask_dataset(subset, config, "maskA")
        # 主/子问题模式
        if (
            config["mainsub"] and subset != "test"
        ):  # if main and sub-questions, use corresponding dataset class
            dataset_vqa = vqa.VQARegionsSingleMainSub(
                subset, config, dataset_visual, dataset_mask
            )
        elif config["dataset"] == "vqa2_regions_single":
            dataset_vqa = vqa.VQA2RegionsSingle(
                subset, config, dataset_visual, dataset_mask
            )
        else:
            dataset_vqa = vqa.VQARegionsSingle(
                subset, config, dataset_visual, dataset_mask
            )
    elif "idrid_regions_complementary" in config["dataset"]:
       # # 加载两种掩膜
        dataset_maskA = visual.get_mask_dataset(subset, config, "maskA")
        dataset_maskB = visual.get_mask_dataset(subset, config, "maskB")
       # 互补区域处理
        dataset_vqa = vqa.VQARegionsComplementary(
            subset, config, dataset_visual, dataset_maskA, dataset_maskB
        )
    elif "idrid_regions_dual" in config["dataset"]:
        pass
    else:
        raise ValueError("Unknown dataset")# 无效配置报错

    # 选择批处理器类型
    if config["mainsub"] and subset != "test":
        collater_fn = collater_mainsub
    else:
        collater_fn = collater
    # 构建DataLoader
    dataloader = DataLoader(
        dataset_vqa,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"],
        collate_fn=collater_fn,
    )
    # 训练集返回额外信息
    if subset == "train":
        return (
            dataloader,
            dataset_vqa.map_index_word,
            dataset_vqa.map_index_answer,
            dataset_vqa.index_unknown_answer,
        )
    else:
        return dataloader

#纯视觉数据加载器 get_visual_loader()
#生成仅包含视觉特征的数据流
def get_visual_loader(subset, config, shuffle=False):

    # create visual dataset for images
    dataset_visual = visual.get_visual_dataset(subset, config)

    dataloader = DataLoader(
        dataset_visual,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"],
    )
    return dataloader

# Project:
#   VQA
# Description:
#   Script to plot things
# Author: 
#   Sergio Tascon-Morales
#是一个用于绘图的脚本，主要涉及从日志文件中读取训练和验证指标，绘制学习曲线，
# 以及在二分类模型的情况下，绘制 ROC 和 PRC 曲线。
#ROC曲线：绘制在不同阈值下真正类率（TPR）和假正类率（FPR）的关系，广泛用于评估分类模型的性能。
#PRC曲线：显示精确度（Precision）和召回率（Recall）之间的关系，特别适用于处理不平衡数据集。

from os.path import join as jp
import misc.io as io
import torch
import json
import pickle
import os
from plot import plot_factory as pf
from metrics import metrics 
from misc import general 
import matplotlib.pyplot as plt

torch.manual_seed(1234) # 设置 PyTorch 的随机种子为 1234，确保脚本运行结果具有可重复性

# 从命令行参数中获取配置文件的名称，通过调用 io.get_config_file_name() 函数实现，为后续读取配置文件做准备。
args = io.get_config_file_name()


def main():
    # read config file
    config = io.read_config(args.path_config)

    config_file_name = args.path_config.split("/")[-1].split(".")[0]

    path_logs = jp(config['logs_dir'], config['dataset'], config_file_name)

    # 打开日志目录下的 logbook.json 文件并加载其内容，logbook.json 文件通常记录了训练和验证过程中的各种指标数据，是绘制学习曲线的数据来源。
    with open(jp(path_logs, 'logbook.json'), 'r') as f:
        logbook = json.load(f)
    #从日志数据中提取通用信息、训练指标和验证指标，分别存储在对应的变量中，方便后续绘图时使用
    general_info = logbook['general']
    train_metrics = logbook['train']
    val_metrics = logbook['val']

    #* assumption: all reported train metrics were also reported for validation
    #基于一个假设（所有报告的训练指标在验证阶段也有对应指标），通过循环遍历训练和验证指标的键值对，对每个指标调用 plot_learning_curve 函数绘制学习曲线。
    # 曲线会以模型名称和配置文件名为标题，并保存到日志路径下。
    for (k_train, v_train), (k_val, v_val) in zip(train_metrics.items(), val_metrics.items()):
        assert k_train.split('_')[0] == k_val.split('_')[0] # check that metrics correspond
        metric_name = k_train.split('_')[0]

        pf.plot_learning_curve(v_train, v_val, metric_name, title=general_info['config']['model'] + ' ' + config_file_name, save=True, path=path_logs)


    #判断模型是否为二分类模型（通过检查配置文件中的 num_answers 参数是否为 2），如果是，则进一步处理绘制 ROC 和 PRC 曲线。
    # 首先加载最佳验证 epoch 的相关信息（从 best_checkpoint_info.pt 文件中读取）。
    # if model is binary, plot ROC and PRC curves along with AUC and AP
    if config['num_answers'] == 2:
        # first, generate plots for best validation epoch
        best_epoch_info_path = jp(path_logs, 'best_checkpoint_info.pt')
        best_epoch_info = torch.load(best_epoch_info_path, map_location=torch.device('cpu'))
    #获取最佳验证 epoch 的索引，然后根据该索引构建验证答案文件路径并加载验证答案数据，这些数据包含模型在最佳验证 epoch 对验证集的预测结果和真实标签等信息，用于后续计算 ROC 和 PRC 相关指标。
        best_epoch_index = best_epoch_info['epoch']
        # now go to answers folder and read info from there
        path_val_answers_file = jp(path_logs, 'answers', 'answers_epoch_' + str(best_epoch_index) + '.pt')
        answers_best_val_epoch = torch.load(path_val_answers_file, map_location=torch.device('cpu')) # dictionary with keys: results, answers. results contains tensor with (question_index, model's answer), answers is  (target, prob)

        #调用 metrics.compute_roc_prc 函数计算验证集上的 AUC、AP、ROC 和 PRC 数据，然后利用 plot_roc_prc 函数绘制 ROC 和 PRC 曲线，并保存到日志路径下
        auc_val, ap_val, roc_val, prc_val = metrics.compute_roc_prc(answers_best_val_epoch['answers'])
        pf.plot_roc_prc(roc_val, auc_val, prc_val, ap_val, title='Validation best epoch ('+ str(best_epoch_index) + ')', save=True, path=path_logs, suffix='val')

        # for generation of biomarker-wise metrics, read data
        #为按生物标志物生成指标，加载验证集的问答数据（从 valset.pickle 文件中读取），这些数据包含了验证集问题和答案的相关信息，包括生物标志物等。
        path_qa_val = jp(config['path_qa'], 'processed', 'valset.pickle')
        with open(path_qa_val, 'rb') as f:
            data_val = pickle.load(f)

        # separate answers into groups according to the biomarker they correspond to (valid only when there is one type of question)
        #调用 general.group_answers_by_biomarker 函数，根据生物标志物对验证集答案进行分组，方便后续分别针对每个生物标志物绘制曲线。同时，将整个答案集合作为一个组添加到字典中，以便也绘制整体的曲线。
        dict_val_groups = general.group_answers_by_biomarker(answers_best_val_epoch, data_val)
        dict_val_groups['all'] = answers_best_val_epoch['answers'] # add whole answers set to see total plot too

        #创建一个包含两个子图的画布，分别用于绘制 PRC 和 ROC 曲线。循环遍历每个生物标志物组的答案数据，
        # 计算相应的 AUC、AP、ROC 和 PRC 数据，并在对应的子图上绘制曲线，曲线标签包含生物标志物名称和对应的指标值。
        f, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=(20,10))
        f.suptitle("Val Plots")
        for k, v in dict_val_groups.items():
            # compute metrics
            auc_temp, ap_temp, roc_temp, prc_temp = metrics.compute_roc_prc(v)

            # plot PRC
            ax1.plot(prc_temp[1], prc_temp[0], label = "PRC " + k + ", AP: " + "{:.3f}".format(ap_temp), linewidth=2)

            # plot ROC
            ax2.plot(roc_temp[0], roc_temp[1],label = "ROC " + k + ", AUC: " + "{:.3f}".format(auc_temp), linewidth=2)

        #为两个子图设置坐标轴标签（PRC 子图的 x 轴为 recall，y 轴为 precision；ROC 子图的 x 轴为 fpr，y 轴为 tpr），
        # 添加网格线和图例，以增强图表的可读性。最后将绘制好的图表保存为 ROC_PRC_val_each.png 文件。
        ax1.set_xlabel("recall")
        ax1.set_ylabel("precision")
        ax2.set_xlabel("fpr")
        ax2.set_ylabel("tpr")

        ax1.grid() 
        ax2.grid()   
        ax1.legend()
        ax2.legend()

        plt.savefig(jp(path_logs, 'ROC_PRC_val_each.png'), dpi=300)

        #尝试处理测试集数据，首先构建测试答案文件路径，检查该文件是否存在，
        # 不存在则抛出异常提示需先用 inference.py 生成测试集答案。存在则加载测试答案数据
        # plot curves for test set, if it has been processed with inference.py
        path_test_answers_file = jp(path_logs, 'answers', 'answers_epoch_0.pt')
        if not os.path.exists(path_test_answers_file):
            raise Exception("Test set answers haven't been generated with inference.py")
        answers_test = torch.load(path_test_answers_file, map_location=torch.device('cpu'))
        #计算测试集上的 AUC、AP、ROC 和 PRC 数据，并绘制相应的 ROC 和 PRC 曲线，保存到日志路径下
        auc_test, ap_test, roc_test, prc_test = metrics.compute_roc_prc(answers_test['answers'])
        pf.plot_roc_prc(roc_test, auc_test, prc_test, ap_test, title='Test plots', save=True, path=path_logs, suffix='test')

        #加载测试集的问答数据（从 testset.pickle 文件中读取），用于按生物标志物对测试集答案进行分组。
        # for generation of biomarker-wise metrics, read data
        path_qa_test = jp(config['path_qa'], 'processed', 'testset.pickle')
        with open(path_qa_test, 'rb') as f:
            data_test = pickle.load(f)

        #根据生物标志物对测试集答案进行分组，并将整体答案集合作为一个组添加到字典中。
        # separate answers into groups according to the biomarker they correspond to (valid only when there is one type of question)
        dict_test_groups = general.group_answers_by_biomarker(answers_test, data_test)
        dict_test_groups['all'] = answers_test['answers'] # add whole answers set to see total plot too
        #创建画布和子图，循环遍历每个生物标志物组的答案数据，计算指标并绘制 PRC 和 ROC 曲线，设置曲线标签包含生物标志物名称和指标值。
        f, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=(20,10))
        f.suptitle("Test Plots")
        for k, v in dict_test_groups.items():
            # compute metrics
            auc_temp, ap_temp, roc_temp, prc_temp = metrics.compute_roc_prc(v)

            # plot PRC
            ax1.plot(prc_temp[1], prc_temp[0], label = "PRC " + k + ", AP: " + "{:.3f}".format(ap_temp), linewidth=2)
            #ax1.plot([0, 1], [no_skill, no_skill], linestyle='--', color = colors[k], label='No Skill')

            # plot ROC
            ax2.plot(roc_temp[0], roc_temp[1],label = "ROC " + k + ", AUC: " + "{:.3f}".format(auc_temp), linewidth=2)
            #ax2.plot(fpr_dumb, tpr_dumb, linestyle="--", color = "gray", label="No Skill")

        ax1.set_xlabel("recall")
        ax1.set_ylabel("precision")
        ax2.set_xlabel("fpr")
        ax2.set_ylabel("tpr")

        ax1.grid() 
        ax2.grid()   
        #ax1.legend() # exclude legend because too many
        #ax2.legend()

        plt.savefig(jp(path_logs, 'ROC_PRC_test_each.png'), dpi=300)

if __name__ == '__main__':
    main()
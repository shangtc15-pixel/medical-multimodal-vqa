# Project:
#   VQA
# Description:
#   Script to compute metrics for a set of experiments. 
# Author: 
#   Sergio Tascon-Morales
'''
compute-acc-and-consistency.py 是一个用于计算多个 VQA（视觉问答）实验指标的脚本，主要功能包括：
批量处理实验配置 ：对指定范围内的多个实验配置文件进行处理。
指标计算 ：对每个实验配置，计算其在测试集上的准确率和一致性指标。
结果汇总与保存 ：将所有实验的指标结果汇总到一个数据框中，并计算平均值和标准差，最后保存为 CSV 文件。
'''
import pandas as pd
import misc.io as io
from os.path import join as jp
from compute_consistency import compute_consistency
from analyze_val_answers import compute_accuracies

#导入所需的库和模块，包括 Pandas 用于数据处理和分析，misc.io 用于文件读取，
# compute_consistency 和 compute_accuracies 用于计算一致性和准确率指标。
# 定义配置文件路径、处理范围、输出路径和是否计算 Q3 类型的一致性。
path_configs = 'config/idrid_regions/single/'
# now give range for files to be processed
r_init = 977
r_end = 986
path_output = 'logs/stats'
q3_too = True

#定义主函数 main()，根据是否计算 Q3 类型的一致性，创建一个空的 Pandas 数据框，用于存储实验结果，并初始化行索引。
def main():

    # create dataframe
    if q3_too:
        df = pd.DataFrame(columns = ['config', 'overall', 'grade', 'whole', 'fovea', 'inside', 'q2', 'q3_1', 'q3_2'])
    else:
        df = pd.DataFrame(columns = ['config', 'overall', 'grade', 'whole', 'fovea', 'inside', 'consistency'])
    i_row = 0
    #iterate
    #遍历指定范围内的实验配置文件，读取每个配置文件的内容，并获取配置文件名。
    for i_config in range(r_init, r_end+1):
        # read config file
        config = io.read_config(jp(path_configs, 'config_' + str(i_config) + '.yaml'))
        config_file_name = 'config_' + str(i_config)

        # first, get consistency
        #调用 compute_consistency 函数计算当前实验配置的一致性指标。
        c = compute_consistency(config, config_file_name, q3_too = q3_too)

        # now, get accuracies
        #调用 compute_accuracies 函数计算当前实验配置的准确率指标。
        accs = compute_accuracies(config, config_file_name, 'test') # by default for test set
        #根据是否计算 Q3 类型的一致性，将当前实验配置的指标结果添加到数据框中，并递增行索引。
        if q3_too:
            df.at[i_row] = [str(i_config), accs['overall'], accs['grade'], accs['whole'], accs['fovea'], accs['inside'], c[0], c[1], c[2]] 
        else:
            df.at[i_row] = [str(i_config), accs['overall'], accs['grade'], accs['whole'], accs['fovea'], accs['inside'], c] 
        i_row += 1

    # add means and stds
    #计算所有实验配置的指标平均值和标准差，并将结果添加到数据框中。
    if q3_too:
        mean = ['AVG', df['overall'].mean(), df['grade'].mean(), df['whole'].mean(), df['fovea'].mean(), df['inside'].mean(), df['q2'].mean(), df['q3_1'].mean(), df['q3_2'].mean()]
        std = ['STD', df['overall'].std(), df['grade'].std(), df['whole'].std(), df['fovea'].std(), df['inside'].std(), df['q2'].std(), df['q3_1'].std(), df['q3_2'].std()]
    else:
        mean = ['AVG', df['overall'].mean(), df['grade'].mean(), df['whole'].mean(), df['fovea'].mean(), df['inside'].mean(), df['consistency'].mean()]
        std = ['STD', df['overall'].std(), df['grade'].std(), df['whole'].std(), df['fovea'].std(), df['inside'].std(), df['consistency'].std()]
    df.at[i_row] = mean
    i_row += 1
    df.at[i_row] = std

    # save
    #根据是否计算 Q3 类型的一致性，将数据框保存为 CSV 文件，文件名包含处理范围和是否包含 Q3 指标的信息。
    if q3_too:
        df.to_csv(jp(path_output, 'configs_' + str(r_init) + 'to' + str(r_end) + '_q3.csv'), index=False)
    else:
        df.to_csv(jp(path_output, 'configs_' + str(r_init) + 'to' + str(r_end) + '.csv'), index=False)

#判断脚本是否作为主程序运行，如果是，则调用 main() 函数启动指标计算流程。
if __name__ == '__main__':
    main()
#%%
import numpy as np
import os
os.chdir('/ndata3/home3/magl/downscaling/figure/fig6.distribution')
from tqdm import tqdm
import numpy as np
import os
import argparse
from base_code.MyDataset import MyDataset
from base_code.SRResNet import SRResNet
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
import pandas as pd
import pickle

def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--var', type=str, default='msl', help='variables')
    parser.add_argument('--weight_path', type=str, default='../../weights/', help='path to weights')
    parser.add_argument('--location', type=str, default='Central_North_America', help='location')
    parser.add_argument('--device', type=str, default='cuda:0', help='device')
    args = parser.parse_args()
    return args

    
def score(args):
    var = args.var
    
    if var == 't2m':
        mean = 278.785
        std = 21.3201
    elif var == 'u10':
        mean = -0.141862
        std = 5.61045
    elif var == 'v10':
        mean = 0.225758
        std = 4.79822
    elif var == 'msl':
        mean = 100981
        std = 1336.21

    data = MyDataset(set='test',var=args.var,location=args.location)
    test_data_loader = DataLoader(data, batch_size=1, shuffle=False)

    #自监督模型
    self_supervised_model = SRResNet().to(args.device)
    self_supervised_model_checkpoint = torch.load(args.weight_path+rf'finetuning_{args.location}_{args.var}.pth',map_location=args.device)
    self_supervised_model.load_state_dict(self_supervised_model_checkpoint['net'])
    self_supervised_model.eval()


    SR_data = []
    HR_data = []
    interpolate_data = []

    for i, label in enumerate(tqdm(test_data_loader)):
        label = label.to(args.device)
        image = label[:,:,::2,::2]
        _, _, h, w = label.shape
        # 插值
        interpolate = F.interpolate(image, size=(h, w), mode='bicubic')
        with torch.no_grad():
            # 自监督模型
            self_supervised = self_supervised_model(image)+interpolate


        self_supervised = self_supervised.cpu().numpy()
        self_supervised = np.array(self_supervised)*std+mean
        label = label.cpu().numpy()*std+mean
        image = image.cpu().numpy()*std+mean
        image = np.repeat(np.repeat(image, 2, axis=-1), 2, axis=-2)
        interpolate = interpolate.cpu().numpy()*std+mean


        SR_data.append(self_supervised)
        HR_data.append(label)
        interpolate_data.append(interpolate)
        
    SR_data = np.array(SR_data)
    HR_data = np.array(HR_data)
    interpolate_data = np.array(interpolate_data)

    SR_data_flat = SR_data.flatten()
    HR_data_flat = HR_data.flatten()
    interpolate_data_flat = interpolate_data.flatten()

    return SR_data_flat, HR_data_flat, interpolate_data_flat


if __name__ == '__main__':
    args = parser()
    # 传入参数
    var_table = ['t2m','msl','u10','v10']

    # args.location = 'Central_North_America'
    # data_dict_US = {}
    # for var in var_table:
    #     args.var = var
    #     data_dict_US[f'SR_{var}'], data_dict_US[f'HR_{var}'], data_dict_US[f'interpolate_{var}'] = score(args)
    
    # args.location = 'East_Asian_Continent'
    # data_dict_CH = {}
    # for var in var_table:
    #     args.var = var
    #     data_dict_CH[f'SR_{var}'], data_dict_CH[f'HR_{var}'], data_dict_CH[f'interpolate_{var}'] = score(args)
    
    # data_dict = {}
    # for var in var_table:
    #     data_dict[f'SR_{var}'] = np.concatenate([data_dict_US[f'SR_{var}'],data_dict_CH[f'SR_{var}']])
    #     data_dict[f'HR_{var}'] = np.concatenate([data_dict_US[f'HR_{var}'],data_dict_CH[f'HR_{var}']])
    #     data_dict[f'interpolate_{var}'] = np.concatenate([data_dict_US[f'interpolate_{var}'],data_dict_CH[f'interpolate_{var}']])

    # # 保存字典到文件
    # with open(f'distribution.pkl', 'wb') as f:
    #     pickle.dump(data_dict, f)
    with open(f'distribution_all.pkl', 'rb') as f:
        data_dict = pickle.load(f)


#%% 画图：2行2列 KDE 分布图
fig, ax = plt.subplots(2, 2, figsize=(12, 6), dpi=300)
for i, var in enumerate(var_table):
    if var == 't2m':
        max_var = 1.5
        min_var = -1.5
        unit = 'K'
    elif var == 'msl':
        max_var = 45
        min_var = -45
        unit = 'Pa'
    elif var in ['u10', 'v10']:
        max_var = 0.5
        min_var = -0.5
        unit = 'm/s'

    # 计算误差
    SR_error = data_dict[f'SR_{var}'] - data_dict[f'HR_{var}']
    Bicubic_error = data_dict[f'interpolate_{var}'] - data_dict[f'HR_{var}']
    # 随机选取100000个点
    if len(SR_error) > 10000000:
        indices = np.random.choice(len(SR_error), 10000000, replace=False)
        SR_error = SR_error[indices]
        Bicubic_error = Bicubic_error[indices]

    # KDE 估计
    kde_sr = gaussian_kde(SR_error)
    kde_bi = gaussian_kde(Bicubic_error)

    x = np.linspace(min_var, max_var, 500)
    sr_density = kde_sr(x)
    bi_density = kde_bi(x)

    # 获取子图位置
    row, col = divmod(i, 2)
    ax_curr = ax[row, col]

    # 绘图
    ax_curr.plot(x, sr_density, label='SR')
    ax_curr.fill_between(x, sr_density, alpha=0.3)
    ax_curr.plot(x, bi_density, label='Bicubic')
    ax_curr.fill_between(x, bi_density, alpha=0.3)
    ax_curr.axvline(0, linestyle='--', color='black', linewidth=0.8)
    ax_curr.set_xlim(min_var, max_var)
    ax_curr.set_title(var, fontsize=20, loc='left')
    ax_curr.tick_params(axis='x', labelsize=15)
    ax_curr.tick_params(axis='y', labelsize=15)
    ax_curr.set_xlabel(f"Error ({unit})", fontsize=16)
    ax_curr.set_ylabel("Density", fontsize=18)
    if i == 1:
        ax_curr.legend(fontsize=16, loc='upper right')

plt.tight_layout()
plt.savefig('distribution_kde_2x2.png')
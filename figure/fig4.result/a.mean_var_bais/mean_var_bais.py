#%%
import numpy as np
import os
os.chdir('/ndata3/home3/magl/downscaling/figure/fig7.mean_var_bais')
from tqdm import tqdm
import numpy as np
import os
from base_code.utils import Mean_Accumulator
import argparse
from base_code.MyDataset import MyDataset
from base_code.SRResNet import SRResNet
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import pickle
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--var', type=str, default='msl', help='variables')
    parser.add_argument('--weight_path', type=str, default='../../weights/', help='path to weights')
    parser.add_argument('--location', type=str, default='East_Asian_Continent', help='location')
    parser.add_argument('--device', type=str, default='cuda:7', help='device')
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
    test_data_loader = DataLoader(data, batch_size=1, shuffle=False, num_workers=8)

    #自监督模型
    self_supervised_model = SRResNet().to(args.device)
    self_supervised_model_checkpoint = torch.load(args.weight_path+rf'finetuning_{args.location}_{args.var}.pth',map_location=args.device)
    self_supervised_model.load_state_dict(self_supervised_model_checkpoint['net'])
    self_supervised_model.eval()


    self_supervised_mean_accumulator = Mean_Accumulator()
    label_mean_accumulator = Mean_Accumulator()
    for i, label in enumerate(tqdm(test_data_loader)):
        label = label.to(args.device)
        # 取出标签的前两个通道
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
        self_supervised_mean_accumulator.update(self_supervised)
        label_mean_accumulator.update(label)

        
    return self_supervised_mean_accumulator.avg(), label_mean_accumulator.avg()


if __name__ == '__main__':
    args = parser()
    # 传入参数
    var_table = ['t2m','msl','u10','v10']
    unit = ['t2m(K)','msl(Pa)','u10(m/s)','v10(m/s)']
    # data_dict = dict()

    # for var in var_table:
    #     args.var = var
    #     data_dict[f'self_supervised_{var}_mean'], data_dict[f'label_{var}_mean'] = score(args)
    # # 保存字典到文件
    # with open(f'{args.location}.pkl', 'wb') as f:
    #     pickle.dump(data_dict, f)
    with open(f'{args.location}.pkl', 'rb') as f:
        data_dict = pickle.load(f)

    #%%s画图
    #地球投影 
    fig, ax = plt.subplots(4, 3, figsize=(14, 16), dpi = 400, subplot_kw={'projection': ccrs.PlateCarree()})

    for i,var in enumerate(var_table):
        self_supervised = data_dict[f'self_supervised_{var}_mean']
        label = data_dict[f'label_{var}_mean']
        if var == 't2m':
            max_var = 310
            min_var = 250
            max_var_diff = 5
            min_var_diff = -5
            color = 'coolwarm'
        elif var == 'u10':
            max_var = 6
            min_var = -6
            max_var_diff = 1.5
            min_var_diff = -1.5
            color = 'coolwarm'
        elif var == 'v10':
            max_var = 6
            min_var = -6
            max_var_diff = 1.5
            min_var_diff = -1.5
            color = 'coolwarm'
        elif var == 'msl':
            max_var = 103000
            min_var = 100000
            color = 'coolwarm'
            max_var_diff = 200
            min_var_diff = -200
        
        if args.location == 'East_Asian_Continent':
            extent = [70, 140, 4, 54]
        elif args.location == 'Central_North_America':
            extent = [-130, -60, 20, 56]

        
        im0 = ax[i, 0].imshow(self_supervised[0, 0, ::-1, :], cmap=color, vmin=min_var, vmax=max_var, origin='lower', extent=extent, transform=ccrs.PlateCarree())
        ax[i, 0].coastlines(resolution='110m')  # 添加海岸线
        ax[i, 0].set_extent(extent, crs=ccrs.PlateCarree())
        ax[i, 0].tick_params(axis='both', labelsize=15) 


        # ax[i,0].set_title(f'Self_Supervised {var}')
        
        im1 = ax[i,1].imshow(label[0,0,::-1,:],cmap=color,vmin=min_var,vmax=max_var, origin='lower', extent=extent, transform=ccrs.PlateCarree())
        ax[i, 1].coastlines(resolution='110m')  # 添加海岸线
        ax[i, 1].set_extent(extent, crs=ccrs.PlateCarree())
        ax[i, 1].tick_params(axis='both', labelsize=15) 
        # ax[i,1].set_title(f'Label {var}')

        bar = fig.colorbar(im1, ax=(ax[i, 0],ax[i, 1]),fraction=0.08, pad=0.15, orientation='horizontal',shrink=0.6)
        bar.ax.tick_params(labelsize=12)  


        im2 = ax[i,2].imshow(label[0,0,::-1,:]-self_supervised[0,0,::-1,:],cmap='bwr',vmin=min_var_diff,vmax=max_var_diff, origin='lower', extent=extent, transform=ccrs.PlateCarree())
        ax[i, 2].coastlines(resolution='110m')  # 添加海岸线
        ax[i, 2].set_extent(extent, crs=ccrs.PlateCarree())
        ax[i, 2].tick_params(axis='both', labelsize=15) 
        # ax[i,2].set_title(f'Diff {var}')
        bar = fig.colorbar(im2, ax=ax[i, 2],fraction=0.08, pad=0.15, orientation='horizontal',shrink=1)
        bar.ax.tick_params(labelsize=12)  


        #设置纵坐标刻度,经纬度
        for i in range(4):
            for j in range(3):
                if j == 0:
                    ax[i, j].set_yticks(np.arange(extent[-2]+1, extent[-1]+0.1, 20))
                    ax[i, j].yaxis.set_major_formatter(LatitudeFormatter())
  
                ax[i, j].set_xticks(np.arange(extent[0], extent[1]+0.1, 20))
                ax[i, j].xaxis.set_major_formatter(LongitudeFormatter())

    fig.savefig(f'Mean_Diff_{args.location}.png')
        
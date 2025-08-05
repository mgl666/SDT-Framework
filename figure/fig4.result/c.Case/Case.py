#%%
import numpy as np
import os
os.chdir('/ndata3/home3/magl/downscaling/figure/fig8_9.Case')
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
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from base_code.utils import rmse,mae,psnr
from base_code.utils import AverageMeter

def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--var', type=str, default='t2m', help='variables')
    parser.add_argument('--weight_path', type=str, default='../../weights/', help='path to weights')
    parser.add_argument('--location', type=str, default='East_Asian_Continent', help='location')
    parser.add_argument('--device', type=str, default='cpu', help='device')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    
    args = parser()
    #青藏高原
    args.var = 't2m'
    mean = 278.785
    std = 21.3201
    var_left = 248
    var_right = 304
    data = MyDataset(set='test',var=args.var,location=args.location)

    #监督学习
    supervised_model = SRResNet().to(args.device)
    supervised_checkpoint = torch.load(args.weight_path+rf'supervised_{args.location}_{args.var}.pth',map_location=args.device)
    supervised_model.load_state_dict(supervised_checkpoint['net'])
    supervised_model.eval()

    #自监督模型
    self_supervised_model = SRResNet().to(args.device)
    self_supervised_model_checkpoint = torch.load(args.weight_path+rf'finetuning_{args.location}_{args.var}.pth',map_location=args.device)
    self_supervised_model.load_state_dict(self_supervised_model_checkpoint['net'])
    self_supervised_model.eval()
    

    label = data[102].unsqueeze(0).to(args.device)
    image = label[:,:,::2,::2]
    _, _, h, w = label.shape
    # 插值
    interpolate = F.interpolate(image, size=(h, w), mode='bicubic').to(args.device)
    with torch.no_grad():
        # 自监督模型
        self_supervised = self_supervised_model(image)+interpolate

        # 监督学习
        supervised = supervised_model(image)


        supervised = supervised.cpu().numpy()
        supervised = np.array(supervised)*std+mean

        self_supervised = self_supervised.cpu().numpy()
        self_supervised = np.array(self_supervised)*std+mean   

        label = label.cpu().numpy()*std+mean

        image = image.cpu().numpy()*std+mean

        interpolate = interpolate.cpu().numpy()*std+mean
        

        extent = [70, 105, 25, 42]

        table = [image, label, interpolate, self_supervised]
        name = ['LR', 'HR', 'Bicubic', 'SDT-Framework']
        fig, ax = plt.subplots(2, 2, figsize=(10, 6), subplot_kw={'projection': ccrs.PlateCarree()})
        for n in range(4):
            if n == 0:
                pdata = image[0, 0, (54-extent[-1])*2:(54-extent[-2])*2, (extent[0]-70)*2:(extent[1]-70)*2]
                im0 = ax[0,0].contourf(pdata[::-1,:], cmap='coolwarm', vmin=var_left, vmax=var_right, levels=7, origin='lower', extent=extent, transform=ccrs.PlateCarree())
                ax[0,0].coastlines(resolution='110m')  # 添加海岸线
                ax[0,0].set_extent(extent, crs=ccrs.PlateCarree())
                ax[0,0].set_yticks(np.arange(extent[-2], extent[-1]+0.1, 5))
                ax[0,0].yaxis.set_major_formatter(LatitudeFormatter())
                ax[0,0].set_xticks(np.arange(extent[0], extent[1]+0.1, 5))
                ax[0,0].xaxis.set_major_formatter(LongitudeFormatter())
                ax[0,0].set_title(f'{name[n]}',loc='left')

            else:
                i = n//2
                j = n%2

                
                pdata = table[n][0, 0, (54-extent[-1])*4:(54-extent[-2])*4, (extent[0]-70)*4:(extent[1]-70)*4]
                im0 = ax[i,j].contourf(pdata[::-1,:], cmap='coolwarm', vmin=var_left, vmax=var_right,levels=7 ,origin='lower', extent=extent, transform=ccrs.PlateCarree())
                ax[i,j].coastlines(resolution='110m')  # 添加海岸线
                ax[i,j].set_extent(extent, crs=ccrs.PlateCarree())
                ax[i,j].set_yticks(np.arange(extent[-2], extent[-1]+0.1, 5))
                ax[i,j].yaxis.set_major_formatter(LatitudeFormatter())
                ax[i,j].set_xticks(np.arange(extent[0], extent[1]+0.1, 5))
                ax[i,j].xaxis.set_major_formatter(LongitudeFormatter())
                ax[i,j].set_title(f'{name[n]}',loc='left')
        fig.colorbar(im0, ax=ax,fraction=0.03, pad=0.07, orientation='horizontal',shrink=0.8)
    fig.text(0.665, 0.077, '(K)', fontsize=12)
    fig.savefig(f'Plateau_Case.png', dpi=200)



    #台风
    args.var = 'msl'
    mean = 100981
    std = 1336.21
    var_left = 98000/100
    var_right = 102000/100
    data = MyDataset(set='test',var=args.var,location=args.location)

    #监督学习
    supervised_model = SRResNet().to(args.device)
    supervised_checkpoint = torch.load(args.weight_path+rf'supervised_{args.location}_{args.var}.pth',map_location=args.device)
    supervised_model.load_state_dict(supervised_checkpoint['net'])
    supervised_model.eval()

    #自监督模型
    self_supervised_model = SRResNet().to(args.device)
    self_supervised_model_checkpoint = torch.load(args.weight_path+rf'finetuning_{args.location}_{args.var}.pth',map_location=args.device)
    self_supervised_model.load_state_dict(self_supervised_model_checkpoint['net'])
    self_supervised_model.eval()
    

    date = [13720,13726,13732,13738]
    name = ['LR', 'HR', 'Interpolate', 'Self_Supervised', 'Supervised']
    fig, ax = plt.subplots(5, 4, figsize=(15, 20), subplot_kw={'projection': ccrs.PlateCarree()},dpi=200)
    for d in range(4):
        label = data[date[d]].unsqueeze(0).to(args.device)
        image = label[:,:,::2,::2]
        _, _, h, w = label.shape
        
        # 插值
        interpolate = F.interpolate(image, size=(h, w), mode='bicubic').to(args.device)
        with torch.no_grad():
            # 自监督模型
            self_supervised = self_supervised_model(image)+interpolate

            # 监督学习
            supervised = supervised_model(image)

            supervised = supervised.cpu().numpy()
            supervised = np.array(supervised)*std+mean

            self_supervised = self_supervised.cpu().numpy()
            self_supervised = np.array(self_supervised)*std+mean   

            label = label.cpu().numpy()*std+mean

            image = image.cpu().numpy()*std+mean

            interpolate = interpolate.cpu().numpy()*std+mean
        if d == 0:
            extent = [116, 125, 16, 24]
        elif d == 1:
            extent = [115, 124, 16, 24]
        elif d == 2:
            extent = [115, 124, 17, 25]
        elif d == 3:
            extent = [115, 124, 18, 26]

        table = [image, label, interpolate, self_supervised, supervised]
        table = table = [x / 100 for x in table]
        
        for i in range(5):
            if i == 0:

                pdata = table[0][0, 0, (54-extent[-1])*2:(54-extent[-2])*2, (extent[0]-70)*2:(extent[1]-70)*2]
                im0 = ax[i,d].contour(pdata[::-1,:], cmap='coolwarm', vmin=var_left, vmax=var_right, levels=8, origin='lower', extent=extent, transform=ccrs.PlateCarree())
                # 添加等值线标值
                ax[i,d].clabel(im0, inline=True, fontsize=6)
                # 标记最小值
                min_value = np.min(pdata)  # 找到最小值
                min_pos = np.where(pdata == min_value)  # 找到最小值的位置

                # 计算经度
                min_lon = extent[0] + (min_pos[1][0] / pdata.shape[1]) * (extent[1] - extent[0])

                # 计算纬度（考虑原点在左上角）
                min_lat = extent[3] - (min_pos[0][0] / pdata.shape[0]) * (extent[3] - extent[2])  # 从顶部开始计算

                ax[i,d].scatter(min_lon, min_lat, color='red', s=20, label=f'({min_lon:.2f}E, {min_lat:.2f}N)',transform=ccrs.PlateCarree())  # 标记最小值
                
                # 添加 text 标注
                ax[i,d].legend(loc='upper left')
                ax[i,d].coastlines(resolution='110m')  # 添加海岸线
                ax[i,d].set_extent(extent, crs=ccrs.PlateCarree())
                ax[i,d].set_yticks(np.arange(extent[-2], extent[-1]+0.1, 4))
                ax[i,d].yaxis.set_major_formatter(LatitudeFormatter())
                ax[i,d].set_xticks(np.arange(extent[0], extent[1]+0.1, 4))
                ax[i,d].xaxis.set_major_formatter(LongitudeFormatter())
                # ax[i,d].set_title('LR',loc='left')
        
            else:
        
                pdata = table[i][0, 0, (54-extent[-1])*4:(54-extent[-2])*4, (extent[0]-70)*4:(extent[1]-70)*4]
                im0 = ax[i,d].contour(pdata[::-1,:], cmap='coolwarm', vmin=var_left, vmax=var_right, levels=8, origin='lower', extent=extent, transform=ccrs.PlateCarree())
                # 添加等值线标值
                ax[i,d].clabel(im0, inline=True, fontsize=6)
                # 标记最小值
                min_value = np.min(pdata)  # 找到最小值
                min_pos = np.where(pdata == min_value)  # 找到最小值的位置

                # 计算经度
                min_lon = extent[0] + (min_pos[1][0] / pdata.shape[1]) * (extent[1] - extent[0])

                # 计算纬度（考虑原点在左上角）
                min_lat = extent[3] - (min_pos[0][0] / pdata.shape[0]) * (extent[3] - extent[2])  # 从顶部开始计算

                ax[i,d].scatter(min_lon, min_lat, color='red', s=20, label=f'({min_lon:.2f}E, {min_lat:.2f}N)',transform=ccrs.PlateCarree())  # 标记最小值

                ax[i,d].legend(loc='upper left')
                
                ax[i,d].coastlines(resolution='110m')  # 添加海岸线
                ax[i,d].set_extent(extent, crs=ccrs.PlateCarree())
                ax[i,d].set_yticks(np.arange(extent[-2], extent[-1]+0.1, 4))
                ax[i,d].yaxis.set_major_formatter(LatitudeFormatter())
                ax[i,d].set_xticks(np.arange(extent[0], extent[1]+0.1, 4))
                ax[i,d].xaxis.set_major_formatter(LongitudeFormatter())
                # ax[i,d].set_title(f'{name[i]}',loc='left')
                ax[i,d].gridlines(linestyle='--', alpha=0.7)
    # fig.colorbar(im0, ax=ax,fraction=0.03, pad=0.04, orientation='horizontal',shrink=0.8)
    fig.savefig(r'Typhon_Case.png')

    
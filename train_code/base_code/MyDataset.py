import os
import torch
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import netCDF4 as nc
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
class MyDataset(Dataset):
    def __init__(self,set='train',var='t2m',location='East_Asian_Continent'):
        self.data_dir = r'/ndata3/ERA5_data/surface/'
        self.var = var
        if location == 'East_Asian_Continent':
            self.lat_min = self.cuculate_lat(54)
            self.lat_max = self.cuculate_lat(4)
            self.lon_min = 70*4
            self.lon_max = 140*4
        elif location == 'Central_North_America':
            self.lat_min = self.cuculate_lat(56)
            self.lat_max = self.cuculate_lat(20)
            self.lon_min = 230*4
            self.lon_max = 300*4



        #训练集2000-2019年
        if set == 'train':
            #开始2000_01_01
            self.start = pd.to_datetime('2000-01-01 00:00:00')
            self.end = pd.to_datetime('2019-12-31 23:00:00')
        #验证集2020-2021年
        elif set == 'val':
            self.start = pd.to_datetime('2020-01-01 00:00:00')
            self.end = pd.to_datetime('2021-12-31 23:00:00')
        #测试集2022-2023年
        elif set == 'test':
            self.start = pd.to_datetime('2022-01-01 00:00:00')
            self.end = pd.to_datetime('2023-12-31 23:00:00')
        elif set == 'train+val':
            self.start = pd.to_datetime('2000-01-01 00:00:00')
            self.end = pd.to_datetime('2021-12-31 23:00:00')

        if var == 't2m':
            self.mean = 278.785
            self.std = 21.3201
        elif var == 'u10':
            self.mean = -0.141862
            self.std = 5.61045
        elif var == 'v10':
            self.mean = 0.225758
            self.std = 4.79822
        elif var == 'msl':
            self.mean = 100981
            self.std = 1336.21

    def cuculate_lat(self,lat):
        return int((90-lat)*4)
        
    
    def __getitem__(self, index):
        # 根据时间检索文件名
        time = self.start + pd.Timedelta(hours=index)
        day_str = time.date().strftime('%Y%m%d')
        hour = time.hour
        file_name = f'era5.sl.{day_str}.nc'
        file_path = os.path.join(self.data_dir, file_name)
        # 读取文件
        with nc.Dataset(file_path) as nc_obj:
            var = nc_obj.variables[self.var][hour][self.lat_min:self.lat_max, self.lon_min:self.lon_max]

        # label
        label = np.expand_dims(var, axis=0)

        label = (torch.from_numpy(label).float()-self.mean)/self.std

        return label
       
        
    def __len__(self):
        total_seconds = (self.end - self.start).total_seconds()
        length = int(total_seconds // 3600) + 1  # Add 1 hour to the result
        return length
    
class Finetuning_Dataset(Dataset):
    def __init__(self):
        self.data_dir = r'datasset_temp'
        self.file_list = os.listdir(self.data_dir)
       
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, index):
        # 加载输入场
        image, label = torch.load(os.path.join(self.data_dir, self.file_list[index]))
        return image.squeeze(0), label.squeeze(0)
    

if __name__ == '__main__':    
    data = MyDataset(location='Central_North_America')
    print(data[0].shape)
    # 画两张子图
    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    ax.imshow(data[0][0,:,:])
    # 调整间距
    plt.tight_layout()
    plt.show()
    print(len(data))








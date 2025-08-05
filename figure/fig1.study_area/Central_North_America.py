#%%
import netCDF4 as nc
import matplotlib.pyplot as plt
import shapefile 
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.mpl.ticker as cticker
from pylab import *                                 #支持中文
from scipy.interpolate import griddata
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.stats import t, pearsonr
from sklearn.metrics import confusion_matrix
import os
import cmaps 
mpl.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False##负号显示问题
#%%
nc_obj = nc.Dataset(r'C:\Users\15294\Desktop\figure\fig1.study_area\Central_North_America.nc')
lat=np.array(nc_obj['latitude'][:].squeeze())
lon=np.array(nc_obj['longitude'][:].squeeze())
z=np.array(nc_obj['z'][:].squeeze())/9.80665



#%%画图地形
#建立画布
proj = ccrs.PlateCarree(central_longitude=0) # 设置投影
fig, ax = plt.subplots(figsize=(15,15), subplot_kw=dict(projection=ccrs.PlateCarree(central_longitude=0)))

#在画布的绝对坐标建立子图


#海岸线，50m精度
ax.add_feature(cfeature.COASTLINE.with_scale('50m'),linewidths=1.5)

#以下6条语句是定义地理坐标标签格式
ax.set_xticks(np.array([-130,-120,-105,-90,-75,-50,-60]), crs=ccrs.PlateCarree())
ax.set_yticks(np.array([20,30,40,50]), crs=ccrs.PlateCarree())
ax.tick_params(labelsize=25)
lon_formatter = cticker.LongitudeFormatter()
lat_formatter = cticker.LatitudeFormatter()
ax.xaxis.set_major_formatter(lon_formatter)
ax.yaxis.set_major_formatter(lat_formatter)
#绘制

# 使用 terrain colormap，并从中提取相应的颜色
colors = plt.get_cmap("terrain")(np.linspace(0.3, 1, 20))  # 你可以调整数量来获得不同的颜色数

# 自定义边界值和颜色对应关系
bounds = [0, 10, 50,100, 200, 250, 500, 1000,1500,2000,2500,3000,4000,5000,6000,]  # 自定义颜色边界值
cmap = ListedColormap(colors)  # 使用自定义的颜色列表生成颜色映射
norm = BoundaryNorm(bounds, cmap.N)  # 创建标准化对象，以确保颜色按照给定的边界进行映射

data=ax.contourf(lon,lat,z,cmap=cmap, levels=bounds, norm=norm, vmin=0,vmax=6000,
                    transform=ccrs.PlateCarree(central_longitude=0))
ax.add_feature(cfeature.OCEAN, facecolor='darkblue', zorder=2)
ax.add_feature(cfeature.LAKES, alpha=1, zorder=2)
ax.add_feature(cfeature.RIVERS, facecolor='darkblue',linewidth=1, zorder=2)
colorbar =plt.colorbar(data, shrink=0.6, pad=0.05,orientation='horizontal')
colorbar.ax.tick_params(labelsize=30)





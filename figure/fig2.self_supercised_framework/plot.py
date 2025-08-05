import matplotlib.pyplot as plt
import numpy as np
import netCDF4 as nc
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import matplotlib.path as mpath

# 读取数据
scale = [1,2,4,8,16]
for s in scale:
    data = nc.Dataset(r'C:\Users\15294\Desktop\era5.sl.20231231.nc')
    lat = data.variables['latitude'][::s]  # 每隔一个纬度取一个值
    lon = data.variables['longitude'][::s]  # 每隔一个经度取一个值
    msl = data.variables['t2m'][-1, ::s, ::s]  # 取最后一个时间点并下采样
    
    # 添加环绕经度的点
    msl, lon = add_cyclic_point(msl, coord=lon)
    
    # 创建一个投影（使用PlateCarree坐标系统）
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
    
    # 设置地图的特征
    ax.add_feature(cfeature.COASTLINE)  # 添加海岸线
    ax.set_extent([70, 140, 4, 54], crs=ccrs.PlateCarree())  # 设置显示的经纬度范围
    
    # 注意，pcolormesh需要经纬度数据的网格，所以使用meshgrid来生成经纬度网格。
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    
    # 绘制pcolormesh图
    mesh = ax.pcolormesh(lon_grid, lat_grid, msl, cmap='viridis', transform=ccrs.PlateCarree(),vmin=273-40,vmax=273+40)
    # 调整图像边距，减少留白
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

    
    
    plt.savefig(f'scale_{s}.png', transparent=True)
import os
import pandas as pd
import numpy as np
import shutil
import glob
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from netCDF4 import Dataset
from scipy.io import netcdf
import sys
import seaborn as sns
from mpl_toolkits.basemap import Basemap
import matplotlib
import matplotlib.colors as colors
import matplotlib.cbook as cbook
from matplotlib import cm
from omegaconf import OmegaConf
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable

# 지도에 그려보기
font_size=26
matplotlib.rcParams.update({'font.size': font_size})
# plt.rcParams["font.family"] = 'Times New Roman'
# plt.rcParams['font.family'] = 'NanumGothic'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams["figure.facecolor"]='white'

figure_save_path='../figure/study_area'
red_tide_path = '/home/heejun/share/data'

all_df = pd.read_excel(red_tide_path + '/red_tide_20120101_20230306.xls')
all_df = all_df.dropna(subset=['좌표']).reset_index(drop=True)

lat_min=33.0
lat_max=37.5
lon_min=124.5
lon_max=131

grid_lat = np.arange(lat_min, lat_max, 1/12)
grid_lon = np.arange(lon_min, lon_max, 1/12)

grid_lons, grid_lats = np.meshgrid(grid_lon, grid_lat)
rt_count = np.zeros(grid_lons.shape)
print(rt_count.shape)

def find_nearest_vector(lats,lons,cnt_lat,cnt_lon):
    cnt_point=[cnt_lon,cnt_lat]
    points=np.stack((lons.flatten(),lats.flatten())).T  # 수치모델의 위경도 좌표들.
    # idxs=np.where(np.all(points<=cnt_point,axis=1))
    p_idx=np.sqrt(np.sum((points-cnt_point)**2,axis=1)).argmin()        
    point_std=points[p_idx]
    s_idx=np.where(np.all(points==point_std,axis=1))[0][0]
    std_idx=[s_idx//lons.shape[1],s_idx%lons.shape[1]]
    return std_idx[0],std_idx[1]

for i in all_df.index:
    lonlat = all_df.loc[i,'좌표']
    lonlat = lonlat.replace('[', '').replace(']', '')
    lonlat = lonlat.split(',')
    #
    df=pd.DataFrame()
    df[['lon','lat']]=np.array(lonlat).reshape(-1,2)
    df=df.astype(float)
    
    cnt_rt_count = np.zeros(rt_count.shape)
    for i in range(len(df)):
        idx = find_nearest_vector(grid_lats,grid_lons,df.loc[i,'lat'],df.loc[i,'lon'])
        cnt_rt_count[idx[0],idx[1]]+=1

    cnt_rt_count = np.where(cnt_rt_count>1,1,cnt_rt_count)
    rt_count = rt_count + cnt_rt_count


# 
rt_count = np.where(rt_count == 0, np.nan, rt_count)

plt.figure(figsize = (20, 15))
m = Basemap(
    projection = 'merc',
    lat_0 = (lat_min+lat_max)/2,
    lon_0 = (lon_min+lon_max)/2,
    resolution = 'h',
    llcrnrlat = lat_min,
    llcrnrlon = lon_min,
    urcrnrlat = lat_max,
    urcrnrlon = lon_max,
    )
x, y = m(grid_lons, grid_lats)
pcm = m.pcolormesh(x, y, rt_count, cmap = 'Reds', 
    vmin = 0, vmax = 1000,
    # norm = colors.PowerNorm(gamma = 0.5, vmin = 0, vmax = 1000)
    )

parallels = np.arange(20.,50.,1.)
meridians = np.arange(110.,150.,1.)
m.drawparallels(parallels, labels = [True, False, False, False], linewidth=0.1)
m.drawmeridians(meridians, labels = [True, False, False, True], linewidth=0.1)

m.fillcontinents(color='lightgray')
m.drawmapboundary()
m.drawcoastlines()
m.drawcountries()

# colorbar
ax = plt.gca()
divider = make_axes_locatable(ax)
cax = divider.append_axes("bottom", size="5%", pad=0.7)
cb=plt.colorbar(pcm, cax=cax, orientation='horizontal', label='Frequency of red tide occurrence')

plt.tight_layout()
plt.savefig(f'{figure_save_path}/수과원_적조발생빈도',bbox_inches='tight')


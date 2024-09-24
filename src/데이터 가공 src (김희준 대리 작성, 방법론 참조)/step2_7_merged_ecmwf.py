
import h5py
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from netCDF4 import Dataset as NetCDFFile
from os import listdir

import matplotlib
from mpl_toolkits.basemap import Basemap
from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
from utils.visualization import basemap_namhae
from utils.data_loader import create_dt_range

font_size=24
plt.rcParams["font.family"] = 'Times New Roman'
# plt.rcParams['font.family'] = 'NanumGothic'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams.update({'font.size': font_size})
matplotlib.rcParams["figure.facecolor"]='white'

# 경로
data_dir='/home/heejun/share/data/ecmwf'
save_dir='../output/org_data/ecmwf'
figure_save_path=f'../figure/org_data/ecmwf'



# 1. 2012~2021년 데이터 확인
for year in np.arange(2012,2022):
    data_fn=f'ecmwf_ERA5_{year}.nc'
    print(data_fn)

    fn_path=f'{data_dir}/{data_fn}'
    enc=NetCDFFile(fn_path,encoding='CP949')

    # # 변수 목록 확인
    # for ei in enc.variables:
    #     print(enc.variables[ei])   
        
    # 변수 읽기
    wu=enc.variables['u10'][:]
    wv=enc.variables['v10'][:]
    rain=enc.variables['tp'][:]
    lon=enc.variables['longitude'][:].data
    lat=enc.variables['latitude'][:].data
    enc.close()


    # fillvalue 제거
    wu=np.where(wu==-32767,np.nan,wu)
    wv=np.where(wv==-32767,np.nan,wv)
    rain=np.where(rain==-32767,np.nan,rain)
    
    # 일자료로 변환
    wu=np.nanmean(wu.reshape(-1, 24, 104, 158),axis=1)
    wv=np.nanmean(wv.reshape(-1, 24, 104, 158),axis=1)
    rain=np.nanmean(rain.reshape(-1, 24, 104, 158),axis=1)

    # # target area에 해당하는 그리드 인덱스 찾기
    # def find_target_grid(lat,lon,var):
    #     tgt_lats = np.where((lat>=33.945034)&(lat<=35.10608))[0]
    #     tgt_lons = np.where((lon>=126.83982)&(lon<=128.82256))[0]
    #     lat = lat[tgt_lats[0]:tgt_lats[-1]]
    #     lon = lon[tgt_lons[0]:tgt_lons[-1]]
    #     var = var[:,tgt_lats[0]:tgt_lats[-1],tgt_lons[0]:tgt_lons[-1]]
    #     idxs = [tgt_lats[0],tgt_lats[-1],tgt_lons[0],tgt_lons[-1]]
    #     return idxs, lat,lon,var
    
    # _, _, _, wu = find_target_grid(lat,lon,wu)
    # _, _, _, wv = find_target_grid(lat,lon,wv)
    # _, _, _, rain = find_target_grid(lat,lon,rain)

    np.save(f'{save_dir}/wu_{year}.npy',np.squeeze(wu))
    np.save(f'{save_dir}/wv_{year}.npy',np.squeeze(wv))
    np.save(f'{save_dir}/rain_{year}.npy',np.squeeze(rain))


# 위경도 저장하기
np.save('../output/latlon/ecmwf_lon.npy',lon)
np.save('../output/latlon/ecmwf_lat.npy',lat)
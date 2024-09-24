
import h5py
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from netCDF4 import Dataset as NetCDFFile
from pyproj import Proj,crs,transform
from scipy.io import loadmat, savemat
from pyhdf import SD
from scipy.interpolate import griddata
from os import listdir
from multiprocessing import Pool

import os
import matplotlib
from mpl_toolkits.basemap import Basemap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from utils.visualization import basemap_namhae
from utils.data_loader import create_dt_range, read_viirs
from utils.data_preprocessing import speckle_removal,interpolate_2d,remove_outlier


font_size=24
plt.rcParams["font.family"] = 'Times New Roman'
# plt.rcParams['font.family'] = 'NanumGothic'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams.update({'font.size': font_size})
matplotlib.rcParams["figure.facecolor"]='white'

# target area에 해당하는 그리드 인덱스 찾기
def find_target_grid(lat,lon,var):
    tgt_lats = np.where((lat>=33.945034-0.5)&(lat<=35.10608+0.5))[0]
    tgt_lons = np.where((lon>=126.83982-0.5)&(lon<=128.82256+0.5))[0]
    lat = lat[tgt_lats[0]:tgt_lats[-1]]
    lon = lon[tgt_lons[0]:tgt_lons[-1]]
    var = var[tgt_lats[0]:tgt_lats[-1],tgt_lons[0]:tgt_lons[-1]]
    idxs = [tgt_lats[0],tgt_lats[-1],tgt_lons[0],tgt_lons[-1]]
    return idxs, lat,lon,var


# 경로
for variable in ['par','poc','Kd_490']:
    data_save_dir=f'../output/org_data/viirs/{variable}'
    # 저장 디렉토리 생성
    os.makedirs(data_save_dir, exist_ok=True)

    # 1) target 영역
    shape=(51,71)
    for year in np.arange(2012,2021):
        print(year)
        save_fn = f'{variable}_{year}.npy'
        dt_range=create_dt_range(year)   

        # 이미 있으면 패스
        if save_fn in listdir(data_save_dir):
            print(f'{save_fn} already exist')
            continue

        all_data=[]
        for cnt_dt in dt_range:
            try: 
                # nc파일 읽기
                lat, lon, data=read_viirs(cnt_dt,var=variable)

                # target area 자르기
                idxs, lat, lon, data = find_target_grid(lat,lon,data)

                #FIXME: 전처리1. 스펙클 제거 
                data=speckle_removal(data)
            except:
                data=np.zeros(shape) * np.nan
            assert data.shape == (51,71)

            all_data.append(data)
            del data
        #     
        all_data = np.array(all_data)
        #FIXME: 전처리2. IQR 이상치제거
        all_data = remove_outlier(all_data)

        #FIXME: 전처리3. 공간보간 3X3
        # 병렬 수행
        num_cores = 5
        pool = Pool(num_cores)
        all_data=pool.map(interpolate_2d,all_data)
        all_data=np.array(all_data)
        print(all_data.shape)

        # 저장
        np.save(f'{data_save_dir}/{save_fn}',all_data)
        del all_data

np.save('../output/org_data/viirs/viirs_lon.npy',lon)
np.save('../output/org_data/viirs/viirs_lat.npy',lat)
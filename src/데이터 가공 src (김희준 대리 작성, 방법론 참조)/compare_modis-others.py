import os
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
from sklearn.metrics import mean_squared_error,mean_absolute_error

from utils.data_loader import create_dt_range
from utils.data_preprocessing import remove_outlier

font_size=24
plt.rcParams["font.family"] = 'Times New Roman'
# plt.rcParams['font.family'] = 'NanumGothic'
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams.update({'font.size': font_size})
matplotlib.rcParams["figure.facecolor"]='white'

# 경로
variable='par'
modis_load_dir=f'../output/org_data/{variable}'
viirs_load_dir=f'../output/org_data/viirs/{variable}'
terra_load_dir=f'../output/org_data/terra/{variable}'

data_save_dir=f'../output/interpolate/{variable}'
figure_save_dir = f'../figure/interpolate/{variable}/step2'

os.makedirs(data_save_dir, exist_ok=True)
os.makedirs(figure_save_dir, exist_ok=True)

# 위경도 불러오기
lat = np.load(f'../output/org_data/modis_lat.npy')
lon = np.load(f'../output/org_data/modis_lon.npy')


def interpolate_timeseries(data):
    #FIXME: (전처리) 앞뒤 평균 시계열 보간
    data_avg=(data[2:]+data[:-2])/2
    data[1:-1]=np.where(np.isnan(data[1:-1]),data_avg,data[1:-1])
    return data

year = 2021

dt_range = create_dt_range(year)
all_modis = np.load(f'{modis_load_dir}/{variable}_{year}.npy')
all_viirs = np.load(f'{viirs_load_dir}/{variable}_{year}.npy')
all_terra = np.load(f'{terra_load_dir}/{variable}_{year}.npy')

#FIXME: 전처리2. IQR 이상치제거
all_modis = remove_outlier(all_modis)
all_viirs = remove_outlier(all_viirs)
all_terra = remove_outlier(all_terra)

# TODO: 상관관계
print(variable)
mask=~(np.isnan(all_modis) | np.isnan(all_viirs) | np.isnan(all_terra)).reshape(-1,51*71)
corr=np.corrcoef(all_modis.reshape(-1,51*71)[mask],all_viirs.reshape(-1,51*71)[mask])
rmse=mean_squared_error(all_modis.reshape(-1,51*71)[mask],all_viirs.reshape(-1,51*71)[mask], squared=False)
mae=mean_absolute_error(all_modis.reshape(-1,51*71)[mask],all_viirs.reshape(-1,51*71)[mask])
print('modis-viirs corr:',corr[0,1])
print('modis-viirs rmse:',rmse)
print('modis-viirs mae:',mae)
corr=np.corrcoef(all_modis.reshape(-1,51*71)[mask],all_terra.reshape(-1,51*71)[mask])
rmse=mean_squared_error(all_modis.reshape(-1,51*71)[mask],all_terra.reshape(-1,51*71)[mask], squared=False)
mae=mean_absolute_error(all_modis.reshape(-1,51*71)[mask],all_terra.reshape(-1,51*71)[mask])
print('modis-terra corr:',corr[0,1])
print('modis-terra rmse:',rmse)
print('modis-terra mae:',mae)

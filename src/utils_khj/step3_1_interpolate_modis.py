import os
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from os import listdir
import matplotlib
from multiprocessing import Pool

from utils.visualization import figure_kd, figure_poc, figure_par, figure_vars
from utils.data_loader import create_dt_range, read_modis, read_viirs
from utils.data_preprocessing import interpolate_2d, speckle_removal, remove_outlier

if __name__ == "__main__":
    font_size = 24
    plt.rcParams["font.family"] = "Times New Roman"
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams.update({"font.size": font_size})
    matplotlib.rcParams["figure.facecolor"] = "white"

    # 경로
    variable = "par"
    modis_load_dir = f"../output/org_data/{variable}"
    viirs_load_dir = f"../output/org_data/viirs/{variable}"
    terra_load_dir = f"../output/org_data/terra/{variable}"

    data_save_dir = f"../output/interpolate/{variable}"
    figure_save_dir = f"../figure/interpolate/{variable}/step2"
    figure_save_dir2 = f"../figure/avg_data/{variable}"

    os.makedirs(data_save_dir, exist_ok=True)
    os.makedirs(figure_save_dir, exist_ok=True)
    os.makedirs(figure_save_dir2, exist_ok=True)

    # 위경도 불러오기
    lat = np.load(f"../output/org_data/latlon/modis_lat.npy")
    lon = np.load(f"../output/org_data/latlon/modis_lon.npy")

    def interpolate_timeseries(data):
        # FIXME: (전처리) 앞뒤 평균 시계열 보간
        data_avg = (data[2:] + data[:-2]) / 2
        data[1:-1] = np.where(np.isnan(data[1:-1]), data_avg, data[1:-1])
        return data

    all_modis = []
    all_viirs = []
    for year in np.arange(2012, 2022):
        dt_range = create_dt_range(year)
        all_modis.append(np.load(f"{modis_load_dir}/{variable}_{year}.npy"))
        all_viirs.append(np.load(f"{viirs_load_dir}/{variable}_{year}.npy"))

    all_modis = np.concatenate(all_modis, axis=0)
    all_viirs = np.concatenate(all_viirs, axis=0)

    # 이상한 날짜 제거
    dt_range = pd.date_range(datetime(2012, 1, 1), datetime(2021, 12, 31), freq="D")
    assert len(dt_range) == len(all_modis)
    all_modis[dt_range == datetime(2021, 11, 26)] = np.nan

    # # TODO: 상관관계
    # mask=~(np.isnan(all_modis) | np.isnan(all_viirs)).reshape(-1,51*71)
    # corr=np.corrcoef(all_modis.reshape(-1,51*71)[mask],all_viirs.reshape(-1,51*71)[mask])
    # rmse=mean_squared_error(all_modis.reshape(-1,51*71)[mask],all_viirs.reshape(-1,51*71)[mask], squared=False)
    # mae=mean_absolute_error(all_modis.reshape(-1,51*71)[mask],all_viirs.reshape(-1,51*71)[mask])
    # print('modis-viirs corr:',corr[0,1])
    # print('modis-viirs rmse:',rmse)
    # print('modis-viirs mae:',mae)

    # FIXME: (전처리) 앞뒤 평균 시계열 보간
    all_modis = interpolate_timeseries(all_modis)
    all_viirs = interpolate_timeseries(all_viirs)

    # FIXME: modis 결측 viirs로 대체
    all_modis = np.where(np.isnan(all_modis), all_viirs, all_modis)

    # FIXME: 전처리2. IQR 이상치제거
    all_modis = remove_outlier(all_modis)

    for i in range(10):
        count = np.nansum(np.isnan(all_modis))
        # FIXME: 전처리1. 스펙클 제거
        num_cores = 5
        pool = Pool(num_cores)
        all_modis = pool.map(speckle_removal, all_modis)
        all_modis = np.array(all_modis)
        # FIXME: 전처리3. 공간보간 3X3
        num_cores = 5
        pool = Pool(num_cores)
        all_modis = pool.map(interpolate_2d, all_modis)
        all_modis = np.array(all_modis)
        # FIXME: 전처리4. 앞뒤 평균 시계열 보간
        all_modis = interpolate_timeseries(all_modis)
        interp_count = count - np.nansum(np.isnan(all_modis))
        print("보간된 데이터:", interp_count)
        if interp_count == 0:
            break

    # for year in np.arange(2012,2022):
    #     for month in np.arange(1,13):
    #         print(year,month)
    #         cnt_modis=all_modis[(dt_range.year==year)&(dt_range.month==month)]
    #         figure_fn=f'{variable}_{year}{str(month).zfill(2)}.png'
    #         figure_vars(lat,lon,cnt_modis[0],variable=variable)
    #         plt.savefig(f'{figure_save_dir2}/{figure_fn}',bbox_inches='tight')

    # for month in np.arange(1,13):
    #     print('AllYear',month)
    #     cnt_modis=all_modis[(dt_range.month==month)]
    #     figure_fn=f'{variable}_allYear_{str(month).zfill(2)}.png'
    #     figure_vars(lat,lon,cnt_modis[0],variable=variable)
    #     plt.savefig(f'{figure_save_dir2}/{figure_fn}',bbox_inches='tight')

    # 저장
    dt_range = pd.date_range(datetime(2012, 1, 1), datetime(2021, 12, 31), freq="D")

    for year in range(2012, 2022):
        print(year)
        data_save_fn = f"{variable}_{year}.npy"
        if data_save_fn in listdir(data_save_dir):
            continue

        # 해당연도만 뽑기
        data = all_modis[dt_range.year == year]

        # 데이터저장
        np.save(f"{data_save_dir}/{data_save_fn}", data)
        del data

    all_data = np.load(f"{data_save_dir}/{variable}_{year}.npy")
    dt_range = create_dt_range(2021)
    for i, cnt_dt in enumerate(dt_range):
        print(cnt_dt)
        data = all_data[i]
        # TODO: 그림그리기
        figure_fn = f'{variable}_{cnt_dt.strftime("%Y%m%d")}.png'
        title = f'MODIS {variable} ({cnt_dt.strftime("%Y%m%d")})'
        figure_vars(lat, lon, data, variable=variable, title=title)
        plt.savefig(f"{figure_save_dir}/{figure_fn}", bbox_inches="tight")
        plt.close("all")

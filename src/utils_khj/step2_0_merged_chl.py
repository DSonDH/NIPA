import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from omegaconf import OmegaConf
import matplotlib.pyplot as plt
from multiprocessing import Pool

from utils.visualization import figure_basemap
from utils.data_loader import read_chl, isin_data, create_dt_range
from utils.data_preprocessing import speckle_removal, interpolate_2d


if __name__ == "__main__":

    cfg = OmegaConf.load("/home/heejun/project/2023/RND_chlorophyll/conf/config.yaml")

    years = np.arange(2012, 2022)
    for year in years:
        print(year)
        all_chl = []
        for month in range(1, 13):
            start_dt = datetime(year, month, 1, 0, 0)
            end_dt = start_dt + relativedelta(months=1)
            dt_range = pd.date_range(start_dt, end_dt, freq="D")[:-1]

            chl_a = []
            times = []
            for cnt_dt in dt_range:
                if not isin_data(cnt_dt):
                    cnt_chl_a = np.ones((380, 700)) * np.nan
                else:
                    _, _, cnt_chl_a = read_chl(cnt_dt)
                    # FIXME: 전처리1. 이상치 제거
                    cnt_chl_a = np.where(cnt_chl_a > 20, np.nan, cnt_chl_a)

                    # FIXME: 전처리2. 스펙클 제거
                    count1 = (~np.isnan(cnt_chl_a)).sum()
                    cnt_chl_a = speckle_removal(cnt_chl_a)
                    count2 = (~np.isnan(cnt_chl_a)).sum()
                    print("- speckle:", count1 - count2)

                    # FIXME: 전처리3. 공간보간
                    cnt_chl_a = interpolate_2d(cnt_chl_a)
                    count3 = (~np.isnan(cnt_chl_a)).sum()
                    print("- 공간보간:", count3 - count2)
                chl_a.append(cnt_chl_a)
                del cnt_chl_a

            chl_a = np.array(chl_a)
            all_chl.append(chl_a)

            # 월별 평균 저장
            chl_avg = np.nanmean(chl_a, axis=0)
            np.save(
                f"{cfg.work_space}/data/3_average_chl/chl_avg_{year}{str(month).zfill(2)}.npy",
                chl_avg,
            )
            del dt_range, chl_a, chl_avg

        # merged chl 저장
        all_chl = np.concatenate(all_chl, axis=0)
        print(all_chl.shape)
        np.save(f"{cfg.work_space}/data/2_merged_chl/chl_{year}.npy", all_chl)
        del all_chl

    # mask 생성
    mask = np.zeros((380, 700))
    years = np.arange(2012, 2022)
    for year in years:
        print("year:", year)
        # 클로로필 데이터 불러오기
        chl_a = np.load(f"{cfg.work_space}/data/2_merged_chl/chl_{year}.npy")
        chl_a = np.nanmean(chl_a, axis=0)
        chl_a = np.where(np.isnan(chl_a), 0, 1)
        lat = np.load(f"{cfg.work_space}/data/2_merged_chl/lat.npy")
        lon = np.load(f"{cfg.work_space}/data/2_merged_chl/lon.npy")
        mask = mask + chl_a
        del chl_a

    mask = np.where(mask == 0, True, False)
    # figure_basemap(lat,lon,mask,vmax=1)

    np.save(f"{cfg.work_space}/data/2_merged_chl/mask.npy", mask)
    np.save(f"{cfg.work_space}/data/mask.npy", mask)

    ##########################################################################

    def interpolate_timeseries(data):
        # FIXME: (전처리) 앞뒤 평균 시계열 보간
        data_avg = (data[2:] + data[:-2]) / 2
        data[1:-1] = np.where(np.isnan(data[1:-1]), data_avg, data[1:-1])
        return data

    all_data = []
    years = np.arange(2012, 2022)
    for year in years:
        cnt_data = np.load(f"../output/merged_data/chl/chl_{year}.npy")
        all_data.append(cnt_data)
    all_data = np.concatenate(all_data, axis=0)  # 2월29일포함

    # 공간/시간 보간 수행
    count0 = (~np.isnan(all_data)).sum()
    # FIXME: 전처리3. 공간보간
    num_cores = 2
    pool = Pool(num_cores)
    all_data = pool.map(interpolate_2d, all_data)
    all_data = np.array(all_data)
    count1 = (~np.isnan(all_data)).sum()
    print("- 공간보간:", count1 - count0)

    # FIXME: 전처리3. 시계열 보간
    all_data = interpolate_timeseries(all_data)
    count2 = (~np.isnan(all_data)).sum()
    print("- 시계열 보간:", count2 - count1)

    # 연도별 저장
    dt_range = pd.date_range(datetime(2012, 1, 1), datetime(2021, 12, 31), freq="D")
    for year in np.arange(2012, 2022):
        cnt_data = all_data[dt_range.year == year].copy()
        np.save(f"../output/interpolate/chl/chl_{year}.npy", cnt_data)

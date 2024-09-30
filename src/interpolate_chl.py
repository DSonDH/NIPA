import gc
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from netCDF4 import Dataset
from datetime import datetime, timedelta
from scipy.interpolate import griddata
from mpl_toolkits.basemap import maskoceans

# 결과 시각화 (원하는 경우)
from mpl_toolkits.basemap import Basemap
from matplotlib.colors import LogNorm
from scipy.ndimage import generic_filter
from pyproj import Proj, transform, crs
from utils_khj.step0_0_check_data_chl import basemap_cmap_norm, basemap_colorbar
from interpolate_chl_utils import (
    load_data,
    crop_by_masking_remove_outliers,
    interpolate_space,
    save_crop_data_to_netcdf,
    draw_img,
    is_equivalent_time_interval,
)


if __name__ == "__main__":
    # TODO:FIXME:
    # Set the base directory and date range
    os.makedirs("./outputs", exist_ok=True)

    base_dir = "E:/chlp"
    date_range = pd.date_range(start="20190101", end="20231231")
    dates_str = date_range.strftime("%Y%m%d").tolist()
    kernel = np.ones((5, 5)) / 25  # 5x5 box filter
    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)

    if not os.path.exists("./data/dict_chla_merged.pkl"):
        # 모든 데이터 매번 읽을수는 없으므로, 읽괄 읽고 ROI선택하고 QC해서 저장해놓기
        dict_chla_merged = {k: None for k in dates_str}
        for date in dates_str:
            print(f"\n\n Processing {date}...")

            flag = ""
            start_time = time.time()
            target_file = (
                rf"{base_dir}\{date[:4]}\{date[4:6]}\UST21_L3_Merged-Chla-1D_{date}.nc"
            )

            if not os.path.exists(target_file):
                print(f"File {target_file} not found. Skipping to the next date.")
                continue

            # Crop data before temporal interpolation
            lat, lon, chla = load_data(target_file)
            lat, lon, chla, err_timeItp = crop_by_masking_remove_outliers(
                lat, lon, chla, lat_range, lon_range
            )
            if err_timeItp is not None:
                print(f"Skipping {date} by {err_timeItp} bug.")
                continue

            if date == dates_str[0]:
                lat_criteria = lat
                lon_criteria = lon
            else:
                assert np.array_equal(lat, lat_criteria), "lat mismatch!!"
                assert np.array_equal(lon, lon_criteria), "lng mismatch!!"

            dict_chla_merged[date] = chla
            # dict_lat_merged[dates] = lat
            # dict_lon_merged[dates] = lon

        joblib.dump(dict_chla_merged, "./data/dict_chla_merged.pkl")
        joblib.dump(lat_criteria, "./data/lat_criteria.pkl")
        joblib.dump(lon_criteria, "./data/lon_criteria.pkl")

    # crop, outlier 제거한 이미지 저장
    chla_whole = joblib.load("./data/dict_chla_merged.pkl")
    lat_criteria = joblib.load("./data/lat_criteria.pkl").data[:]
    lon_criteria = joblib.load("./data/lon_criteria.pkl").data[:]
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/{date}_chl_original.png"
        chla = (
            chla_whole[date]
            if chla_whole[date] is not None
            else np.full_like(lat_criteria, np.nan)
        )
        draw_img(lat_criteria, lon_criteria, chla, title, fname)

    # 시간보간 =================================================================

    # TODO: 전후5일 : 10일까지 linear 보간을 허용해보자.
    lat_criteria = joblib.load("./data/lat_criteria.pkl").data[:]
    lon_criteria = joblib.load("./data/lon_criteria.pkl").data[:]

    if not os.path.exists("./data/chla_Tintp.pkl"):
        chla_whole = joblib.load("./data/dict_chla_merged.pkl")
        assert len(chla_whole) == len(dates_str), "불러온 데이터의 개수가 맞지 않음"

        # Create a 3D array to store chlorophyll-a data
        chla_3d = np.full((len(dates_str), *lat_criteria.shape), np.nan)

        # Populate the 3D array with available data
        for idx, date in enumerate(dates_str):
            if chla_whole[date] is not None:
                chla_3d[idx] = chla_whole[date]

        # Create a DataFrame to store the chlorophyll-a data
        columns = [
            f"lat{i}_lon{j}"
            for i in range(lat_criteria.shape[0])
            for j in range(lat_criteria.shape[1])
        ]
        df_chla = pd.DataFrame(
            chla_3d.reshape(len(dates_str), -1),
            index=pd.to_datetime(dates_str),
            columns=columns,
        )

        assert is_equivalent_time_interval(
            df_chla.index, pd.Timedelta("1D")
        ), "시간 간격이 일정하지 않음"

        num_nonan_bf = df_chla.count().sum()
        print(
            f"% of existing values before Time-Intp.: {100 * num_nonan_bf / df_chla.size :.2f}%"
        )

        # df_chla = pd.DataFrame(
        #     {
        #         "A": [1, np.nan, 2, np.nan, 4, np.nan],
        #         "B": [5, np.nan, np.nan, np.nan, np.nan, 8],
        #         "C": [9, 10, 11, 12, np.nan, np.nan],
        #     }
        # )

        # isNan = df_test.isna()
        # group1 = isNan.ne(isNan.shift()).cumsum()
        # df_test.interpolate(limit=1, limit_direction="both", inplace=True)
        # for col in df_test.columns:
        #     groupSize = df_test.groupby([group1[col], isNan[col]]).transform("size")
        #     mask = (groupSize >= 2) & isNan[col]
        #     df_test[col] = df_test[col].mask(mask)

        # interpolation 전에 nan 정보 미리 추출
        isNan = df_chla.isna()
        group1 = isNan.ne(isNan.shift()).cumsum()

        df_chla.interpolate(  # 1분정도 소요
            method="linear",
            limit=5,  # FIXME:
            limit_direction="both",
            limit_area="inside",
            inplace=True,
        )

        # nan이 기준보다 긴 기간은 다시 nan으로 처리  # 몇분정도 걸리지?
        for col in df_chla.columns:
            groupSize = df_chla.groupby([group1[col], isNan[col]]).transform("size")
            mask = (groupSize >= 10) & isNan[col]  # FIXME:
            df_chla[col] = df_chla[col].mask(mask)

        num_nonan_aft = df_chla.count().sum()
        print(
            f"% of existing values after Time-Intp.: {100 * num_nonan_aft / df_chla.size :.2f}%"
        )

        chla_3d_Tintp = df_chla.to_numpy().reshape(len(dates_str), *lat_criteria.shape)

        joblib.dump(chla_3d_Tintp, "./data/chla_Tintp.pkl")
    else:
        chla_3d_Tintp = joblib.load("./data/chla_Tintp.pkl")

    # FIXME: save time-interpolated data with joblib
    # crop, outlier 제거, 시간보간한 이미지 저장
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'Time-Interpolated Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/{date}_chl_TimeItp.png"
        chla = chla_3d_Tintp[idx]
        draw_img(lat_criteria, lon_criteria, chla, title, fname)

    # ==========================================================================
    # 공간 보간. 공간보간은 못할정도면 버리는게 맞는듯 ==========================
    chla_SpaceIntp, flag, err_spaceItp = interpolate_space(
        lat, lon, chla, flag, method="linear"
    )

    # 육지 부분 nan 마스킹
    chla_SpaceIntp = maskoceans(lon, lat, chla_SpaceIntp, inlands=True).data

    # save outputs
    output_fname = f"./outputs/{dates}_processed_chl.nc"
    save_crop_data_to_netcdf(target_file, output_fname, lat, lon, chla_SpaceIntp)

    # crop, outlier 제거, 시간보간, 공간보간한 이미지 저장
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'SpatioTime-Interpolated Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/{date}_chl_SpaceTimeItp.png"
        chla = chla_3d_Tintp[idx]
        draw_img(lat_criteria, lon_criteria, chla, title, fname)

    # 클로로필 전용 격자 추출
    # TODO:FIXME: 나만의 grid를 만들고 저장해서 가장 가까운 지점 뽑아내도록하기
    # TODO:FIXME: 격자 만들어서 익덱스 뽑고
    # 전체 nan은 아닌지, shape? 이 이상하진 않은지 등등 무결성 체크
    # print("Processing finished well!")

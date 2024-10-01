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
from interpolate_chl_utils import (
    load_data,
    crop_by_masking_remove_outliers,
    interpolate_space,
    save_crop_data_to_netcdf,
    draw_img,
    is_equivalent_time_interval,
)


if __name__ == "__main__":
    """
    # TODO:FIXME:
    1. crop area최적화 : ROI를 포함하는 crop mask 뽑아서 그냥 2d아닌 1d로 전처리 진행하자

    2. ROI랑 sample이랑 그림 그려보면 영역 다른거 왜 그런건지 원인 찾기.
        서로 포함하지 않는 영역이 있으니깐 좀 이상함. shift + rescale된거같은 느낌
    
    3. 가시화해서 잘 됬는지 확인

    4. 공간보간 구현 및 가시화
    """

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
        dict_lat_merged = {k: None for k in dates_str}
        dict_lon_merged = {k: None for k in dates_str}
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
            lat_tmp, lon_tmp, chla = load_data(target_file)
            if date == dates_str[0]:
                # FIXME hardcoding. crop하는 함수에서도 하드코딩함
                lat_rough_crop = lat_tmp[3800 : 4500, 3400 : 4400]
                lon_rough_crop = lon_tmp[3800 : 4500, 3400 : 4400]
                joblib.dump(lat_rough_crop, "./data/lat_rough_crop.pkl")
                joblib.dump(lon_rough_crop, "./data/lon_rough_crop.pkl")

            lat_tmp, lon_tmp, chla, msg = crop_by_masking_remove_outliers(
                lat_tmp, lon_tmp, chla, lat_range, lon_range
            )
            if msg is not None:
                print(f"Skipping {date} by {msg}.")
                continue

            # if date == dates_str[0]:
            #     lat = lat_tmp
            #     lon = lon_tmp
            # else:
            #     assert np.array_equal(lat_tmp, lat), "lat mismatch!!"
            #     assert np.array_equal(lon_tmp, lon), "lng mismatch!!"

            dict_chla_merged[date] = chla
            dict_lat_merged[date] = lat_tmp
            dict_lon_merged[date] = lon_tmp

        joblib.dump(dict_chla_merged, "./data/dict_chla_merged.pkl")
        joblib.dump(dict_lat_merged, "./data/dict_lat_merged.pkl")
        joblib.dump(dict_lon_merged, "./data/dict_lon_merged.pkl")

    # crop, outlier 제거한 이미지 저장
    chla_whole = joblib.load("./data/dict_chla_merged.pkl")
    lat = joblib.load("./data/lat_rough_crop.pkl")
    lon = joblib.load("./data/lon_rough_crop.pkl")
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/{date}_chl_original.png"
        chla = (
            chla_whole[date]
            if chla_whole[date] is not None
            else np.full_like(lat, np.nan)
        )
        draw_img(lat, lon, chla, title, fname)

    # 시간보간 =================================================================
    # FIXME: 실제 ROI 영역의 mask에 해당하는 것들로 연산되도록 바꾸기
    # 실제 mask들은 모든 sample에서 동인한 인덱스를 가지므로 df로 만들어도 될듯.
    # TODO: 전후5일 : 10일까지 linear 보간을 허용해보자.
    if not os.path.exists("./data/chla_Tintp.pkl"):
        chla_whole = joblib.load("./data/dict_chla_merged.pkl")
        lat_whole = joblib.load("./data/dict_lat_merged.pkl")
        lon_whole = joblib.load("./data/dict_lon_merged.pkl")

        assert len(chla_whole) == len(dates_str), "불러온 데이터의 개수가 맞지 않음"
        assert len(lat_whole) == len(dates_str), "불러온 데이터의 개수가 맞지 않음"
        assert len(lon_whole) == len(dates_str), "불러온 데이터의 개수가 맞지 않음"

        # # Create a 3D array to store chlorophyll-a data
        # chla_3d = np.full((len(dates_str), *lat.shape), np.nan)

        # # Populate the 3D array with available data
        # for idx, date in enumerate(dates_str):
        #     if chla_whole[date] is not None:
        #         chla_3d[idx] = chla_whole[date]

        # # Create a DataFrame to store the chlorophyll-a data
        # columns = [
        #     f"lat{i}_lon{j}"
        #     for i in range(lat.shape[0])
        #     for j in range(lat.shape[1])
        # ]
        # df_chla = pd.DataFrame(
        #     chla_3d.reshape(len(dates_str), -1),
        #     index=pd.to_datetime(dates_str),
        #     columns=columns,
        # )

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

        chla_3d_Tintp = df_chla.to_numpy().reshape(len(dates_str), *lat.shape)

        joblib.dump(chla_3d_Tintp, "./data/chla_Tintp.pkl")
    else:
        chla_3d_Tintp = joblib.load("./data/chla_Tintp.pkl")

    # # crop, outlier 제거, 시간보간한 이미지 저장
    # for idx, date in enumerate(dates_str):
    #     target_date = pd.to_datetime(date)
    #     title = f'Time-Interpolated Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
    #     fname = f"./outputs/{date}_chl_TimeItp.png"
    #     chla = chla_3d_Tintp[idx]
    #     draw_img(lat_criteria, lon_criteria, chla, title, fname)


    # FIXME: lat, lon중에서 임시로 crop한거말고 실제로 roi 내부 mask로 연산하도록 바꾸기
    # 클로로필 전용 격자 생성  ==================================================
    if not os.path.exists("./data/my_grid.npy"):
        # Create a grid spanning the lat_range and lon_range with the same interval
        interval = 0.01  # Define the interval for latitude
        lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
        lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)
        lat_mesh, lon_mesh = np.meshgrid(lat_grid, lon_grid)
        lat_mesh = lat_mesh.T[::-1, :]
        lon_mesh = lon_mesh.T
        np.save("./data/chla_grid.npy", (lat_mesh, lon_mesh))

        # allocate to the nearest grid
        # 이 allocation 정보도 저장할 필요가 있나... ? 다른 자료들은
        # 각각의 위경도를 가지고 있고, 그에따른 각각의 matching index를 가질테니
        # 필요없을거같은데 ..
        lat_alloc_idx = np.argmin(
            np.abs(lat.reshape(-1, 1) - lat_mesh[:, 0]), axis=1
        )
        lon_alloc_idx = np.argmin(
            np.abs(lon.reshape(-1, 1) - lon_mesh[0, :]), axis=1
        )

        # if multiple points are allocated to the same grid, take the average
        chla_3d_grid = np.full(
            (len(dates_str), lat_mesh.shape[0], lon_mesh.shape[1]), np.nan
        )
        for idx_lat in range(lat_mesh.shape[0]):
            for idx_lon in range(lon_mesh.shape[1]):
                lat_mask = lat_alloc_idx == idx_lat
                lon_mask = lon_alloc_idx == idx_lon

                mask = lat_mask.reshape(lat.shape) & lon_mask.reshape(
                    lon.shape
                )
                num_selected = mask.sum()
                if num_selected > 0:  # 자료가 하나라도 있으면 기록
                    # RuntimeWarning: Mean of empty slice 뜨지만 nanmean이 꼭 필요함
                    chla_3d_grid[:, idx_lat, idx_lon] = np.nanmean(
                        chla_3d_Tintp[:, mask], axis=1
                    )

        # grid가 전체 nan은 아닌지 등등 오류 체크
        assert not np.all(np.isnan(chla_3d_grid)), "전체 nan으로 채워졌음"

        print(np.isnan(chla_3d_grid).sum() / chla_3d_grid.size * 100)
        print(np.isnan(chla_3d_Tintp).sum() / chla_3d_Tintp.size * 100)

        joblib.dump(chla_3d_grid, "./data/chla_grid.pkl")
    else:
        chla_3d_grid = joblib.load("./data/chla_grid.pkl")

    # TODO: 왜 draw_img에서 영역이 바뀌었을까?
    lat
    lon  # 이건 실제 데이터가 있는 영역인건가?
    lat_mesh  # 이건 임의로 잡은 영역인거고
    lon_mesh

    # after grid matching, draw the image
    lat_grid_dup = np.tile(lat_grid, (chla.shape[1], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (chla.shape[0], 1))
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'Grid-matched Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/{date}_chl_TimeItpGridMatch.png"
        draw_img(lat_grid_dup, lon_grid_dup, chla_3d_grid[idx, :], title, fname)


    # TODO:FIXME:
    # 공간 보간 =================================================================
    chla_SpaceIntp_whole = []
    chla_SpaceIntp_flags = []
    for idx, date in enumerate(dates_str):
        chla_SpaceIntp, flags = interpolate_space(
            lat, lon, chla_3d_grid[idx], method="linear"
        )
        chla_SpaceIntp_whole.append(chla_SpaceIntp)
        chla_SpaceIntp_flags.append(flags)

    # 육지 부분 nan 마스킹
    chla_SpaceIntp = maskoceans(lon_tmp, lat_tmp, chla_SpaceIntp, inlands=True).data

    # save outputs
    output_fname = f"./outputs/{dates}_processed_chl.nc"
    save_crop_data_to_netcdf(target_file, output_fname, lat_tmp, lon_tmp, chla_SpaceIntp)

    # crop, outlier 제거, 시간보간, 공간보간한 이미지 저장
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'SpatioTime-Interpolated Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/{date}_chl_SpaceTimeItp.png"
        chla = chla_3d_Tintp[idx]
        draw_img(lat, lon, chla, title, fname)

    print("Processing finished well!")

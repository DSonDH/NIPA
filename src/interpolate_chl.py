import os
import time
import joblib
import numpy as np
import pandas as pd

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

from multiprocessing import Pool


def process_interpolate_space(args):
    lat_grid, lon_grid, chla_3d_grid_sample = args
    chla_SpaceIntp = interpolate_space(lat_grid, lon_grid, chla_3d_grid_sample)
    return chla_SpaceIntp


if __name__ == "__main__":
    os.makedirs("./outputs", exist_ok=True)

    base_dir = "E:/chlp"
    date_range = pd.date_range(start="20190101", end="20231231")
    dates_str = date_range.strftime("%Y%m%d").tolist()
    kernel = np.ones((5, 5)) / 25  # 5x5 box filter
    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)

    # FIXME: debug용
    # dates_str = ["20190105"]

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
                lat_rough_crop = lat_tmp[3839:4169, 3532:4251]
                lon_rough_crop = lon_tmp[3839:4169, 3532:4251]
                joblib.dump(lat_rough_crop, "./data/lat_rough_crop.pkl")
                joblib.dump(lon_rough_crop, "./data/lon_rough_crop.pkl")

            lat_tmp, lon_tmp, chla, msg = crop_by_masking_remove_outliers(
                lat_tmp, lon_tmp, chla, lat_range, lon_range, date=date
            )

            # FIXME: removeit
            if msg is not None:
                chla = np.full(lat_rough_crop.shape, np.nan)

            target_date = pd.to_datetime(date)
            title = f'Outlier Removed Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
            fname = f"./outputs/{date}_chl_outlierRemoved.png"
            draw_img(lat_rough_crop, lon_rough_crop, chla, title, fname)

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

        joblib.dump(dict_lat_merged["20190101"], "./data/lat_ROI_in_roughArea.pkl")
        joblib.dump(dict_lon_merged["20190101"], "./data/lon_ROI_in_roughArea.pkl")

    # crop, outlier 제거한 이미지 저장
    # chla_whole = joblib.load("./data/dict_chla_merged.pkl")
    # lat = joblib.load("./data/lat_rough_crop.pkl")
    # lon = joblib.load("./data/lon_rough_crop.pkl")
    # for idx, date in enumerate(dates_str):
    #     target_date = pd.to_datetime(date)
    #     title = f'Outlier Removed Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
    #     fname = f"./outputs/{date}_chl_outlierRemoved.png"
    #     chla = (
    #         chla_whole[date]
    #         if chla_whole[date] is not None
    #         else np.full_like(lat, np.nan)
    #     )
    #     draw_img(lat, lon, chla, title, fname)

    # 시간보간 =================================================================
    if not os.path.exists("./data/chla_Tintp_roughArea.pkl"):
        chla_whole = joblib.load("./data/dict_chla_merged.pkl")
        lat_rough = joblib.load("./data/lat_ROI_in_roughArea.pkl")
        lon_rough = joblib.load("./data/lon_ROI_in_roughArea.pkl")

        assert len(chla_whole) == len(dates_str), "불러온 데이터의 개수가 맞지 않음"

        # step1 임의로 자른것 내에서 유효한 lat,lon을 추출
        valid_mask = ~np.isnan(lat_rough) & ~np.isnan(lon_rough)
        lat_roi = lat_rough[valid_mask]
        lon_roi = lon_rough[valid_mask]

        df_chla = pd.DataFrame(
            index=pd.to_datetime(dates_str), columns=np.arange(lat_roi.size)
        )

        assert is_equivalent_time_interval(
            df_chla.index, pd.Timedelta("1D")
        ), "시간 간격이 1일로 일정하지 않음"

        for idx, date in enumerate(dates_str):
            if chla_whole[date] is None:
                continue

            df_chla.loc[date] = chla_whole[date][valid_mask]
        df_chla = df_chla.astype(float)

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

        timeInterpLimit = 5  # FIXME:
        df_chla.interpolate(  # 1분정도 소요
            method="linear",
            limit=timeInterpLimit,  # FIXME:
            limit_direction="both",
            limit_area="inside",
            inplace=True,
        )

        # nan이 기준보다 긴 기간은 다시 nan으로 처리  # 몇분정도 걸리지?
        for col in df_chla.columns:
            groupSize = df_chla.groupby([group1[col], isNan[col]]).transform("size")
            mask = (groupSize >= timeInterpLimit * 2) & isNan[col]  # FIXME:
            df_chla[col] = df_chla[col].mask(mask)

        num_nonan_aft = df_chla.count().sum()
        print(
            f"% of existing values after Time-Intp.: {100 * num_nonan_aft / df_chla.size :.2f}%"
        )

        chla_whole_new = np.full((len(dates_str), *lat_rough.shape), np.nan)
        for idx, date in enumerate(dates_str):
            if df_chla.loc[date].isna().all():
                continue
            chla_whole_new[idx][valid_mask] = df_chla.loc[date]

        joblib.dump(chla_whole_new, "./data/chla_Tintp_roughArea.pkl")
    else:
        chla_3d_Tintp = joblib.load("./data/chla_Tintp_roughArea.pkl")
        lat_rough = joblib.load("./data/lat_ROI_in_roughArea.pkl")
        lon_rough = joblib.load("./data/lon_ROI_in_roughArea.pkl")

    # # crop, outlier 제거, 시간보간한 이미지 저장
    # lat = joblib.load("./data/lat_rough_crop.pkl")
    # lon = joblib.load("./data/lon_rough_crop.pkl")
    # for idx, date in enumerate(dates_str):
    #     target_date = pd.to_datetime(date)
    #     title = f'Time-Interpolated Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
    #     fname = f"./outputs/{date}_chl_TimeItp.png"
    #     chla = chla_3d_Tintp[idx]
    #     draw_img(lat, lon, chla, title, fname)

    interval = 0.0025  # FIXME: Define the interval
    lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
    lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)

    # 클로로필 전용 격자 생성  ==================================================
    if not os.path.exists("./data/chla_grided.pkl"):
        # Create a grid spanning the lat_range and lon_range with the same interval
        lat_mesh, lon_mesh = np.meshgrid(lat_grid, lon_grid)
        lat_mesh = lat_mesh.T[::-1, :]
        lon_mesh = lon_mesh.T
        np.save("./data/chla_grid.npy", (lat_mesh, lon_mesh))

        valid_mask = ~np.isnan(lat_rough) & ~np.isnan(lon_rough)
        lat_roi = lat_rough[valid_mask]
        lon_roi = lon_rough[valid_mask]
        chla_roi = chla_3d_Tintp[:, valid_mask]

        # allocate to the nearest grid
        lat_alloc_idx = np.argmin(
            np.abs(lat_roi.reshape(-1, 1) - lat_mesh[:, 0]), axis=1
        )
        lon_alloc_idx = np.argmin(
            np.abs(lon_roi.reshape(-1, 1) - lon_mesh[0, :]), axis=1
        )

        # if multiple points are allocated to the same grid, take the average
        chla_3d_grid = np.full(
            (len(dates_str), lat_mesh.shape[0], lon_mesh.shape[1]), np.nan
        )
        for idx_lat in range(lat_mesh.shape[0]):
            for idx_lon in range(lon_mesh.shape[1]):

                mask = (lat_alloc_idx == idx_lat) & (lon_alloc_idx == idx_lon)
                num_selected = mask.sum()

                if num_selected > 0:  # 자료가 하나라도 있으면 기록
                    # RuntimeWarning: Mean of empty slice 뜨지만 nanmean이 꼭 필요함
                    chla_3d_grid[:, idx_lat, idx_lon] = np.nanmean(
                        chla_roi[:, mask], axis=1
                    )

        # grid가 전체 nan은 아닌지 등등 오류 체크
        assert not np.all(np.isnan(chla_3d_grid)), "전체 nan으로 채워졌음"

        print(np.isnan(chla_3d_grid).sum() / chla_3d_grid.size * 100)
        print(np.isnan(chla_3d_Tintp).sum() / chla_3d_Tintp.size * 100)

        joblib.dump(chla_3d_grid, "./data/chla_grided.pkl")
    else:
        chla_3d_grid = joblib.load("./data/chla_grided.pkl")

    # # after grid matching, draw the image
    # lat_grid_dup = np.tile(lat_grid, (chla_3d_grid.shape[2], 1)).T[::-1, :]
    # lon_grid_dup = np.tile(lon_grid, (chla_3d_grid.shape[1], 1))
    # for idx, date in enumerate(dates_str):
    #     target_date = pd.to_datetime(date)
    #     title = f'Grided Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
    #     fname = f"./outputs/{date}_chl_TimeItpGridMatch.png"
    #     draw_img(lat_grid_dup, lon_grid_dup, chla_3d_grid[idx, :], title, fname)
    # exit()

    # 공간 보간 =================================================================
    lat_grid_dup = np.tile(lat_grid, (chla_3d_grid.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (chla_3d_grid.shape[1], 1))

    """ old code
    chla_SpaceIntp_whole = []
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        chla_SpaceIntp = interpolate_space(
            lat_grid, lon_grid, chla_3d_grid[idx]
        )
        chla_SpaceIntp_whole.append(chla_SpaceIntp)
    """
    if not os.path.exists("./data/chla_interp_finished.pkl"):
        pool = Pool(30)  # 20으로 했을 때 9시간 소요

        results = pool.map(
            process_interpolate_space,
            [(lat_grid, lon_grid, chla_3d_grid[idx]) for idx in range(len(dates_str))],
        )

        chla_SpaceIntp_whole = np.array([result for result in results])

        # # 육지 부분 nan 마스킹  TODO: 이건 dataloader에서 처리하는게 좋을듯
        # for i in range(len(dates_str)):
        #     chla_SpaceIntp = maskoceans(
        #         lon_grid_dup, lat_grid_dup, chla_SpaceIntp_whole[i, ...], inlands=True
        #     ).data

        # save outputs
        joblib.dump(chla_SpaceIntp_whole, f"./data/chla_interp_finished.pkl")

        # save_crop_data_to_netcdf(
        #     target_file, output_fname, lat_grid_dup, lon_grid_dup, chla_SpaceIntp
        # )
    else:
        chla_SpaceIntp_whole = joblib.load("./data/chla_interp_finished.pkl")

    # crop, outlier 제거, 시간보간, 공간보간한 이미지 저장
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'SpatioTime-Interpolated Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/{date}_chl_SpaceTimeItp.png"
        chla = chla_SpaceIntp_whole[idx]
        draw_img(lat_grid_dup, lon_grid_dup, chla, title, fname)

    print("Processing finished well!")

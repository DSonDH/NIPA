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
from Step1_interpolate_SST_utils import (
    load_data,
    crop_by_masking_remove_outliers,
    interpolate_space,
    draw_and_save_entire_area,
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

    base_dir = "data/raw/SST"
    date_range = pd.date_range(start="20190101", end="20231231")
    dates_str = date_range.strftime("%Y%m%d").tolist()
    kernel = np.ones((5, 5)) / 25  # 5x5 box filter
    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)

    # FIXME debug용
    # dates_str = ["20190413"]

    if not os.path.exists("outputs/satellite_image_processed/SST"):
        os.makedirs("outputs/satellite_image_processed/SST")

    if not os.path.exists("./data/dict_SST_merged.pkl"):
        # 모든 데이터 매번 읽을수는 없으므로, 읽괄 읽고 ROI선택하고 QC해서 저장해놓기
        dict_SST_merged = {k: None for k in dates_str}
        for date in dates_str:
            if os.path.exists(
                f"./outputs/satellite_image_processed/SST/{date}_SST_step1.png"
            ):
                continue

            print(f"\n\n Processing {date}...")

            flag = ""
            start_time = time.time()
            target_file = f"{base_dir}/{date[:4]}/{date}090000-JPL-L4_GHRSST-SSTfnd-MUR-GLOB-v02.0-fv04.1.nc"

            if not os.path.exists(target_file):
                print(f"File {target_file} not found. Skipping to the next date.")
                continue

            # Crop data before temporal interpolation
            lat_tmp, lon_tmp, sst = load_data(target_file)

            if sst is None:
                print(f"Skipping {date} by no data.")
                continue

            if date == dates_str[0]:
                # FIXME hardcoding. crop하는 함수에서도 하드코딩함

                draw_and_save_entire_area(
                    date,
                    lat_tmp,
                    lon_tmp,
                    sst,
                    figure_save_dir="outputs/satellite_image_processed",
                    img_name=f"{date}_SST_raw.png",
                )

                # TODO 이 숫자는 crop_by_masking_remove_outliers 함수에서 찾아야하는 값임
                # [(1324, 1349), (7330, 7381)]
                lat_rough_crop = lat_tmp[1324:1349]
                lon_rough_crop = lon_tmp[7330:7381]
                joblib.dump(lat_rough_crop, "./data/SST_lat_rough_crop.pkl")
                joblib.dump(lon_rough_crop, "./data/SST_lon_rough_crop.pkl")

            lat_tmp, lon_tmp, sst, msg = crop_by_masking_remove_outliers(
                lat_tmp, lon_tmp, sst, lat_range, lon_range, date=date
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

            dict_SST_merged[date] = sst

        joblib.dump(dict_SST_merged, "./data/dict_SST_merged.pkl")

    # 시간보간 =================================================================
    if not os.path.exists("./data/SST_Tintp_roughArea.pkl"):
        print("Time Interpolation starts !!!")
        SST_whole = joblib.load("./data/dict_SST_merged.pkl")
        lat_rough = joblib.load("./data/SST_lat_rough_crop.pkl")
        lon_rough = joblib.load("./data/SST_lon_rough_crop.pkl")

        assert len(SST_whole) == len(dates_str), "불러온 데이터의 개수가 맞지 않음"

        # step1 임의로 자른것 내에서 유효한 lat,lon을 추출
        assert np.isnan(lat_rough).any() == False and np.isnan(lon_rough).any() == False
        lat_roi = lat_rough
        lon_roi = lon_rough

        df_SST = pd.DataFrame(
            index=pd.to_datetime(dates_str), columns=np.arange(lat_roi * lon_roi)
        )

        from netCDF4 import Dataset as Netcdf4Data

        test = Netcdf4Data(
            "data/raw/SST/2019/20190102090000-JPL-L4_GHRSST-SSTfnd-MUR-GLOB-v02.0-fv04.1.nc"
        )
        test.variables["analysed_sst"]

        assert is_equivalent_time_interval(
            df_SST.index, pd.Timedelta("1D")
        ), "시간 간격이 1일로 일정하지 않음"

        for idx, date in enumerate(dates_str):
            if SST_whole[date] is None:
                continue

            df_SST.loc[date] = SST_whole[date]
        df_SST = df_SST.astype(float)

        num_nonan_bf = df_SST.count().sum()
        print(
            f"% of existing values before Time-Intp.: {100 * num_nonan_bf / df_SST.size :.2f}%"
        )

        # interpolation 전에 nan 정보 미리 추출
        isNan = df_SST.isna()
        group1 = isNan.ne(isNan.shift()).cumsum()

        timeInterpLimit = 5  # FIXME:
        df_SST.interpolate(  # 1분정도 소요
            method="linear",
            limit=timeInterpLimit,  # FIXME:
            limit_direction="both",
            limit_area="inside",
            inplace=True,
        )

        # nan이 기준보다 긴 기간은 다시 nan으로 처리  # 몇분정도 걸리지?
        for col in df_SST.columns:
            groupSize = df_SST.groupby([group1[col], isNan[col]]).transform("size")
            mask = (groupSize >= timeInterpLimit * 2) & isNan[col]  # FIXME:
            df_SST[col] = df_SST[col].mask(mask)

        num_nonan_aft = df_SST.count().sum()
        print(
            f"% of existing values after Time-Intp.: {100 * num_nonan_aft / df_SST.size :.2f}%"
        )

        SST_3d_Tintp = np.full((len(dates_str), *lat_rough.shape), np.nan)
        for idx, date in enumerate(dates_str):
            if df_SST.loc[date].isna().all():
                continue
            SST_3d_Tintp[idx] = df_SST.loc[date]
        joblib.dump(SST_3d_Tintp, "./data/SST_Tintp_roughArea.pkl")

    else:
        SST_3d_Tintp = joblib.load("./data/SST_Tintp_roughArea.pkl")
        lat_rough = joblib.load("./data/SST_lat_rough_crop.pkl")
        lon_rough = joblib.load("./data/SST_lon_rough_crop.pkl")

    # crop, outlier 제거, 시간보간한 이미지 저장
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'Time-Interpolated SST for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/{date}_chl_TimeItp.png"
        sst = SST_3d_Tintp[idx]
        draw_img(lat_rough, lon_rough, sst, title, fname)

    interval = 0.0025  # FIXME: Define the interval
    lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
    lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)

    # 클로로필 전용 격자 에 맞추기  =============================================
    assert os.path.exists("./data/chla_grided.pkl"), "chla_grided.pkl not found"
    sst_3d_grid = joblib.load("./data/chla_grided.pkl")

    # after grid matching, draw the image
    lat_grid_dup = np.tile(lat_grid, (sst_3d_grid.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (sst_3d_grid.shape[1], 1))
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'Grided SST for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/{date}_chl_TimeItpGridMatch.png"
        draw_img(lat_grid_dup, lon_grid_dup, sst_3d_grid[idx, :], title, fname)
    # exit()

    # 공간 보간 =================================================================
    lat_grid_dup = np.tile(lat_grid, (sst_3d_grid.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (sst_3d_grid.shape[1], 1))

    if not os.path.exists("./data/SST_interp_finished.pkl"):
        print("Spacial Interpolation starts !!!")
        pool = Pool(20)  # 20으로 했을 때 9시간 소요

        results = pool.map(
            process_interpolate_space,
            [(lat_grid, lon_grid, sst_3d_grid[idx]) for idx in range(len(dates_str))],
        )

        chla_SpaceIntp_whole = np.array([result for result in results])

        # # 육지 부분 nan 마스킹  TODO 이건 dataloader에서 처리하는게 좋을듯

        # save outputs
        joblib.dump(chla_SpaceIntp_whole, f"./data/SST_interp_finished.pkl")
    else:
        chla_SpaceIntp_whole = joblib.load("./data/SST_interp_finished.pkl")

    # crop, outlier 제거, 시간보간, 공간보간한 이미지 저장
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'SpatioTime-Interpolated SST for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/{date}_chl_SpaceTimeItp.png"
        sst = chla_SpaceIntp_whole[idx]
        draw_img(lat_grid_dup, lon_grid_dup, sst, title, fname)

    print("Processing finished well!")

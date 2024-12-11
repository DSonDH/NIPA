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
from interpolate_PAR_utils import (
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

    base_dir = "data/raw/PAR"
    date_range = pd.date_range(start="20190101", end="20231231")
    dates_str = date_range.strftime("%Y%m%d").tolist()
    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)

    # FIXME debug용
    # dates_str = ["20190413"]

    if not os.path.exists("outputs/satellite_image_processed/PAR"):
        os.makedirs("outputs/satellite_image_processed/PAR")

    if not os.path.exists("./data/dict_PAR_merged.pkl"):
        # 모든 데이터 매번 읽을수는 없으므로, 읽괄 읽고 ROI선택하고 QC해서 저장해놓기
        dict_step1_merged = {k: None for k in dates_str}
        for date in dates_str:
            if os.path.exists(
                f"./outputs/satellite_image_processed/KD490/{date}_KD490_step1.png"
            ):
                continue

            print(f"\n\n Processing {date}...")

            flag = ""
            start_time = time.time()
            target_file = (
                # f"{base_dir}/{date[:4]}/AQUA_MODIS.{date}.L3m.DAY.KD.Kd_490.4km.nc"
                f"{base_dir}/{date[:4]}/AQUA_MODIS.{date}.L3m.DAY.PAR.par.4km.nc"
                # f"{base_dir}/{date[:4]}/AQUA_MODIS.{date}.L3m.DAY.POC.poc.4km.nc"
                # f"{base_dir}/{date[:4]}/{date}090000-JPL-L4_GHRSST-SSTfnd-MUR-GLOB-v02.0-fv04.1.nc"
            )

            if not os.path.exists(target_file):
                print(f"File {target_file} not found. Skipping to the next date.")
                continue

            # Crop data before temporal interpolation
            lat_tmp, lon_tmp, data = load_data(target_file)

            if data is None:
                print(f"Skipping {date} by no data.")
                continue

            if date == dates_str[0]:
                # FIXME hardcoding. crop하는 함수에서도 하드코딩함

                draw_and_save_entire_area(
                    date,
                    lat_tmp,
                    lon_tmp,
                    data,
                    figure_save_dir="outputs/satellite_image_processed",
                    img_name=f"{date}_PAR_raw.png",
                )

                # TODO 이 숫자는 crop_by_masking_remove_outliers 함수에서 찾아야하는 값임
                # [(1324, 1349), (7330, 7381)]
                lat_rough_crop = lat_tmp[1324:1349]
                lon_rough_crop = lon_tmp[7330:7381]
                joblib.dump(lat_rough_crop, "./data/PAR_lat_rough_crop.pkl")
                joblib.dump(lon_rough_crop, "./data/PAR_lon_rough_crop.pkl")

            lat_tmp, lon_tmp, data, msg = crop_by_masking_remove_outliers(
                lat_tmp, lon_tmp, data, lat_range, lon_range, date=date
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

            dict_step1_merged[date] = data

        joblib.dump(dict_step1_merged, "./data/dict_PAR_merged.pkl")
    else:
        dict_step1_merged = joblib.load("./data/dict_PAR_merged.pkl")
        lat_rough_crop = joblib.load("./data/PAR_lat_rough_crop.pkl")
        lon_rough_crop = joblib.load("./data/PAR_lon_rough_crop.pkl")

    # # draw step1 images
    # for idx, date in enumerate(dates_str):
    #     if os.path.exists(
    #         f"./outputs/satellite_image_processed/PAR/{date}_PAR_TimeItp.png"
    #     ):
    #         continue
    #     title = f"PAR for {date}"
    #     fname = f"./outputs/satellite_image_processed/PAR/{date}_PAR_step1.png"

    #     # Define data_lat, data_lon, cut_range, and data_boxFilterd
    #     draw_img(
    #         lat_rough_crop,
    #         lon_rough_crop,
    #         dict_step1_merged[date],
    #         title,
    #         fname,
    #     )

    # 시간보간 =================================================================
    if not os.path.exists("./data/PAR_Tintp_roughArea.pkl"):
        print("Time Interpolation starts !!!")
        data_whole = joblib.load("./data/dict_PAR_merged.pkl")
        lat_rough = joblib.load("./data/PAR_lat_rough_crop.pkl")
        lon_rough = joblib.load("./data/PAR_lon_rough_crop.pkl")

        # # FIXME: removeit
        # print("redrawing PAR step1 images")
        # for idx, date in enumerate(dates_str):
        #     target_date = pd.to_datetime(date)
        #     par = PAR_whole[date]
        #     if par is None:
        #         par = np.full((len(lat_rough), len(lon_rough)), np.nan)
        #     title = f'PAR for {target_date.strftime("%Y-%m-%d")}'
        #     fname = f"./outputs/satellite_image_processed/PAR/{date}_PAR_step1.png"
        #     draw_img(lat_rough, lon_rough, par, title, fname)
        # print("redrawing finished")
        # quit()

        assert len(data_whole) == len(dates_str), "불러온 데이터의 개수가 맞지 않음"

        # step1 임의로 자른것 내에서 유효한 lat,lon을 추출
        assert np.isnan(lat_rough).any() == False and np.isnan(lon_rough).any() == False
        lat_roi = lat_rough
        lon_roi = lon_rough

        df = pd.DataFrame(
            index=pd.to_datetime(dates_str),
            columns=np.arange(len(lat_roi) * len(lon_roi)),
        )

        assert is_equivalent_time_interval(
            df.index, pd.Timedelta("1D")
        ), "시간 간격 1일로 일정해야함"

        for idx, date in enumerate(dates_str):
            if data_whole[date] is None:
                continue
            df.loc[date] = data_whole[date].flatten()
        df = df.astype(float)

        num_nonan_bf = df.count().sum()
        print(
            f"% of existing values before Time-Intp.: {100 * num_nonan_bf / df.size :.2f}%"
        )

        # interpolation 전에 nan 정보 미리 추출
        isNan = df.isna()
        group1 = isNan.ne(isNan.shift()).cumsum()

        timeInterpLimit = 5  # FIXME:
        df.interpolate(  # 1분정도 소요
            method="linear",
            limit=timeInterpLimit,  # FIXME:
            limit_direction="both",
            limit_area="inside",
            inplace=True,
        )

        # nan이 기준보다 긴 기간은 다시 nan으로 처리  # for loop이라 2배는 걸리는듯
        for col in df.columns:
            groupSize = df.groupby([group1[col], isNan[col]]).transform("size")
            mask_as_nan = (groupSize >= timeInterpLimit * 2) & isNan[col]  # FIXME:
            df[col] = df[col].mask(mask_as_nan)

        num_nonan_aft = df.count().sum()
        print(
            f"% of existing values after Time-Intp.: {100 * num_nonan_aft / df.size :.2f}%"
        )

        data_3d_Tintp = np.full(
            (len(dates_str), len(lat_rough), len(lon_rough)), np.nan
        )
        for idx, date in enumerate(dates_str):
            if df.loc[date].isna().all():
                continue
            data_3d_Tintp[idx] = df.loc[date].values.reshape(
                len(lat_rough), len(lon_rough)
            )
        joblib.dump(data_3d_Tintp, "./data/PAR_Tintp_roughArea.pkl")

    else:
        data_3d_Tintp = joblib.load("./data/PAR_Tintp_roughArea.pkl")
        lat_rough = joblib.load("./data/PAR_lat_rough_crop.pkl")
        lon_rough = joblib.load("./data/PAR_lon_rough_crop.pkl")

    # # crop, outlier 제거, 시간보간한 이미지 저장
    # for idx, date in enumerate(dates_str):
    #     if os.path.exists(
    #         f"./outputs/satellite_image_processed/PAR/{date}_PAR_TimeItp.png"
    #     ):
    #         continue
    #     target_date = pd.to_datetime(date)
    #     title = f'Time-Interpolated PAR for {target_date.strftime("%Y-%m-%d")}'
    #     fname = f"./outputs/satellite_image_processed/PAR/{date}_PAR_TimeItp.png"
    #     par = par_3d_Tintp[idx]
    #     draw_img(lat_rough, lon_rough, par, title, fname)

    interval = 0.0025  # FIXME: Define the interval
    lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
    lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)

    # 클로로필 전용 격자 에 맞추기  =============================================
    assert os.path.exists("./data/chla_grid.npy"), "chla_grided.pkl not found"

    lat_mesh, lon_mesh = np.load("./data/chla_grid.npy")
    if not os.path.exists("./data/PAR_grided.pkl"):

        print("Grid matching starts !!!")

        # allocate to the nearest grid
        lat_alloc_idx = np.argmin(
            np.abs(lat_rough.reshape(-1, 1) - lat_mesh[:, 0]), axis=1
        )
        lon_alloc_idx = np.argmin(
            np.abs(lon_rough.reshape(-1, 1) - lon_mesh[0, :]), axis=1
        )

        # if multiple points are allocated to the same grid, take the average
        data_3d_grid = np.full(
            (len(dates_str), lat_mesh.shape[0], lon_mesh.shape[1]), np.nan
        )
        for idx_lat in range(lat_mesh.shape[0]):
            for idx_lon in range(lon_mesh.shape[1]):

                mask_lat = lat_alloc_idx == idx_lat
                mask_lon = lon_alloc_idx == idx_lon
                num_selected = mask_lat.sum() * mask_lon.sum()

                if num_selected > 0:  # 자료가 하나라도 있으면 기록
                    # RuntimeWarning: Mean of empty slice 뜨지만 nanmean이 꼭 필요함
                    data_3d_grid[:, idx_lat, idx_lon] = np.nanmean(
                        data_3d_Tintp[:, mask_lat, mask_lon], axis=1
                    )

        # grid가 전체 nan은 아닌지 등등 오류 체크
        assert not np.all(np.isnan(data_3d_grid)), "전체 nan으로 채워졌음"

        print(np.isnan(data_3d_grid).sum() / data_3d_grid.size * 100)
        print(np.isnan(data_3d_Tintp).sum() / data_3d_Tintp.size * 100)

        joblib.dump(data_3d_grid, "./data/PAR_grided.pkl")
    else:
        data_3d_grid = joblib.load("./data/PAR_grided.pkl")

    # # after grid matching, draw the image
    # for idx, date in enumerate(dates_str):
    #     if os.path.exists(
    #         f"./outputs/satellite_image_processed/PAR/{date}_PAR_TimeItpGridMatch.png"
    #     ):
    #         continue
    #     target_date = pd.to_datetime(date)
    #     title = f'Grided PAR for {target_date.strftime("%Y-%m-%d")}'
    #     fname = f"./outputs/satellite_image_processed/PAR/{date}_PAR_TimeItpGridMatch.png"
    #     draw_img(lat_grid, lon_grid, par_3d_grid[idx, :], title, fname)
    # # exit()

    # 공간 보간 =================================================================
    if not os.path.exists("./data/PAR_interp_finished.pkl"):
        print("Spacial Interpolation starts !!!")

        # dates_str = dates_str[:2]  # TODO FIXME debug용
        pool = Pool(20)  #  FIXME 30 20으로 했을 때 9시간 소요

        results = pool.map(
            process_interpolate_space,
            [(lat_grid, lon_grid, data_3d_grid[idx]) for idx in range(len(dates_str))],
        )

        data_SpaceIntp_whole = np.array([result for result in results])

        # # 육지 부분 nan 마스킹  TODO 이건 dataloader에서 처리하는게 좋을듯

        # save outputs
        joblib.dump(data_SpaceIntp_whole, f"./data/PAR_interp_finished.pkl")
    else:
        data_SpaceIntp_whole = joblib.load("./data/PAR_interp_finished.pkl")

    # crop, outlier 제거, 시간보간, 공간보간한 이미지 저장
    for idx, date in enumerate(dates_str):
        if os.path.exists(
            f"./outputs/satellite_image_processed/PAR/{date}_PAR_SpaceTimeItp.png"
        ):
            continue

        target_date = pd.to_datetime(date)
        title = f'SpatioTime-Interpolated PAR for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/satellite_image_processed/PAR/{date}_PAR_SpaceTimeItp.png"
        data = data_SpaceIntp_whole[idx]
        draw_img(lat_grid, lon_grid, data, title, fname)

    print("Processing finished well!")

import os
import time
import joblib
import numpy as np
import pandas as pd

from Step1_interpolate_NPP_utils import (
    load_data,
    draw_and_save_entire_area,
    crop_by_masking_remove_outliers,
    interpolate_space,
    draw_img,
    is_equivalent_time_interval,
)

from multiprocessing import Pool


def process_interpolate_space(args):
    lat_grid, lon_grid, NPP_3d_grid_sample = args
    NPP_SpaceIntp = interpolate_space(lat_grid, lon_grid, NPP_3d_grid_sample)
    return NPP_SpaceIntp


if __name__ == "__main__":
    os.makedirs("./outputs", exist_ok=True)

    base_dir = "data/raw/NPP"

    date_range = pd.DatetimeIndex([])
    for y in range(2019, 2023 + 1):
        date_range = date_range.union(
            pd.date_range(start=f"{y}0101", end=f"{y}1231", freq="8D")
        )
    dates_str = date_range.strftime("%Y%m%d").tolist()

    kernel = np.ones((5, 5)) / 25  # 5x5 box filter
    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)

    # FIXME: debug용
    # dates_str = ["20190131"]

    if not os.path.exists("outputs/satellite_image_processed/NPP"):
        os.makedirs("outputs/satellite_image_processed/NPP")

    if not os.path.exists("./data/dict_NPP_merged.pkl"):
        # 모든 데이터 매번 읽을수는 없으므로, 읽괄 읽고 ROI선택하고 QC해서 저장해놓기
        dict_NPP_merged = {k: None for k in dates_str}
        for date in dates_str:
            # if os.path.exists(
            #     f"./outputs/satellite_image_processed/NPP/{date}_NPP_step1.png"
            # ):
            #     continue

            print(f"\n\n Processing {date}...")

            flag = ""
            start_time = time.time()
            timestamp = pd.to_datetime(date)
            date_yyyyDoY = f"{timestamp.year}{timestamp.dayofyear:03d}"
            target_file = f"{base_dir}/{date[:4]}/vgpm.{date_yyyyDoY}.hdf.gz"

            if not os.path.exists(target_file):
                print(f"File {target_file} not found. Skipping to the next date.")
                continue

            # Crop data before temporal interpolation
            lat_tmp, lon_tmp, data = load_data(target_file)
            if lat_tmp.ndim == 1 and lon_tmp.ndim == 1:
                size_lat = lat_tmp.size
                size_lon = lon_tmp.size

                lat_tmp = np.hstack([lat_tmp.reshape(-1, 1)] * size_lon)
                lon_tmp = np.vstack([lon_tmp[::-1]] * size_lat)[:, ::-1]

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
                    img_name=f"{date}_NPP_raw.png",
                )

                # TODO 이 숫자는 crop_by_masking_remove_outliers 함수에서 찾아야하는 값임
                [(332, 337), (1834, 1845)]
                lat_rough_crop = lat_tmp[332:337, 1834:1845]
                lon_rough_crop = lon_tmp[332:337, 1834:1845]
                joblib.dump(lat_rough_crop, "./data/NPP_lat_rough_crop.pkl")
                joblib.dump(lon_rough_crop, "./data/NPP_lon_rough_crop.pkl")

            lat_tmp, lon_tmp, data, msg = crop_by_masking_remove_outliers(
                lat_tmp, lon_tmp, data, lat_range, lon_range, date=date
            )

            if msg is not None:
                print(f"Skipping {date} by {msg}.")
                continue

            # if date == dates_str[0]:ddd
            #     lat = lat_tmp
            #     lon = lon_tmp
            # else:
            #     assert np.array_equal(lat_tmp, lat), "lat mismatch!!"
            #     assert np.array_equal(lon_tmp, lon), "lng mismatch!!"

            dict_NPP_merged[date] = data

        joblib.dump(dict_NPP_merged, "./data/dict_NPP_merged.pkl")

    # 시간보간 =================================================================
    if not os.path.exists("./data/NPP_Tintp_roughArea.pkl"):
        print("Time Interpolation starts !!!")
        data_whole = joblib.load("./data/dict_NPP_merged.pkl")
        lat_rough = joblib.load("./data/NPP_lat_rough_crop.pkl")
        lon_rough = joblib.load("./data/NPP_lon_rough_crop.pkl")

        assert len(data_whole) == len(dates_str), "불러온 데이터의 개수가 맞지 않음"
        assert lat_rough.shape == lon_rough.shape, "lat, lon의 shape이 다름"

        # step1 임의로 자른것 내에서 유효한 lat,lon을 추출
        valid_mask = ~np.isnan(lat_rough) & ~np.isnan(lon_rough)
        lat_roi = lat_rough[valid_mask]
        lon_roi = lon_rough[valid_mask]  # 2d에서 1d로 바뀜

        df = pd.DataFrame(
            index=pd.to_datetime(dates_str), columns=np.arange(lat_roi.size)
        )

        assert is_equivalent_time_interval(
            df.index, pd.Timedelta("1D")
        ), "시간 간격이 1일로 일정하지 않음"

        for idx, date in enumerate(dates_str):
            if data_whole[date] is None:
                continue

            df.loc[date] = data_whole[date][valid_mask]
        df = df.astype(float)

        num_nonan_bf = df.count().sum()
        print(
            f"% of existing values before Time-Intp.: {100 * num_nonan_bf / df.size :.2f}%"
        )

        # df_NPP = pd.DataFrame(
        #     {
        #         "A": [1, np.nan, np.nan, np.nan, 4, np.nan],
        #         "B": [5, np.nan, np.nan, np.nan, np.nan, 8],
        #         "C": [9, 10, 11, 12, np.nan, np.nan],
        #     }
        # )
        # df_NPP.interpolate(
        #     method="linear",
        #     limit=1,
        #     limit_direction="both",
        #     limit_area="inside",
        #     inplace=True,
        # )

        # interpolation 전에 nan 정보 미리 추출
        isNan = df.isna()
        group1 = isNan.ne(isNan.shift()).cumsum()

        timeInterpLimit = 2  # FIXME:
        df.interpolate(  # 1분정도 소요
            method="linear",
            limit=timeInterpLimit,
            limit_direction="both",
            limit_area="inside",
            inplace=True,
        )

        # nan이 기준보다 긴 기간은 다시 nan으로 처리  # 한시간정도 걸리나?
        for col in df.columns:
            groupSize = df.groupby([group1[col], isNan[col]]).transform("size")
            mask = (groupSize > timeInterpLimit * 2) & isNan[col]
            # limit_direction이 both이므로 2배
            df[col] = df[col].mask(mask)

        num_nonan_aft = df.count().sum()
        print(
            f"% of existing values after Time-Intp.: {100 * num_nonan_aft / df.size :.2f}%"
        )

        NPP_3d_Tintp = np.full((len(dates_str), *lat_rough.shape), np.nan)
        for idx, date in enumerate(dates_str):
            if df.loc[date].isna().all():
                continue
            NPP_3d_Tintp[idx][valid_mask] = df.loc[date]

        joblib.dump(NPP_3d_Tintp, "./data/NPP_Tintp_roughArea.pkl")
    else:
        NPP_3d_Tintp = joblib.load("./data/NPP_Tintp_roughArea.pkl")
        lat_rough = joblib.load("./data/NPP_lat_rough_crop.pkl")
        lon_rough = joblib.load("./data/NPP_lon_rough_crop.pkl")

    # crop, outlier 제거, 시간보간한 이미지 저장
    print("Drawing images after Time-Interpolation...")
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'Time-Interpolated Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/satellite_image_processed/NPP/{date}_chl_TimeItp.png"
        data = NPP_3d_Tintp[idx]
        draw_img(lat_rough, lon_rough, data, title, fname)
    print("Drawing of images after Time-Interpolation finished.")

    interval = 0.0025  # FIXME: Define the interval
    lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
    lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)

    # 클로로필 전용 격자 생성  ==================================================
    if not os.path.exists("./data/NPP_grided.pkl"):
        print("Grid matching starts !!!")
        # Create a grid spanning the lat_range and lon_range with the same interval
        lat_mesh, lon_mesh = np.meshgrid(lat_grid, lon_grid)
        lat_mesh = lat_mesh.T[::-1, :]
        lon_mesh = lon_mesh.T
        np.save("./data/NPP_grid.npy", (lat_mesh, lon_mesh))

        valid_mask = ~np.isnan(lat_rough) & ~np.isnan(lon_rough)
        lat_roi = lat_rough[valid_mask]
        lon_roi = lon_rough[valid_mask]
        NPP_roi = NPP_3d_Tintp[:, valid_mask]

        # allocate to the nearest grid
        lat_alloc_idx = np.argmin(
            np.abs(lat_roi.reshape(-1, 1) - lat_mesh[:, 0]), axis=1
        )
        lon_alloc_idx = np.argmin(
            np.abs(lon_roi.reshape(-1, 1) - lon_mesh[0, :]), axis=1
        )

        # if multiple points are allocated to the same grid, take the average
        NPP_3d_grid = np.full(
            (len(dates_str), lat_mesh.shape[0], lon_mesh.shape[1]), np.nan
        )
        for idx_lat in range(lat_mesh.shape[0]):
            for idx_lon in range(lon_mesh.shape[1]):

                mask = (lat_alloc_idx == idx_lat) & (lon_alloc_idx == idx_lon)
                num_selected = mask.sum()

                if num_selected > 0:  # 자료가 하나라도 있으면 기록
                    # RuntimeWarning: Mean of empty slice 뜨지만 nanmean이 꼭 필요함
                    NPP_3d_grid[:, idx_lat, idx_lon] = np.nanmean(
                        NPP_roi[:, mask], axis=1
                    )
                    # 아래로 해야 엄밀할지도 ... ? (241220)
                    # np.nanmean(
                    #     data_3d_Tintp[:, mask_lat, :][:, :, mask_lon], axis=(1, 2)
                    # )

        # grid가 전체 nan은 아닌지 등등 오류 체크
        assert not np.all(np.isnan(NPP_3d_grid)), "전체 nan으로 채워졌음"

        print(np.isnan(NPP_3d_grid).sum() / NPP_3d_grid.size * 100)
        print(np.isnan(NPP_3d_Tintp).sum() / NPP_3d_Tintp.size * 100)

        joblib.dump(NPP_3d_grid, "./data/NPP_grided.pkl")
    else:
        NPP_3d_grid = joblib.load("./data/NPP_grided.pkl")

    # after grid matching, draw the image
    lat_grid_dup = np.tile(lat_grid, (NPP_3d_grid.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (NPP_3d_grid.shape[1], 1))
    print("Drawing images after grid matching...")
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = (
            f'Grided Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
        )
        fname = (
            f"./outputs/satellite_image_processed/NPP/{date}_chl_TimeItpGridMatch.png"
        )
        draw_img(lat_grid_dup, lon_grid_dup, NPP_3d_grid[idx, :], title, fname)
    print("Drawing of images after grid matching finished.")
    # exit()

    # 공간 보간 =================================================================
    lat_grid_dup = np.tile(lat_grid, (NPP_3d_grid.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (NPP_3d_grid.shape[1], 1))

    """ old code
    NPP_SpaceIntp_whole = []
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        NPP_SpaceIntp = interpolate_space(
            lat_grid, lon_grid, NPP_3d_grid[idx]
        )
        NPP_SpaceIntp_whole.append(NPP_SpaceIntp)
    """
    if not os.path.exists("./data/NPP_interp_finished.pkl"):
        print("Spacial Interpolation starts !!!")
        pool = Pool(20)  # 20으로 했을 때 9시간 소요

        results = pool.map(
            process_interpolate_space,
            [(lat_grid, lon_grid, NPP_3d_grid[idx]) for idx in range(len(dates_str))],
        )

        NPP_SpaceIntp_whole = np.array([result for result in results])

        # # 육지 부분 nan 마스킹  TODO: 이건 dataloader에서 처리하는게 좋을듯
        # for i in range(len(dates_str)):
        #     NPP_SpaceIntp = maskoceans(
        #         lon_grid_dup, lat_grid_dup, NPP_SpaceIntp_whole[i, ...], inlands=True
        #     ).data

        # save outputs
        joblib.dump(NPP_SpaceIntp_whole, f"./data/NPP_interp_finished.pkl")

        # save_crop_data_to_netcdf(
        #     target_file, output_fname, lat_grid_dup, lon_grid_dup, NPP_SpaceIntp
        # )
    else:
        NPP_SpaceIntp_whole = joblib.load("./data/NPP_interp_finished.pkl")

    # crop, outlier 제거, 시간보간, 공간보간한 이미지 저장
    print("Drawing images after Spatio-Interpolation...")
    for idx, date in enumerate(dates_str):
        target_date = pd.to_datetime(date)
        title = f'SpatioTime-Interpolated Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
        fname = f"./outputs/satellite_image_processed/NPP/{date}_chl_SpaceTimeItp.png"
        data = NPP_SpaceIntp_whole[idx]
        draw_img(lat_grid_dup, lon_grid_dup, data, title, fname)
    print("Drawing of images after Spatio-Interpolation finished.")
    print("Processing finished well!")

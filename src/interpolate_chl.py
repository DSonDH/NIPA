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


def load_data(file_path):
    """Load latitude, longitude, and chlorophyll-a data from a NetCDF file."""
    ds = Dataset(file_path)
    lat = ds.variables["lat"][:]
    lon = ds.variables["lon"][:]
    chla = ds.variables["merged_daily_Chl"][:]
    ds.close()
    return lat, lon, chla


def get_date_from_filename(filename):
    """Extract date from the filename."""
    base = os.path.basename(filename)
    date_str = base.split("_")[-1].split(".")[0]
    return datetime.strptime(date_str, "%Y%m%d")


def find_adjacent_dates(file_list, target_date):
    """Find the closest dates before and after the target date."""
    dates = sorted([get_date_from_filename(f) for f in file_list])
    prev_date, next_date = None, None

    for date in dates:
        if date < target_date:
            prev_date = date
        elif date > target_date and next_date is None:
            next_date = date
        if prev_date and next_date:
            break
    return prev_date, next_date


def crop_by_masking_remove_outliers(lat, lon, chla, lat_range, lon_range):
    """Crop the data to the specified latitude and longitude range.
    그냥 단순 x, y 인덱스로 자르는게 아님.
    왜나하면 위도(lon)의 같은 행에서도 값이 달라지고
    같은 경도(lat)의 같은 열에서도 값이 조금씩 달라지므로.
    """
    err = None

    lat_mask = (lat[:, 0] >= lat_range[0]) & (lat[:, 0] <= lat_range[1])
    lon_mask = (lon[0, :] >= lon_range[0]) & (lon[0, :] <= lon_range[1])

    lat_crop = lat[lat_mask, :][:, lon_mask]
    lon_crop = lon[lat_mask, :][:, lon_mask]
    chla_crop = chla[lat_mask, :][:, lon_mask]

    # remove outliers
    chla_crop[chla_crop > 20] = np.nan

    if np.isnan(chla_crop).sum() == chla_crop.size:
        # 모두 nan이 되었으므로 의미없는 샘플임.
        err = "CroppedAreaAllNaN"
        return lat_crop, lon_crop, chla_crop, err

    # remove speckle noise
    chla_no_speckle = speckle_removal(chla_crop)

    # 박스필터
    chla_boxFilterd = generic_filter(chla_no_speckle, nanmean_filter, size=5)

    return lat_crop, lon_crop, chla_boxFilterd, err


def interpolate_time(target_chla_crop, chla_items: list):
    """Interpolate missing data
    과거 2일 중 하루라도 있고, 미래 2일 중 하루라도있으면 걔네로 보간!
    """
    assert len(chla_items) == 5, "the item should be pred2, pred1, target, next1, next2"
    # FIXME: 로직 바꾸기 : 과거 2일 중 하루라도 있으면, 미래 2일 중 하루라도 있으면 보간
    # Find indices where target data is NaN
    nan_mask = np.isnan(target_chla_crop)  # FIXME: drop 3

    # Combine data from -2, -1, +1, +2 days
    combined_chla = np.array(
        [
            chla_items[0][nan_mask],
            chla_items[1][nan_mask],
            chla_items[2][nan_mask],
            chla_items[3][nan_mask],
        ]
    )

    # Handle all-NaN slices
    if np.all(np.isnan(combined_chla)):
        target_chla_crop[nan_mask] = np.nan
    else:
        # Check the % of available non-NaN values for each pixel
        valid_counts = np.count_nonzero(~np.isnan(combined_chla), axis=0)

        if np.any(valid_counts == 0):
            # If all values are NaN for certain pixels, leave them as NaN
            median_values = np.full(valid_counts.shape, np.nan)
            mean_values = np.full(valid_counts.shape, np.nan)
        else:
            # Calculate median and mean
            median_values = np.nanmedian(combined_chla, axis=0)
            mean_values = np.nanmean(combined_chla, axis=0)

        # If valid counts are 3 or more, use median, otherwise use mean
        target_chla_crop[nan_mask] = np.where(
            valid_counts >= 3, median_values, mean_values
        )

    return target_chla_crop


def interpolate_space(lat, lon, chla, flag: str, method: str = "linear"):
    """Perform spatial interpolation on the given CHLA data."""
    valid_mask = ~np.isnan(chla)
    valid_points = np.count_nonzero(valid_mask)
    total_points = chla.size

    if valid_points * 10 < total_points * 4:
        print("Data points are less than 40% !!!")
        return chla, flag, "FewDataPoints"

    # Extract valid coordinates and values
    valid_lat = lat[valid_mask]
    valid_lon = lon[valid_mask]
    valid_chla = chla[valid_mask]

    # Perform interpolation using griddata
    # FIXME: 보간을 조금더 보수적으로 ? local 영역끼리만 하도록하기
    interpolated_chla = griddata(
        points=(valid_lat, valid_lon), values=valid_chla, xi=(lat, lon), method=method
    )

    """ FIXME: 보간을 조금더 보수적으로 ? local 영역끼리만 하도록하기
        # Define the local area radius (in degrees)
        local_radius = 0.5

        # Create a meshgrid of lat/lon
        lat_grid, lon_grid = np.meshgrid(lat, lon, indexing='ij')

        # Initialize the interpolated CHLA array
        interpolated_chla = np.full(chla.shape, np.nan)

        # Perform local interpolation for each NaN point
        for i in range(lat.shape[0]):
            for j in range(lon.shape[1]):
                if np.isnan(chla[i, j]):
                    # Define the local area bounds
                    lat_min = lat[i, j] - local_radius
                    lat_max = lat[i, j] + local_radius
                    lon_min = lon[i, j] - local_radius
                    lon_max = lon[i, j] + local_radius

                    # Create a mask for the local area
                    local_mask = (
                        (lat_grid >= lat_min) & (lat_grid <= lat_max) &
                        (lon_grid >= lon_min) & (lon_grid <= lon_max) &
                        valid_mask
                    )

                    # Extract local valid points
                    local_lat = lat_grid[local_mask]
                    local_lon = lon_grid[local_mask]
                    local_chla = chla[local_mask]

                    if local_lat.size > 0:
                        # Perform interpolation using griddata for the local area
                        interpolated_chla[i, j] = griddata(
                            points=(local_lat, local_lon),
                            values=local_chla,
                            xi=(lat[i, j], lon[i, j]),
                            method=method
                        )

        # Replace the original NaN values with the interpolated values
        chla[np.isnan(chla)] = interpolated_chla[np.isnan(chla)]
    """

    flag += "Space"
    return interpolated_chla, flag, None


def save_crop_data_to_netcdf(target_file, output_file, lat_crop, lon_crop, chla_crop):
    """
    Save the crop latitude, longitude, and chlorophyll-a data to a new NetCDF file.

    Parameters:
        target_file (str): Path to the original target NetCDF file.
        output_file (str): Path to the output NetCDF file.
        lat_crop (numpy array): Crop latitude data (2D array).
        lon_crop (numpy array): Crop longitude data (2D array).
        chla_crop (numpy array): Crop chlorophyll-a data (2D array).
    """
    # Open the target file to copy global attributes and dimensions
    with Dataset(target_file, "r") as src:
        # Create a new NetCDF file to save the crop data
        with Dataset(output_file, "w", format="NETCDF4") as dst:
            # Copy global attributes from the source file
            for name in src.ncattrs():
                dst.setncattr(name, src.getncattr(name))

            # Define dimensions based on the crop data
            dst.createDimension("lat", lat_crop.shape[0])
            dst.createDimension("lon", lon_crop.shape[1])

            # Create variables for lat, lon, and chlorophyll-a as 2D arrays
            lat_var = dst.createVariable("lat", lat_crop.dtype, ("lat", "lon"))
            lon_var = dst.createVariable("lon", lon_crop.dtype, ("lat", "lon"))
            chla_var = dst.createVariable(
                "merged_daily_Chl", chla_crop.dtype, ("lat", "lon"), zlib=True
            )

            # Copy variable attributes from the source file for latitude, longitude, and chlorophyll-a
            if "lat" in src.variables:
                for name in src.variables["lat"].ncattrs():
                    lat_var.setncattr(name, src.variables["lat"].getncattr(name))
            if "lon" in src.variables:
                for name in src.variables["lon"].ncattrs():
                    lon_var.setncattr(name, src.variables["lon"].getncattr(name))
            if "merged_daily_Chl" in src.variables:
                for name in src.variables["merged_daily_Chl"].ncattrs():
                    chla_var.setncattr(
                        name, src.variables["merged_daily_Chl"].getncattr(name)
                    )

            # Assign the crop data to the new variables
            lat_var[:, :] = lat_crop
            lon_var[:, :] = lon_crop
            chla_var[:, :] = chla_crop


def nanmean_filter(values):
    valid_values = values[~np.isnan(values)]  # NaN이 아닌 값들만 선택
    if len(valid_values) > 0:
        return np.mean(valid_values)
    else:
        return np.nan  # 모든 값이 NaN일 경우 NaN 반환


def draw_img(lat, lon, chla, title: str = "", fname: str = "img.png") -> None:
    """png 이미지 저장"""
    plt.ioff()
    plt.figure(figsize=(10, 8))
    plt.title(title)
    map = Basemap(
        projection="merc",
        llcrnrlat=np.min(lat),
        urcrnrlat=np.max(lat),
        llcrnrlon=np.min(lon),
        urcrnrlon=np.max(lon),
        resolution="h",
    )
    map.drawcoastlines()
    map.drawcountries()
    map.fillcontinents(color="lightgray")

    # 위경도 표시
    parallels = np.arange(-80.0, 80.0, 5)
    map.drawparallels(parallels, labels=[1, 0, 0, 0], linewidth=0.1)
    meridians = np.arange(-180.0, 180.0, 5)
    map.drawmeridians(meridians, labels=[True, False, False, True], linewidth=0.1)

    x, y = map(lon, lat)

    norm = basemap_cmap_norm(vmax=20)  # FIXME: ???
    pcm = map.pcolormesh(x, y, chla, cmap="jet", norm=norm)
    basemap_colorbar(pcm, applyNorm=True, label="Chl-a $(mg/m^3)$")

    # pcm = map.pcolormesh(
    #     x, y, chla, shading="auto", cmap="jet", norm=LogNorm(vmin=0.01, vmax=20)
    # )
    # plt.colorbar(pcm, label="Chlorophyll-a Concentration (mg/m^3)")

    plt.tight_layout()
    plt.savefig(fname)
    plt.close()
    del map


def speckle_removal(chla):
    """
    스펙클 필터링 함수
    아래의 논문을 참조하여 스펙클 제거 함수 생성
    https://www.tandfonline.com/doi/full/10.1080/01431161.2018.1552818
    함수식: (std9/mean9)-(std8-mean8) > 0.1 => speckle이므로 제거
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        org_image = chla

        # 앞뒤 패딩추가
        chla = np.pad(chla, (1, 1), "constant", constant_values=-9999)
        chla = np.where(chla == -9999, np.nan, chla)

        # window 벡터 생성
        window = np.lib.stride_tricks.sliding_window_view(chla, (3, 3))

        assert np.isnan(window).sum() != window.size, "window에 nan밖에 없음"

        # mean9,std9,mean8,std8 생성
        mean9 = np.nanmean(window, axis=(2, 3))
        std9 = np.nanstd(window, axis=(2, 3))

        mean8 = (np.nansum(window, axis=(2, 3)) - org_image) / (
            np.sum(~np.isnan(window), axis=(2, 3)) - 1
        )
        dummy = (
            (np.nansum(window**2, axis=(2, 3)) - org_image**2)
            / (np.sum(~np.isnan(window), axis=(2, 3)) - 1)
        ) - mean8**2
        dummy = np.where(dummy < 0, np.nan, dummy)
        std8 = np.sqrt(dummy)

        # std9/mean9 - std8/mean8 > 0.1
        # 연산하다가 nan이 나오면 해당 element는 nan으로 처리
        filtered_image = np.where(
            (std9 / mean9) - (std8 / mean8) > 0.1, np.nan, org_image
        )

    return filtered_image


# 가까운 격자 구하기
def find_nearest_corr_vector(lats, lons, cnt_lat, cnt_lon):
    cnt_point = [cnt_lon, cnt_lat]
    points = np.stack((lons.flatten(), lats.flatten())).T  # 수치모델의 위경도 좌표들.
    # idxs=np.where(np.all(points<=cnt_point,axis=1))
    p_idx = np.sqrt(np.sum((points - cnt_point) ** 2, axis=1)).argmin()
    point_std = points[p_idx]
    s_idx = np.where(np.all(points == point_std, axis=1))[0][0]
    std_idx = [s_idx // lons.shape[1], s_idx % lons.shape[1]]
    return std_idx, np.array([point_std[1], point_std[0]])


def get_fname_another_day(target_date: datetime, delta: int, base_dir: str) -> str:
    prev2day = target_date + timedelta(days=delta)

    new_name = os.path.join(
        base_dir,
        prev2day.strftime("%Y"),
        prev2day.strftime("%m"),
        f'UST21_L3_Merged-Chla-1D_{prev2day.strftime("%Y%m%d")}.nc',
    )

    return new_name


# ==============================================================================
# ==============================================================================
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

    # # crop, outlier 제거한 이미지 저장
    # chla_whole = joblib.load("./data/dict_chla_merged.pkl")
    # lat_criteria = joblib.load("./data/lat_criteria.pkl").data[:]
    # lon_criteria = joblib.load("./data/lon_criteria.pkl").data[:]
    # for idx, date in enumerate(dates_str):
    #     target_date = pd.to_datetime(date)
    #     title = f'Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
    #     fname = f"./outputs/{date}_chl_original.png"
    #     chla = (
    #         chla_whole[date]
    #         if chla_whole[date] is not None
    #         else np.full_like(lat_criteria, np.nan)
    #     )
    #     draw_img(lat_criteria, lon_criteria, chla, title, fname)

    # 시간보간 =================================================================
    # FIXME: 희준씨가 제안한 선형보간 함수 (해무사업에서 내가 쓴적있다네?)로 interpolation해보기
    # 혹은 pandas interpolate함수 까보고 구현이 내가원한대로 된거면 냅두고.
    
    # FIXME: 전후5일 : 10일까지 linear 보간을 허용해보자.
    chla_whole = joblib.load("./data/dict_chla_merged.pkl")
    lat_criteria = joblib.load("./data/lat_criteria.pkl").data[:]
    lon_criteria = joblib.load("./data/lon_criteria.pkl").data[:]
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

    num_nonan_bf = df_chla.count().sum()
    print(
        f"% of existing values before Time-Intp.: {100 * num_nonan_bf / df_chla.size}"
    )

    # Perform temporal interpolation, 5년치 보간하는데 1년정도 걸림
    df_chla.interpolate(method="time", limit=5, limit_direction="both", inplace=True)

    num_nonan_aft = df_chla.count().sum()
    print(
        f"% of existing values after Time-Intp.: {100 * num_nonan_aft / df_chla.size}"
    )

    chla_3d_Tintp = df_chla.to_numpy().reshape(len(dates_str), *lat_criteria.shape)

    # # crop, outlier 제거, 시간보간한 이미지 저장
    # for idx, date in enumerate(dates_str):
    #     target_date = pd.to_datetime(date)
    #     title = f'Time-Interpolated Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
    #     fname = f"./outputs/{date}_chl_TimeItp.png"
    #     chla = chla_3d_Tintp[idx]
    #     draw_img(lat_criteria, lon_criteria, chla, title, fname)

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

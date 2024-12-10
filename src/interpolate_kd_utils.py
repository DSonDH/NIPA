import gc
import os
import time
import joblib
import numpy as np
import numpy.ma as ma
import pandas as pd
import matplotlib.pyplot as plt

from netCDF4 import Dataset as NetCDFFile
from datetime import datetime, timedelta
from scipy.interpolate import griddata
from mpl_toolkits.basemap import Basemap, maskoceans
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm
from scipy.ndimage import generic_filter
from pyproj import Proj, transform, crs
from utils_khj.step0_0_check_data_chl import basemap_cmap_norm, basemap_colorbar


def load_data(file_path):
    """Load latitude, longitude, and chlorophyll-a data from a NetCDF file."""
    enc = NetCDFFile(file_path, encoding="CP949")

    data = enc.variables["Kd_490"][:]
    lon = enc.variables["lon"][:].data
    lat = enc.variables["lat"][:].data
    enc.close()

    # 마스크된 부분 날리기
    data = np.where(data.mask, np.nan, data)
    data = np.where(data == -32767, np.nan, data)

    return lat, lon, data


# 1) 전체 영역
def draw_and_save_entire_area(
    date: str,
    lat: np.ndarray,
    lon: np.ndarray,
    data: np.ndarray,
    figure_save_dir: str = "./figure",
    img_name: str = "img.png",
):
    if os.path.exists(f"{figure_save_dir}/KD490/{img_name}"):
        return

    plt.figure(figsize=(20, 15))
    plt.title(f"GOCI KD490 ({date})")
    m = Basemap()
    m.drawcoastlines()
    m.drawcountries()
    m.fillcontinents(color="lightgray")
    m.drawmapboundary()

    parallels = np.arange(-80.0, 80.0, 20)
    m.drawparallels(parallels, labels=[1, 0, 0, 0], linewidth=0.1)
    meridians = np.arange(-180.0, 180.0, 40)
    m.drawmeridians(meridians, labels=[True, False, False, True], linewidth=0.1)

    lon_grid, lat_grid = np.meshgrid(lon, lat)
    x, y = m(lon_grid, lat_grid)

    norm = LogNorm(vmin=0.01, vmax=5)
    pcm = m.pcolormesh(x, y, data, cmap="jet", norm=norm)

    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cb = plt.colorbar(
        pcm, cax=cax, label="Kd490 $(m^(-1))$", ticks=[0.01, 0.1, 1, 5], format="%.0f"
    )

    plt.tight_layout()
    plt.savefig(f"{figure_save_dir}/KD490/{img_name}", bbox_inches="tight")
    plt.close()


def speckle_removal(kd490):
    """
    스펙클 필터링 함수
    chla: 2D ndarray

    아래의 논문을 참조하여 스펙클 제거 함수 생성
    https://www.tandfonline.com/doi/full/10.1080/01431161.2018.1552818
    함수식: (std9/mean9)-(std8-mean8) > 0.1 => speckle이므로 제거
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        # window size 설정
        window_size = (5, 5)  # (3, 3)  # FIXME
        sub_window_size = (1, 1)  # (1, 1) FIXME
        # 밑에서 org_image를 빼는거 말고, 얘도 3x3 window의 평균으로 계산하면
        # 영역에 대해서 speckle검사하는거 같은데... 아래 수식 고쳐보기

        pad_size = (window_size[0] // 2, window_size[1] // 2)
        pad_size_small = (sub_window_size[0] // 2, sub_window_size[1] // 2)
        threshold = 0.1  # 0.1 FIXME 이거 조절하면 낮은 값의 클로로필도 사라짐

        org_image = kd490.copy()

        # 앞뒤 패딩추가
        chla_small = np.pad(kd490, pad_size_small, "constant", constant_values=np.nan)
        chla_big = np.pad(
            chla_small,
            (pad_size[0] - pad_size_small[0], pad_size[1] - pad_size_small[1]),
            "constant",
            constant_values=np.nan,
        )

        # FIXME nan도 계산에 포함하려고 하는 코드
        chla_small[np.isnan(chla_small)] = -1.0
        chla_big[np.isnan(chla_big)] = -1.0
        # FIXME:TODO: 아래서 원본으로 덮어쓰면서 추가조건하에 nan을 추가하는것이므로,
        # nan 마스킹을 따로해줄 필요는 없음

        # window 벡터 생성
        sub_window = np.lib.stride_tricks.sliding_window_view(
            chla_small, sub_window_size
        )
        window = np.lib.stride_tricks.sliding_window_view(chla_big, window_size)

        assert np.isnan(sub_window).sum() != window.size, "window에 nan밖에 없음"
        assert np.isnan(window).sum() != window.size, "window에 nan밖에 없음"

        # mean9, std9, mean8, std8 생성
        mean_big = np.nanmean(window, axis=(2, 3))
        std_big = np.nanstd(window, axis=(2, 3))

        # big area에서 small area를 뺀영역에서의 통계값을 추출하여 speckle 판단
        mean_small = (
            np.nansum(window, axis=(2, 3)) - np.nansum(sub_window, axis=(2, 3))
        ) / (np.sum(~np.isnan(window), axis=(2, 3)) - 1)
        dummy = (
            (np.nansum(window**2, axis=(2, 3)) - np.nansum(sub_window**2, axis=(2, 3)))
            / (np.sum(~np.isnan(window), axis=(2, 3)) - 1)
        ) - mean_small**2
        dummy = np.where(dummy < 0, np.nan, dummy)
        std_small = np.sqrt(dummy)

        # mean8 = (np.nansum(window, axis=(2, 3)) - org_image) / (
        #     np.sum(~np.isnan(window), axis=(2, 3)) - 1
        # )
        # dummy = (
        #     (np.nansum(window**2, axis=(2, 3)) - org_image**2)
        #     / (np.sum(~np.isnan(window), axis=(2, 3)) - 1)
        # ) - mean8**2
        # dummy = np.where(dummy < 0, np.nan, dummy)
        # std8 = np.sqrt(dummy)

        # 연산하다가 nan이 나오면 해당 element는 nan으로 처리
        filtered_image = np.where(
            (std_big / mean_big) - (std_small / mean_small) > threshold,
            np.nan,
            org_image,
        )

    return filtered_image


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


def draw_img(lat, lon, chla, title: str = "", fname: str = "img.png") -> None:
    """png 이미지 저장"""
    lat2 = np.stack([lat] * len(lon), axis=1)
    lon2 = np.stack([lon] * len(lat), axis=0)

    plt.ioff()
    plt.figure(figsize=(10, 8))
    plt.title(title)
    map = Basemap(
        projection="merc",
        llcrnrlat=np.nanmin(lat2),
        urcrnrlat=np.nanmax(lat2),
        llcrnrlon=np.nanmin(lon2),
        urcrnrlon=np.nanmax(lon2),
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

    x, y = map(lon2, lat2)

    # norm = basemap_cmap_norm(vmax=20)
    # pcm = map.pcolormesh(x, y, chla, cmap="jet", norm=norm)
    # basemap_colorbar(pcm, applyNorm=True, label="KD490 $(mg/m^3)$")

    norm = LogNorm(vmin=0.01, vmax=15.1)
    pcm = map.pcolormesh(x, y, chla, cmap="jet", norm=norm)
    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cb = plt.colorbar(
        pcm,
        cax=cax,
        label="KD490 $(mg/m^3)$",
        ticks=[0.01, 0.1, 1, 5, 10, 15],
        format="%.1f",
    )

    plt.tight_layout()
    plt.savefig(fname)
    plt.close()
    del map


def crop_by_masking_remove_outliers(
    data_lat, data_lon, data, lat_range, lon_range, date=None
):
    """Crop the data to the specified latitude and longitude range.
    그냥 단순 x, y 인덱스로 자르는게 아님.
    왜나하면 위도(lon)의 같은 행에서도 값이 달라지고
    같은 경도(lat)의 같은 열에서도 값이 조금씩 달라지므로.
    """
    mask_lat = data_lat >= lat_range[0]
    mask_lat &= data_lat <= lat_range[1]
    mask_lon = data_lon >= lon_range[0]
    mask_lon &= data_lon <= lon_range[1]
    mask_2d = np.logical_and(mask_lat[:, None], mask_lon)

    mask_lat_indices = np.where(mask_lat)
    mask_lon_indices = np.where(mask_lon)
    mask_2d_indices = np.where(mask_2d)

    if mask_lat.sum() == 0 and mask_lon.sum() == 0:
        return None, None, None, "CroppedAreaAllNaN"

    # roi 만족하는 것들에서 rough crop을 계산하는게 정확한듯
    lat_mask = data_lat[mask_lat]
    lon_mask = data_lon[mask_lon]
    data_mask = data[mask_2d]

    # reshape to 2D
    # 원래 matrix에서 roi에 해당하지 않으면 모두 nan처리한 거임
    lat_crop_2d = np.full(data_lat.shape, np.nan)
    lon_crop_2d = np.full(data_lon.shape, np.nan)
    data_crop_2d = np.full(data.shape, np.nan)

    lat_crop_2d[mask_lat_indices] = lat_mask
    lon_crop_2d[mask_lon_indices] = lon_mask
    data_crop_2d[mask_2d_indices] = data_mask

    # 실제 roi 영역을 기준으로 rough crop
    # FIXME 격자가 커서 chla격자보다 작게 나올 수 있음 그래서 하나 더 추가해줌
    margin = 1

    idx_lat_top = np.where(~np.isnan(lat_crop_2d))[0][0] - margin
    idx_lat_btm = np.where(~np.isnan(lat_crop_2d))[0][-1] + margin
    idx_lon_r = np.where(~np.isnan(lon_crop_2d))[0][-1] + 2 * margin
    idx_lon_l = np.where(~np.isnan(lon_crop_2d))[0][0] - 2 * margin

    cut_range = [(idx_lat_top, idx_lat_btm), (idx_lon_l, idx_lon_r)]
    lat_crop_2d = lat_crop_2d[cut_range[0][0] : cut_range[0][1]]
    lon_crop_2d = lon_crop_2d[cut_range[1][0] : cut_range[1][1]]
    data_crop_2d = data_crop_2d[
        cut_range[0][0] : cut_range[0][1], cut_range[1][0] : cut_range[1][1]
    ]

    # save original cropped image (before removing outliers)
    target_date = pd.to_datetime(date)
    title = f'KD490 for {target_date.strftime("%Y-%m-%d")}'
    fname = f"./outputs/satellite_image_processed/KD490/{date}_KD490_original.png"
    draw_img(
        data_lat[cut_range[0][0] : cut_range[0][1]],
        data_lon[cut_range[1][0] : cut_range[1][1]],
        data_crop_2d,
        title,
        fname,
    )

    # remove outliers
    # data_crop_2d[data_crop_2d >= 15] = np.nan  # FIXME

    # IQR 기반 이상치 제거
    Q1, Q3 = np.nanpercentile(data_crop_2d, [25, 75])
    IQR = Q3 - Q1
    l_bound = Q1 - 1.5 * IQR
    u_bound = Q3 + 1.5 * IQR
    data_crop_2d[(data_crop_2d < l_bound) | (data_crop_2d > u_bound)] = np.nan

    # remove speckle noise
    kd490_no_speckle = speckle_removal(data_crop_2d)

    # 박스필터
    data_boxFilterd = generic_filter(kd490_no_speckle, nanmean_filter, size=3)  # FIXME:

    # save output of step1
    title = f'KD490 for {target_date.strftime("%Y-%m-%d")}'
    fname = f"./outputs/satellite_image_processed/KD490/{date}_KD490_step1.png"
    draw_img(
        data_lat[cut_range[0][0] : cut_range[0][1]],
        data_lon[cut_range[1][0] : cut_range[1][1]],
        data_boxFilterd,
        title,
        fname,
    )
    return lat_crop_2d, lon_crop_2d, data_boxFilterd, None


def interpolate_space(lat, lon, chla):
    """
    Perform spatial interpolation on the given CHLA data.
    lat: 1d ndarray (grid에 맞춰진 latitudes)
    lon: 1d ndarray (grid에 맞춰진 longitudes)
    chla: 2d ndarray (lat x lon)
    """
    assert lat.ndim == 1, "lat should be 1D array!"
    assert lon.ndim == 1, "lon should be 1D array!"
    assert chla.shape == (lat.size, lon.size), "Shape mismatch!"

    # valid_mask = ~np.isnan(chla)
    # valid_lat = lat[valid_mask]
    # valid_lon = lon[valid_mask]
    # valid_chla = chla[valid_mask]
    # interpolated_chla = griddata(
    #     points=(valid_lat, valid_lon), values=valid_chla, xi=(lat, lon), method=method
    # )

    local_radius = 10  # FIXME:

    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")

    # Perform local interpolation for each NaN point : 약 60초 소요
    nan_indices = np.argwhere(np.isnan(chla))
    chla_new = chla.copy()
    for idx_lat, idx_lon in nan_indices:
        if np.isnan(chla[idx_lat, idx_lon]):

            # matrix boundary에 따른 범위 설정
            lat_min = max(0, idx_lat - local_radius)
            lat_max = min(lat.size - 1, idx_lat + local_radius)
            lon_min = max(0, idx_lon - local_radius)
            lon_max = min(lon.size - 1, idx_lon + local_radius)

            local_mask = (
                (lat_grid >= lat[lat_min])
                & (lat_grid <= lat[lat_max])
                & (lon_grid >= lon[lon_min])
                & (lon_grid <= lon[lon_max])
            )
            local_chla = chla[local_mask]

            if np.isnan(local_chla).sum() == local_chla.size:
                continue

            chla_new[idx_lat, idx_lon] = np.nanmean(local_chla)

    # 설계노트: 이걸 판단하는거는 torch dataloader에서 해도 늦지 않음.
    # 여기서 설레발 쳐봤자 나중에 고도화 할 때 또 엎어야할지도 모름.
    # flag = True
    # if np.count_nonzero(~np.isnan(chla)) * 10 < chla.size * 4:
    #     print("Data points are less than 40% !!!")
    #     flag = False

    return chla_new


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


def is_equivalent_time_interval(
    interval: pd.core.indexes.datetimes.DatetimeIndex,
    timeInterval: pd._libs.tslibs.timedeltas.Timedelta,
) -> bool:
    assert isinstance(
        interval, pd.core.indexes.datetimes.DatetimeIndex
    ), "only pd.core.indexes.datetimes.DatetimeIndex is allowed!"

    analysis = interval.to_series().diff().unique()

    if len(analysis) == 2 and analysis[0] == pd.NaT and analysis[1] == timeInterval:
        return True
    return True


if __name__ == "__main__":
    ...

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import gzip
import shutil
import tempfile

from netCDF4 import Dataset
from datetime import datetime, timedelta
from mpl_toolkits.basemap import Basemap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm

from scipy.ndimage import generic_filter
from pyhdf import SD


def load_data(file_path):
    """Load latitude, longitude, and chlorophyll-a data from a NetCDF file."""
    try:
        # gz 파일을 임시 디렉토리에 해제
        if file_path.endswith(".gz"):
            temp_dir = "/".join(file_path.split("/")[:-1])
            unzipped_path = os.path.join(temp_dir, os.path.basename(file_path[:-3]))
            with gzip.open(file_path, "rb") as f_in, open(unzipped_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
                file_path = unzipped_path

        sd = SD.SD(file_path)
        # print(sd.info())
        sds = sd.select("npp")

        # 기초생산력 데이터 (1080,2160)
        data = sds[:, :].astype(np.float32)
        data = np.where(data == -9999.0, np.nan, data)

        # 위경도 생성
        lat = np.arange(90, -90, -1 / 6)
        lon = np.arange(-180, 180, 1 / 6)

        # print(np.nanmin(data))
        # print(np.nanmax(data))
    except:
        return None, None, None
    assert data.shape[0] == len(lat), "During loading, lat shape mismatch!"
    assert data.shape[1] == len(lon), "During loading, lon shape mismatch!"

    return lat, lon, data


def draw_and_save_entire_area(
    date: str,
    lat: np.ndarray,
    lon: np.ndarray,
    data: np.ndarray,
    figure_save_dir: str = "./figure",
    img_name: str = "img.png",
):
    # if os.path.exists(f"{figure_save_dir}/NPP/{img_name}"):
    #     return

    plt.figure(figsize=(20, 15))
    title = f"MODIS Standard VGPM NPP ({date})"
    plt.title(title)
    m = Basemap()
    # m = Basemap(projection='merc',lat_0=(urcrnrlat+llcrnrlat)/2, lon_0=(llcrnrlon+urcrnrlon)/2, resolution = 'h',
    # urcrnrlat=urcrnrlat, llcrnrlat=llcrnrlat, llcrnrlon=llcrnrlon, urcrnrlon=urcrnrlon)
    m.drawcoastlines()
    m.drawcountries()
    # m.fillcontinents(color='lightgray')
    m.drawmapboundary()

    # 위경도 표시
    parallels = np.arange(-80.0, 80.0, 20)
    m.drawparallels(parallels, labels=[1, 0, 0, 0], linewidth=0.1)
    meridians = np.arange(-180.0, 180.0, 40)
    m.drawmeridians(meridians, labels=[True, False, False, True], linewidth=0.1)

    if lon.ndim == 2 and lat.ndim == 2:
        lon = lon[0, :]
        lat = lat[:, 0]

    lons, lats = np.meshgrid(lon, lat)
    x, y = m(lons, lats)
    pcm = m.pcolormesh(x, y, data, vmax=1000, cmap="jet")

    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(pcm, cax=cax, label="NPP $(mgC/m^2/day)$")
    plt.tight_layout()

    plt.savefig(f"{figure_save_dir}/NPP/{img_name}", bbox_inches="tight")
    plt.close()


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


def draw_img(lat, lon, NPP, title: str = "", fname: str = "img.png") -> None:
    """png 이미지 저장"""
    vmin = 0
    vmax = 3000

    plt.ioff()
    plt.figure(figsize=(10, 8))
    plt.title(title)
    map = Basemap(
        projection="merc",
        llcrnrlat=np.nanmin(lat),
        urcrnrlat=np.nanmax(lat),
        llcrnrlon=np.nanmin(lon),
        urcrnrlon=np.nanmax(lon),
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

    # norm = basemap_cmap_norm(vmax=20)
    # pcm = map.pcolormesh(x, y, NPP, cmap="jet", norm=norm)
    # basemap_colorbar(pcm, applyNorm=True, label="NPP $(mgC/m^2/day)$")

    # norm = LogNorm(vmin=0.01, vmax=20.1)  # FIXME
    pcm = map.pcolormesh(x, y, NPP, cmap="jet", vmin=vmin, vmax=vmax)

    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cb = plt.colorbar(
        pcm,
        cax=cax,
        label="NPP $(mgC/m^2/day)$",
        ticks=np.linspace(vmin, vmax, 6),
    )

    plt.tight_layout()
    plt.savefig(fname)
    plt.close()
    del map


def speckle_removal(data):
    """
    스펙클 필터링 함수
    아래의 논문을 참조하여 스펙클 제거 함수 생성
    https://www.tandfonline.com/doi/full/10.1080/01431161.2018.1552818
    함수식: (std9/mean9)-(std8-mean8) > 0.1 => speckle이므로 제거
    """
    org_image = data
    # 앞뒤 패딩추가
    data = np.pad(data, (1, 1), "constant", constant_values=-9999)
    data = np.where(data == -9999, np.nan, data)
    # window 벡터 생성
    window = np.lib.stride_tricks.sliding_window_view(data, (3, 3))
    # mean9,std9,mean8,std8 생성
    mean9 = np.nanmean(window, axis=(2, 3))
    std9 = np.nanstd(window, axis=(2, 3))
    mean8 = (np.nansum(window, axis=(2, 3)) - org_image) / (
        np.sum(~np.isnan(window), axis=(2, 3)) - 1
    )
    std8 = np.sqrt(
        (
            (np.nansum(window**2, axis=(2, 3)) - org_image**2)
            / (np.sum(~np.isnan(window), axis=(2, 3)) - 1)
        )
        - mean8**2
    )
    # std9/mean9 - std8/mean8 > 0.1
    filtered_image = np.where((std9 / mean9) - (std8 / mean8) > 0.1, np.nan, org_image)

    return filtered_image


def crop_by_masking_remove_outliers(
    data_lat, data_lon, data, lat_range, lon_range, date=None
):
    """Crop the data to the specified latitude and longitude range.
    그냥 단순 x, y 인덱스로 자르는게 아님.
    왜나하면 위도(lon)의 같은 행에서도 값이 달라지고
    같은 경도(lat)의 같은 열에서도 값이 조금씩 달라지므로.

    data: 2D ndarray (NPP concentrations), 1080 x 2160
    data_lat: 2D ndarray (latitudes), 1080 x 2160
    data_lon: 2D ndarray (longitudes), 1080 x 2160
    """
    assert (
        data_lat.ndim == data_lon.ndim
    ), "data_lat and data_lon must have the same number of dimensions!"

    mask_lat = data_lat >= lat_range[0]
    mask_lat &= data_lat <= lat_range[1]
    mask_lon = data_lon >= lon_range[0]
    mask_lon &= data_lon <= lon_range[1]
    mask_2d = mask_lat & mask_lon

    mask_indices = np.where(mask_2d)

    if mask_lat.sum() == 0 and mask_lon.sum() == 0:
        return None, None, None, "CroppedAreaAllNaN"

    # roi 만족하는 것들에서 rough crop을 계산하는게 정확한듯
    lat_mask = data_lat[mask_2d]
    lon_mask = data_lon[mask_2d]
    data_mask = data[mask_2d]

    # reshape to 2D
    # 원래 matrix에서 roi에 해당하지 않으면 모두 nan처리한 거임
    lat_crop_2d = np.full(data_lat.shape, np.nan)
    lon_crop_2d = np.full(data_lon.shape, np.nan)
    data_crop_2d = np.full(data.shape, np.nan)

    lat_crop_2d[mask_indices] = lat_mask
    lon_crop_2d[mask_indices] = lon_mask
    data_crop_2d[mask_indices] = data_mask

    # 실제 roi 영역을 기준으로 rough crop
    idx_lat_top = np.where((~np.isnan(lat_crop_2d)).any(axis=1))[0][0]
    idx_lat_btm = np.where((~np.isnan(lat_crop_2d)).any(axis=1))[0][-1]
    idx_lon_r = np.where((~np.isnan(lon_crop_2d)).any(axis=0))[0][-1]
    idx_lon_l = np.where((~np.isnan(lon_crop_2d)).any(axis=0))[0][0]

    # FIXME:
    cut_range = [(idx_lat_top, idx_lat_btm), (idx_lon_l, idx_lon_r)]
    lat_crop_2d = lat_crop_2d[cut_range[0][0] : cut_range[0][1]]
    lon_crop_2d = lon_crop_2d[cut_range[1][0] : cut_range[1][1]]
    data_crop_2d = data_crop_2d[
        cut_range[0][0] : cut_range[0][1], cut_range[1][0] : cut_range[1][1]
    ]

    # save original cropped image (before removing outliers)
    target_date = pd.to_datetime(date)
    title = f'MODIS Standard VGPM for {target_date.strftime("%Y-%m-%d")}'
    fname = f"./outputs/satellite_image_processed/NPP/{date}_NPP_original.png"
    if not os.path.exists("./outputs/satellite_image_processed/NPP"):
        os.makedirs("./outputs/satellite_image_processed/NPP")

    draw_img(
        data_lat[cut_range[0][0] : cut_range[0][1], cut_range[1][0] : cut_range[1][1]],
        data_lon[cut_range[0][0] : cut_range[0][1], cut_range[1][0] : cut_range[1][1]],
        data_crop_2d,
        title,
        fname,
    )

    # remove outliers
    # data_crop_2d[data_crop_2d >= 15] = np.nan  # FIXME

    # remove speckle noise
    NPP_no_speckle = speckle_removal(data_crop_2d)

    # IQR 기반 이상치 제거
    Q1, Q3 = np.nanpercentile(NPP_no_speckle, [25, 75])
    IQR = Q3 - Q1
    l_bound = Q1 - 1.5 * IQR
    u_bound = Q3 + 1.5 * IQR
    NPP_no_speckle[(NPP_no_speckle < l_bound) | (NPP_no_speckle > u_bound)] = np.nan

    # 박스필터
    # data_boxFilterd = generic_filter(NPP_no_speckle, nanmean_filter, size=3)  # FIXME:

    # save output of step1
    title = f'NPP for {target_date.strftime("%Y-%m-%d")}'
    fname = f"./outputs/satellite_image_processed/NPP/{date}_NPP_step1.png"
    draw_img(
        data_lat[cut_range[0][0] : cut_range[0][1], cut_range[1][0] : cut_range[1][1]],
        data_lon[cut_range[0][0] : cut_range[0][1], cut_range[1][0] : cut_range[1][1]],
        NPP_no_speckle,
        title,
        fname,
    )

    return lat_crop_2d, lon_crop_2d, NPP_no_speckle, None


def interpolate_space(lat, lon, NPP, local_radius=30, method="linear"):
    """
    Perform spatial interpolation on the given NPP data.
    lat: 1d ndarray (grid에 맞춰진 latitudes)
    lon: 1d ndarray (grid에 맞춰진 longitudes)
    NPP: 2d ndarray (lat x lon)
    local_radius: int (local interpolation radius in grid points), default is 10
    method: str (interpolation method, default is 'linear')
    """
    assert lat.ndim == 1, "lat should be 1D array!"
    assert lon.ndim == 1, "lon should be 1D array!"
    assert NPP.shape == (lat.size, lon.size), "Shape mismatch!"

    # valid_mask = ~np.isnan(NPP)
    # valid_lat = lat[valid_mask]
    # valid_lon = lon[valid_mask]
    # valid_NPP = NPP[valid_mask]
    # interpolated_NPP = griddata(
    #     points=(valid_lat, valid_lon), values=valid_NPP, xi=(lat, lon), method=method
    # )
    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")

    # Perform local interpolation for each NaN point : 약 60초 소요
    nan_indices = np.argwhere(np.isnan(NPP))
    NPP_new = NPP.copy()
    for idx_lat, idx_lon in nan_indices:
        if np.isnan(NPP[idx_lat, idx_lon]):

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
            local_NPP = NPP[local_mask]

            if np.isnan(local_NPP).sum() == local_NPP.size:
                continue
            # 좀더 우아하게 할려면, 거리에 따른 가중치를 줄 수도 있을듯. 하고싶으면 하시오.
            NPP_new[idx_lat, idx_lon] = np.nanmean(local_NPP)

    # 설계노트: 이걸 판단하는거는 torch dataloader에서 해도 늦지 않음.
    # 여기서 설레발 쳐봤자 나중에 고도화 할 때 또 엎어야할지도 모름.
    # flag = True
    # if np.count_nonzero(~np.isnan(NPP)) * 10 < NPP.size * 4:
    #     print("Data points are less than 40% !!!")
    #     flag = False

    return NPP_new


def save_crop_data_to_netcdf(target_file, output_file, lat_crop, lon_crop, NPP_crop):
    """
    Save the crop latitude, longitude, and data to a new NetCDF file.

    Parameters:
        target_file (str): Path to the original target NetCDF file.
        output_file (str): Path to the output NetCDF file.
        lat_crop (numpy array): Crop latitude data (2D array).
        lon_crop (numpy array): Crop longitude data (2D array).
        NPP_crop (numpy array): Crop data (2D array).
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

            # Create variables for lat, lon, and data as 2D arrays
            lat_var = dst.createVariable("lat", lat_crop.dtype, ("lat", "lon"))
            lon_var = dst.createVariable("lon", lon_crop.dtype, ("lat", "lon"))
            NPP_var = dst.createVariable(
                "merged_NPP", NPP_crop.dtype, ("lat", "lon"), zlib=True
            )

            # Copy variable attributes from the source file for latitude, longitude, and chlorophyll-a
            if "lat" in src.variables:
                for name in src.variables["lat"].ncattrs():
                    lat_var.setncattr(name, src.variables["lat"].getncattr(name))
            if "lon" in src.variables:
                for name in src.variables["lon"].ncattrs():
                    lon_var.setncattr(name, src.variables["lon"].getncattr(name))
            if "merged_NPP" in src.variables:
                for name in src.variables["merged_NPP"].ncattrs():
                    NPP_var.setncattr(name, src.variables["merged_NPP"].getncattr(name))

            # Assign the crop data to the new variables
            lat_var[:, :] = lat_crop
            lon_var[:, :] = lon_crop
            NPP_var[:, :] = NPP_crop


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
        f'UST21_L3_Merged-NPP-1D_{prev2day.strftime("%Y%m%d")}.nc',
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

import numpy as np
import os
from netCDF4 import Dataset
from datetime import datetime, timedelta
import glob
import pandas as pd
from scipy.interpolate import griddata
import time
from mpl_toolkits.basemap import maskoceans
import gc

# 결과 시각화 (원하는 경우)
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
from matplotlib.colors import LogNorm
from scipy.ndimage import generic_filter
from pyproj import Proj, transform, crs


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


def load_data(file_path):
    """Load latitude, longitude, and chlorophyll-a data from a NetCDF file."""
    # FIXME: 19년 1월 31일 nc파일 읽으려고하니깐 에러남.
    # 자료 새로받아야하는지 확인해보기
    # [Errno -101] NetCDF: HDF error: 'E:/chlp\\2019\\01\\UST21_L3_Merged-Chla-1D_20190131.nc'
    ds = Dataset(file_path)

    # test = Dataset(r"E:/chlp\\2019\\09\\UST21_L3_Merged-Chla-1D_20190905.nc")
    # test1 = test.variables["merged_daily_Chl"][:].data

    # start_date = datetime(1970, 1, 1)
    # dt = np.array(
    #     [
    #         start_date + timedelta(seconds=int(h)) + timedelta(hours=9)
    #         for h in test.variables["time"][:].data
    #     ]
    # )
    # int(test.variables["time"][:].data)  # / (3600 * 24 * 365) + 1970

    # test2 = Dataset(r"E:/chlp\\2023\\09\\UST21_L3_Merged-Chla-1D_20230905.nc")
    # test2.variables["time"][:].data
    # test2 = test2.variables["merged_daily_Chl"][:].data
    # int(test.variables["time"][:].data) # / (3600 * 24 * 365) + 1970

    lat = ds.variables["lat"][:]
    lon = ds.variables["lon"][:]
    chla = ds.variables["merged_daily_Chl"][:]
    ds.close()
    return lat, lon, chla


def crop_data(lat, lon, chla, lat_range, lon_range):
    """Crop the data to the specified latitude and longitude range."""
    lat_mask = (lat[:, 0] >= lat_range[0]) & (lat[:, 0] <= lat_range[1])
    lon_mask = (lon[0, :] >= lon_range[0]) & (lon[0, :] <= lon_range[1])

    lat_cropped = lat[lat_mask, :][:, lon_mask]
    lon_cropped = lon[lat_mask, :][:, lon_mask]
    chla_cropped = chla[lat_mask, :][:, lon_mask]

    return lat_cropped, lon_cropped, chla_cropped


def interpolate_missing_date(
    lat_cropped,
    lon_cropped,
    target_chla_cropped,
    prev2_chla_cropped,
    prev1_chla_cropped,
    next1_chla_cropped,
    next2_chla_cropped,
):
    """Interpolate missing data using the previous two days and the next two days data."""
    # Find indices where target data is NaN
    nan_mask = np.isnan(target_chla_cropped)

    # Combine data from -2, -1, +1, +2 days
    combined_chla = np.array(
        [
            prev2_chla_cropped[nan_mask],
            prev1_chla_cropped[nan_mask],
            next1_chla_cropped[nan_mask],
            next2_chla_cropped[nan_mask],
        ]
    )

    # Handle all-NaN slices
    if np.all(np.isnan(combined_chla)):
        target_chla_cropped[nan_mask] = np.nan
    else:
        # Check the number of available non-NaN values for each pixel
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
        target_chla_cropped[nan_mask] = np.where(
            valid_counts >= 3, median_values, mean_values
        )

    return target_chla_cropped


def spatial_interpolate(lat, lon, chla, method="linear"):
    """Perform spatial interpolation on the given CHLA data."""
    valid_mask = ~np.isnan(chla)
    valid_points = np.count_nonzero(valid_mask)
    total_points = chla.size

    if valid_points < total_points * 0.4:
        print("Not enough valid data points for interpolation.")
        return None

    # Extract valid coordinates and values
    valid_lat = lat[valid_mask]
    valid_lon = lon[valid_mask]
    valid_chla = chla[valid_mask]

    # Perform interpolation using griddata
    interpolated_chla = griddata(
        points=(valid_lat, valid_lon), values=valid_chla, xi=(lat, lon), method=method
    )

    return interpolated_chla


def save_cropped_data_to_netcdf(
    target_file, output_file, lat_cropped, lon_cropped, chla_cropped
):
    """
    Save the cropped latitude, longitude, and chlorophyll-a data to a new NetCDF file.

    Parameters:
        target_file (str): Path to the original target NetCDF file.
        output_file (str): Path to the output NetCDF file.
        lat_cropped (numpy array): Cropped latitude data (2D array).
        lon_cropped (numpy array): Cropped longitude data (2D array).
        chla_cropped (numpy array): Cropped chlorophyll-a data (2D array).
    """
    # Open the target file to copy global attributes and dimensions
    with Dataset(target_file, "r") as src:
        # Create a new NetCDF file to save the cropped data
        with Dataset(output_file, "w", format="NETCDF4") as dst:
            # Copy global attributes from the source file
            for name in src.ncattrs():
                dst.setncattr(name, src.getncattr(name))

            # Define dimensions based on the cropped data
            dst.createDimension("lat", lat_cropped.shape[0])
            dst.createDimension("lon", lon_cropped.shape[1])

            # Create variables for lat, lon, and chlorophyll-a as 2D arrays
            lat_var = dst.createVariable("lat", lat_cropped.dtype, ("lat", "lon"))
            lon_var = dst.createVariable("lon", lon_cropped.dtype, ("lat", "lon"))
            chla_var = dst.createVariable(
                "merged_daily_Chl", chla_cropped.dtype, ("lat", "lon"), zlib=True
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

            # Assign the cropped data to the new variables
            lat_var[:, :] = lat_cropped
            lon_var[:, :] = lon_cropped
            chla_var[:, :] = chla_cropped


def nanmean_filter(values):
    valid_values = values[~np.isnan(values)]  # NaN이 아닌 값들만 선택
    if len(valid_values) > 0:
        return np.mean(valid_values)
    else:
        return np.nan  # 모든 값이 NaN일 경우 NaN 반환


def blur_with_nan_mean(arr):
    return generic_filter(arr, nanmean_filter, size=5)


def draw_img(lat_cropped, lon_cropped, target_chla_cropped, target_date) -> None:
    """원본 png 이미지 저장"""

    plt.figure(figsize=(10, 8))
    map = Basemap(
        projection="merc",  # FIXME: 이거 좌표바꾸는거랑 다른가?
        llcrnrlat=np.min(lat_cropped),
        urcrnrlat=np.max(lat_cropped),
        llcrnrlon=np.min(lon_cropped),
        urcrnrlon=np.max(lon_cropped),
        resolution="h",
    )
    x, y = map(lon_cropped, lat_cropped)
    cmap = map.pcolormesh(
        x,
        y,
        target_chla_cropped,
        shading="auto",
        cmap="jet",
        norm=LogNorm(vmin=0.01, vmax=20),
    )
    map.drawcoastlines()
    map.drawcountries()
    map.fillcontinents(color="lightgray", lake_color="aqua")
    plt.colorbar(cmap, label="Chlorophyll-a Concentration (mg/m^3)")
    plt.title(
        f'Original Chlorophyll-a Concentration for {target_date.strftime("%Y-%m-%d")}'
    )

    # 경로가 없으면 생성
    org_png_dir = "output/cropped_org_chl_png"
    org_png_name = f"cropped_org_chl_{dates}.png"
    if not os.path.exists(org_png_dir):
        os.makedirs(org_png_dir)
    org_png_path = org_png_dir + org_png_name
    plt.tight_layout()
    plt.savefig(org_png_path)

    plt.clf()
    plt.close("all")
    del map
    gc.collect()


def draw_interpolated_img(
    lat_cropped, lon_cropped, values, date, values_dummy=None
) -> None:
    """보간 데이터 png 이미지 저장"""
    plt.figure(figsize=(10, 8))
    map = Basemap(
        projection="cyl",  # FIXME:
        llcrnrlat=np.min(lat_cropped),
        urcrnrlat=np.max(lat_cropped),
        llcrnrlon=np.min(lon_cropped),
        urcrnrlon=np.max(lon_cropped),
        resolution="h",
    )
    x, y = map(lon_cropped, lat_cropped)
    try:
        cmap = map.pcolormesh(
            x,
            y,
            values,
            shading="auto",
            cmap="jet",
            norm=LogNorm(vmin=0.01, vmax=20),
        )
    except ValueError:
        cmap = map.pcolormesh(
            x,
            y,
            values_dummy,
            shading="auto",
            cmap="jet",
            norm=LogNorm(vmin=0.01, vmax=20),
        )
    map.drawcoastlines()
    map.drawcountries()
    map.fillcontinents(color="lightgray", lake_color="aqua")
    plt.colorbar(cmap, label="Chlorophyll-a Concentration (mg/m^3)")
    plt.title(
        f'Interpolated Chlorophyll-a Concentration for {date.strftime("%Y-%m-%d")}'
    )
    itp_png_dir = "output/cropped_itp_b_chl_png"
    itp_png_name = f"cropped_itp_b_chl_{dates}.png"
    if not os.path.exists(itp_png_dir):
        os.makedirs(itp_png_dir)
    itp_png_path = itp_png_dir + itp_png_name
    plt.tight_layout()
    plt.savefig(itp_png_path)

    plt.clf()
    plt.close("all")
    del map
    gc.collect()


# ==============================================================================
# ==============================================================================

# Set the base directory and date range
base_dir = "E:/chlp"
date_range = pd.date_range(start="20190101", end="20231231")
date_str = date_range.strftime("%Y%m%d").tolist()
kernel = np.ones((5, 5)) / 25  # 5x5 box filter

lat_range = (33.8, 34.8)  # FIXME:
lon_range = (125.5, 127.5)  # FIXME:

for dates in date_str:
    start_time = time.time()
    target_file = (
        rf"{base_dir}\{dates[:4]}\{dates[4:6]}\UST21_L3_Merged-Chla-1D_{dates}.nc"
    )

    if not os.path.exists(target_file):
        print(f"File {target_file} not found. Skipping to the next date.")
        continue

    # Extract the target file's date
    target_date = get_date_from_filename(target_file)

    # Define previous and next 2 day directories
    prev2day = target_date - timedelta(days=2)
    prev1day = target_date - timedelta(days=1)
    next1day = target_date + timedelta(days=1)
    next2day = target_date + timedelta(days=2)

    prev2_file = os.path.join(
        base_dir,
        prev2day.strftime("%Y"),
        prev2day.strftime("%m"),
        f'UST21_L3_Merged-Chla-1D_{prev2day.strftime("%Y%m%d")}.nc',
    )
    prev1_file = os.path.join(
        base_dir,
        prev1day.strftime("%Y"),
        prev1day.strftime("%m"),
        f'UST21_L3_Merged-Chla-1D_{prev1day.strftime("%Y%m%d")}.nc',
    )
    next1_file = os.path.join(
        base_dir,
        next1day.strftime("%Y"),
        next1day.strftime("%m"),
        f'UST21_L3_Merged-Chla-1D_{next1day.strftime("%Y%m%d")}.nc',
    )
    next2_file = os.path.join(
        base_dir,
        next2day.strftime("%Y"),
        next2day.strftime("%m"),
        f'UST21_L3_Merged-Chla-1D_{next2day.strftime("%Y%m%d")}.nc',
    )

    # Crop data before temporal interpolation
    lat, lon, target_chla = load_data(target_file)
    

    # FIXME: crop하기 전에 lat, lon, target_chla를 바꾸라는건가?
    # FIXME: 희준씨의 좌표변환 및 crop 코드 참고
    lat_cropped, lon_cropped, target_chla_cropped = crop_data(
        lat, lon, target_chla, lat_range, lon_range
    )

    # crop한 이미지 저장
    draw_img(lat_cropped, lon_cropped, target_chla_cropped, target_date)

    # 시간 보간
    # FIXME: 시간보간할 충분한 데이터가 있는지 기준 추가하기
    if (
        os.path.exists(prev2_file)
        and os.path.exists(prev1_file)
        and os.path.exists(next1_file)
        and os.path.exists(next2_file)
    ):
        _, _, prev2_chla = load_data(prev2_file)
        _, _, prev1_chla = load_data(prev1_file)
        _, _, next1_chla = load_data(next1_file)
        _, _, next2_chla = load_data(next2_file)

        # Crop the data
        _, _, prev2_chla_cropped = crop_data(lat, lon, prev2_chla, lat_range, lon_range)
        _, _, prev1_chla_cropped = crop_data(lat, lon, prev1_chla, lat_range, lon_range)
        _, _, next1_chla_cropped = crop_data(lat, lon, next1_chla, lat_range, lon_range)
        _, _, next2_chla_cropped = crop_data(lat, lon, next2_chla, lat_range, lon_range)

        # 박스필터
        target_chla_cropped = blur_with_nan_mean(target_chla_cropped)
        prev2_chla_cropped = blur_with_nan_mean(prev2_chla_cropped)
        prev1_chla_cropped = blur_with_nan_mean(prev1_chla_cropped)
        next1_chla_cropped = blur_with_nan_mean(next1_chla_cropped)
        next2_chla_cropped = blur_with_nan_mean(next2_chla_cropped)

        # Perform temporal interpolation
        chla_TimeIntp = interpolate_missing_date(
            lat_cropped,
            lon_cropped,
            target_chla_cropped,
            prev2_chla_cropped,
            prev1_chla_cropped,
            next1_chla_cropped,
            next2_chla_cropped,
        )
    else:
        lat_cropped, lon_cropped, chla_TimeIntp = crop_data(
            lat, lon, target_chla, lat_range, lon_range
        )
        print("Not enough data to interpolate missing values.")

        # 박스필터
        # interpolated_chla = blur_with_nan_mean(interpolated_chla)

    date_time = time.time()

    # FIXME: 충분한 공간데이터의 기준을 추가해야할듯?
    # 공간 데이터 충분할 시, 공간 보간 수행
    if chla_TimeIntp is not None:
        print("interpolated_chla is available")
        chla_SpaceIntp = spatial_interpolate(lat_cropped, lon_cropped, chla_TimeIntp)
        if chla_SpaceIntp is None:
            continue
    else:
        print("interpolated_chla is not available")

    # 육지 부분을 nan 마스킹
    chla_SpaceIntp = maskoceans(
        lon_cropped, lat_cropped, chla_SpaceIntp, inlands=True
    ).data

    space_time = time.time()

    # Print time taken for temporal and spatial interpolation
    date_sec = date_time - start_time
    space_sec = space_time - date_time
    print(
        f"Temporal Interpolation: {date_sec:.2f} sec, Spatial Interpolation: {space_sec:.2f} sec"
    )

    """Interpolated Image Creation"""
    output_dir = "output/cropped_itp_chl_nc"
    output_filename = f"cropped_itp_chl_{dates}.nc"

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    output_fn = output_dir + output_filename

    save_cropped_data_to_netcdf(
        target_file, output_fn, lat_cropped, lon_cropped, chla_SpaceIntp
    )

    draw_interpolated_img(
        lat_cropped,
        lon_cropped,
        chla_SpaceIntp,
        target_date,
        values_dummy=chla_TimeIntp,
    )

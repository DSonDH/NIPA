import h5py
import numpy as np
import pandas as pd
from pyhdf import SD
from scipy.interpolate import griddata
from datetime import datetime
from netCDF4 import Dataset as NetCDFFile
from pyproj import Proj, crs, transform
from scipy.io import loadmat, savemat
from os import listdir

import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
from utils.visualization import basemap_namhae
from utils.data_loader import create_dt_range

if __name__ == "__main__":

    font_size = 24
    plt.rcParams["font.family"] = "Times New Roman"
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams.update({"font.size": font_size})
    matplotlib.rcParams["figure.facecolor"] = "white"

    # 경로
    variable = "NPP"
    data_dir = "/home/heejun/share/data/modis_npp"
    figure_save_path = f"../figure/org_data/{variable}"

    # 1. 파일 구조 확인
    def read_npp(year, i_day):
        fn = f"vgpm.{year}{str(i_day).zfill(3)}.hdf"
        sd = SD.SD(f"{data_dir}/{year}/{fn}")
        print(sd.info())

        # Read data from a data field.
        DATAFIELD_NAME = "npp"
        sds = sd.select(DATAFIELD_NAME)

        # 기초생산력 데이터 (1080,2160)
        data = sds[:, :].astype(np.float32)
        data = np.where(data == -9999.0, np.nan, data)

        # 위경도 생성
        lat = np.arange(90, -90, -1 / 12)
        lon = np.arange(-180, 180, 1 / 12)

        print(np.nanmin(data))
        print(np.nanmax(data))
        return lat, lon, data

    year = 2021
    i_day = 1  # cnt_dt=datetime(2021,1,1)
    lat, lon, data = read_npp(year, i_day)
    print(data.shape)
    print("min:", np.nanmin(data))
    print("max:", np.nanmax(data))

    # 위경도 거리구하는 함수
    def haversine(lat1, lon1, lat2, lon2):
        R = 6371
        lat1, lon1, lat2, lon2 = map(np.deg2rad, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(a))
        total_km = R * c
        return total_km

    print("위도:", lat[1] - lat[0])
    print("경도:", lon[1] - lon[0])
    print(haversine(lat[0], lon[0], lat[1], lon[0]), "km")

    # orginal data 그리기
    # 1) 전체 영역
    def draw_entire_area(cnt_dt, lat, lon, var):
        urcrnrlat, llcrnrlat, llcrnrlon, urcrnrlon = (
            lat.max(),
            lat.min(),
            lon.min(),
            lon.max(),
        )

        plt.figure(figsize=(20, 15))
        figure_fn = f'{variable}_{cnt_dt.strftime("%Y%m%d")}'
        title = f'MODIS Standard VGPM {variable} ({cnt_dt.strftime("%Y%m%d")})'
        plt.title(title)
        m = Basemap()
        # m = Basemap(projection='merc',lat_0=(urcrnrlat+llcrnrlat)/2, lon_0=(llcrnrlon+urcrnrlon)/2, resolution = 'h',
        #                 urcrnrlat=urcrnrlat, llcrnrlat=llcrnrlat, llcrnrlon=llcrnrlon, urcrnrlon=urcrnrlon)
        m.drawcoastlines()
        m.drawcountries()
        # m.fillcontinents(color='lightgray')
        m.drawmapboundary()

        # 위경도 표시
        parallels = np.arange(-80.0, 80.0, 20)
        m.drawparallels(parallels, labels=[1, 0, 0, 0], linewidth=0.1)
        meridians = np.arange(-180.0, 180.0, 40)
        m.drawmeridians(meridians, labels=[True, False, False, True], linewidth=0.1)

        lons, lats = np.meshgrid(lon, lat)
        x, y = m(lons, lats)
        pcm = m.pcolormesh(x, y, var, vmax=1000, cmap="jet")

        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(pcm, cax=cax, label="NPP $(mgC/m^2/day)$")
        plt.tight_layout()
        plt.savefig(f"{figure_save_path}/entire_area/{figure_fn}", bbox_inches="tight")

    # 2) target 영역
    year = 2021
    dt_range = create_dt_range(year)
    days = np.arange(1, len(dt_range) + 1)[::8]
    for i_day in days:
        cnt_dt = dt_range[i_day - 1]
        figure_fn = f'{variable}_{cnt_dt.strftime("%Y%m%d")}.png'

        # nc파일 읽기
        lat, lon, data = read_npp(year, i_day)

        # 전체 영역 데이터 그리기
        if cnt_dt.day == 1:
            draw_entire_area(cnt_dt, lat, lon, data)

        # target area에 해당하는 그리드 인덱스 찾기
        def find_target_grid(lat, lon, var):
            tgt_lats = np.where((lat >= 33.945034 - 0.5) & (lat <= 35.10608 + 0.5))[0]
            tgt_lons = np.where((lon >= 126.83982 - 0.5) & (lon <= 128.82256 + 0.5))[0]
            lat = lat[tgt_lats[0] : tgt_lats[-1]]
            lon = lon[tgt_lons[0] : tgt_lons[-1]]
            var = var[tgt_lats[0] : tgt_lats[-1], tgt_lons[0] : tgt_lons[-1]]
            idxs = [tgt_lats[0], tgt_lats[-1], tgt_lons[0], tgt_lons[-1]]
            return idxs, lat, lon, var

        idxs, lat, lon, data = find_target_grid(lat, lon, data)
        print(data.shape)

        fig = plt.figure(figsize=(15, 15), facecolor="white")
        title = f'MODIS Standard VGPM {variable} ({cnt_dt.strftime("%Y%m%d")})'
        plt.title(title)
        m = basemap_namhae()
        lons, lats = np.meshgrid(lon, lat)
        x, y = m(lons, lats)
        pcm = m.pcolormesh(x, y, data, vmin=0, vmax=3000, cmap="jet")

        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(pcm, cax=cax, label="NPP $(mgC/m^2/day)$")
        plt.tight_layout()
        plt.savefig(f"{figure_save_path}/target_area/{figure_fn}", bbox_inches="tight")
        plt.close("all")

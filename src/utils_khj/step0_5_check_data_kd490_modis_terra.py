import h5py
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from netCDF4 import Dataset as NetCDFFile
from pyproj import Proj, crs, transform
from scipy.io import loadmat, savemat
from pyhdf import SD
from scipy.interpolate import griddata
from os import listdir
import os
import matplotlib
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
    sensor = "Terra_MODIS"  # VIIRS,MODIS,OLCI
    variable = "Kd_490"

    figure_save_path = f"../figure/org_data/{sensor}/{variable}"
    data_dir = f"/home/parksh/share/chl/data/{sensor}/{variable}"

    os.makedirs(f"{figure_save_path}/target_area", exist_ok=True)
    os.makedirs(f"{figure_save_path}/entire_area", exist_ok=True)

    # 1. 파일 구조 확인
    def read_kd(cnt_dt, check_vars=False):
        data_dir = f"/home/parksh/share/chl/data/{sensor}/{variable}"
        data_fn = f'TERRA_MODIS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.KD.Kd_490.4km.nc'
        print(data_fn)

        fn_path = f"{data_dir}/{cnt_dt.year}/{data_fn}"
        enc = NetCDFFile(fn_path, encoding="CP949")

        # 변수 목록 확인
        if check_vars:
            for ei in enc.variables:
                print(enc.variables[ei])

        # 변수 읽기
        data = enc.variables["Kd_490"][:]
        lon = enc.variables["lon"][:].data
        lat = enc.variables["lat"][:].data
        enc.close()

        # 마스크된 부분 날리기
        data = np.where(data.mask, np.nan, data)
        data = np.where(data == -32767, np.nan, data)
        return lat, lon, data

    cnt_dt = datetime(2021, 4, 5)
    lat, lon, data = read_kd(cnt_dt, check_vars=True)
    print(data.shape)

    # 2. 공간해상도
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
        plt.title(cnt_dt.date())
        figure_fn = f'{variable}_{cnt_dt.strftime("%Y%m%d")}'
        m = Basemap()
        # m = Basemap(projection='merc',lat_0=(urcrnrlat+llcrnrlat)/2, lon_0=(llcrnrlon+urcrnrlon)/2, resolution = 'h',
        #                 urcrnrlat=urcrnrlat, llcrnrlat=llcrnrlat, llcrnrlon=llcrnrlon, urcrnrlon=urcrnrlon)
        m.drawcoastlines()
        m.drawcountries()
        m.fillcontinents(color="lightgray")
        m.drawmapboundary()

        # 위경도 표시
        parallels = np.arange(-80.0, 80.0, 20)
        m.drawparallels(parallels, labels=[1, 0, 0, 0], linewidth=0.1)
        meridians = np.arange(-180.0, 180.0, 40)
        m.drawmeridians(meridians, labels=[True, False, False, True], linewidth=0.1)

        lons, lats = np.meshgrid(lon, lat)
        x, y = m(lons, lats)

        # 로그 스케일로 데이터 정규화
        norm = LogNorm(vmin=0.01, vmax=5)
        pcm = m.pcolormesh(x, y, data, cmap="jet", norm=norm)

        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        cb = plt.colorbar(
            pcm, cax=cax, label="Kd490 $(m^-1)$", ticks=[0.01, 0.1, 1, 5], format="%.0f"
        )

        plt.savefig(f"{figure_save_path}/entire_area/{figure_fn}", bbox_inches="tight")

    # 2) target 영역
    dt_range = create_dt_range(2021)
    for cnt_dt in dt_range:
        figure_fn = f'{variable}_{cnt_dt.strftime("%Y%m%d")}.png'
        if figure_fn in listdir(f"{figure_save_path}/target_area/"):
            continue

        # # 데이터 유무 확인
        # data_fn=f'AQUA_MODIS.{cnt_dt.strftime("%Y%m%d")}.L3m.DAY.KD.Kd_490.4km.nc'
        # if data_fn not in listdir(f'{data_dir}/{cnt_dt.year}'):
        #     print(f'{data_fn} not exist')
        #     continue

        # nc파일 읽기
        lat, lon, data = read_kd(cnt_dt)

        # 전체 영역 데이터 그리기
        if cnt_dt.day == 1:
            draw_entire_area(cnt_dt, lat, lon, data)

        # target area에 해당하는 그리드 인덱스 찾기
        def find_target_grid(lat, lon, var):
            tgt_lats = np.where((lat >= 33.945034 - 1) & (lat <= 35.10608 + 1))[0]
            tgt_lons = np.where((lon >= 126.83982 - 1) & (lon <= 128.82256 + 1))[0]
            lat = lat[tgt_lats[0] : tgt_lats[-1]]
            lon = lon[tgt_lons[0] : tgt_lons[-1]]
            var = var[tgt_lats[0] : tgt_lats[-1], tgt_lons[0] : tgt_lons[-1]]
            idxs = [tgt_lats[0], tgt_lats[-1], tgt_lons[0], tgt_lons[-1]]
            return idxs, lat, lon, var

        idxs, lat, lon, data = find_target_grid(lat, lon, data)
        print(data.shape)

        fig = plt.figure(figsize=(15, 15), facecolor="white")
        plt.title(cnt_dt.date())
        m = basemap_namhae()
        lons, lats = np.meshgrid(lon, lat)
        x, y = m(lons, lats)

        # 로그 스케일로 데이터 정규화
        norm = LogNorm(vmin=0.01, vmax=5)
        pcm = m.pcolormesh(x, y, data, cmap="jet", norm=norm)

        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        cb = plt.colorbar(
            pcm, cax=cax, label="Kd490 $(m^-1)$", ticks=[0.01, 0.1, 1, 5], format="%.1f"
        )

        plt.tight_layout()
        plt.savefig(f"{figure_save_path}/target_area/{figure_fn}", bbox_inches="tight")

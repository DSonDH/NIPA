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

import matplotlib
from mpl_toolkits.basemap import Basemap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from utils.visualization import basemap_namhae
from utils.data_loader import create_dt_range

font_size = 24
plt.rcParams["font.family"] = "Times New Roman"
# plt.rcParams['font.family'] = 'NanumGothic'
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams.update({"font.size": font_size})
matplotlib.rcParams["figure.facecolor"] = "white"

if __name__ == "__main__":

    # SST 자료 불러오기
    data_dir = "/home/parksh/share/chl/data/SST"

    figure_save_path = "../figure/org_data/sst"

    # 절대온도 -> 상대온도
    def kelvin_to_celsius(sst):
        return sst - 273.15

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
        figure_fn = f'sst_{cnt_dt.strftime("%Y%m%d")}'
        m = Basemap(
            projection="merc",
            lat_0=(urcrnrlat + llcrnrlat) / 2,
            lon_0=(llcrnrlon + urcrnrlon) / 2,
            resolution="h",
            urcrnrlat=urcrnrlat,
            llcrnrlat=llcrnrlat,
            llcrnrlon=llcrnrlon,
            urcrnrlon=urcrnrlon,
        )
        m.drawcoastlines()
        m.drawcountries()
        m.fillcontinents(color="lightgray")
        m.drawmapboundary()

        # 위경도 표시
        parallels = np.arange(20.0, 50.0, 2)
        m.drawparallels(parallels, labels=[1, 0, 0, 0], linewidth=0.1)
        meridians = np.arange(110.0, 150.0, 2)
        m.drawmeridians(meridians, labels=[True, False, False, True], linewidth=0.1)

        lons, lats = np.meshgrid(lon, lat)
        x, y = m(lons, lats)
        pcm = m.pcolormesh(x, y, var, vmin=0, vmax=40, cmap="jet")

        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(pcm, cax=cax, label="SST (°C)")
        plt.tight_layout()
        plt.savefig(f"{figure_save_path}/entire_area/{figure_fn}", bbox_inches="tight")

    # 2) target 영역
    dt_range = create_dt_range(2021)
    for cnt_dt in dt_range:
        if cnt_dt in [datetime(2021, 2, 20), datetime(2021, 2, 21)]:
            print(f"{cnt_dt} not exist!")
            continue
        figure_fn = f'sst_{cnt_dt.strftime("%Y%m%d")}.png'
        if figure_fn in listdir(f"{figure_save_path}/target_area/"):
            continue

        # cnt_dt=datetime(2021,12,30)
        data_fn = f'{cnt_dt.strftime("%Y%m%d")}090000-JPL-L4_GHRSST-SST.nc4'
        print(data_fn)
        enc = NetCDFFile(f"{data_dir}/{data_fn}", encoding="CP949")
        # for ei in enc.variables:
        #     print(enc.variables[ei])
        # 변수 읽기
        sst = enc.variables["analysed_sst"][:]
        lon = enc.variables["lon"][:].data
        lat = enc.variables["lat"][:].data
        time = enc.variables["time"][:].data

        # 마스크된 부분 날리기
        sst = np.where(sst.mask, np.nan, sst)
        sst = np.where(sst == -32768, np.nan, sst)
        sst = kelvin_to_celsius(sst)  # 상대온도로 변환
        sst = sst[0]
        enc.close()

        # 전체 영역 데이터 그리기
        if cnt_dt.day == 1:
            draw_entire_area(cnt_dt, lat, lon, sst)

        # target area에 해당하는 그리드 인덱스 찾기
        def find_target_grid(lat, lon, var):
            tgt_lats = np.where((lat >= 33.945034) & (lat <= 35.10608))[0]
            tgt_lons = np.where((lon >= 126.83982) & (lon <= 128.82256))[0]
            lat = lat[tgt_lats[0] : tgt_lats[-1]]
            lon = lon[tgt_lons[0] : tgt_lons[-1]]
            var = var[tgt_lats[0] : tgt_lats[-1], tgt_lons[0] : tgt_lons[-1]]
            idxs = [tgt_lats[0], tgt_lats[-1], tgt_lons[0], tgt_lons[-1]]
            return idxs, lat, lon, var

        idxs, lat, lon, sst = find_target_grid(lat, lon, sst)
        print(sst.shape)

        fig = plt.figure(figsize=(15, 15), facecolor="white")
        m = basemap_namhae()
        lons, lats = np.meshgrid(lon, lat)
        x, y = m(lons, lats)
        pcm = m.pcolormesh(x, y, sst, vmin=0, vmax=40, cmap="jet")

        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.colorbar(pcm, cax=cax, label="SST (°C)")
        plt.tight_layout()
        plt.savefig(f"{figure_save_path}/target_area/{figure_fn}", bbox_inches="tight")

    # # (임시) entire_area 영역
    # for year in np.arange(2012,2022):
    #     for month in np.arange(1,13):
    #         cnt_dt=datetime(year,month,1)
    #         print(cnt_dt)
    #         figure_fn=f'sst_{cnt_dt.strftime("%Y%m%d")}.png'

    #         data_fn=f'{cnt_dt.strftime("%Y%m%d")}090000-JPL-L4_GHRSST-SST.nc4'
    #         print(data_fn)
    #         enc=NetCDFFile(f'{data_dir}/{year}/{str(month).zfill(2)}/{data_fn}',encoding='CP949')
    #         # for ei in enc.variables:
    #         #     print(enc.variables[ei])
    #         # 변수 읽기
    #         sst=enc.variables['analysed_sst'][:]
    #         lon=enc.variables['lon'][:].data
    #         lat=enc.variables['lat'][:].data
    #         time=enc.variables['time'][:].data

    #         # 마스크된 부분 날리기
    #         sst=np.where(sst.mask,np.nan,sst)
    #         sst=np.where(sst==-32768,np.nan,sst)
    #         sst=kelvin_to_celsius(sst)   # 상대온도로 변환
    #         sst=sst[0]
    #         enc.close()

    #         # 전체 영역 데이터 그리기
    #         draw_entire_area(cnt_dt,lat,lon,sst)
    #         plt.close('all')

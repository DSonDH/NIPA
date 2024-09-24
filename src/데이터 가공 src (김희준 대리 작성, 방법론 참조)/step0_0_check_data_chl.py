import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from omegaconf import OmegaConf
import matplotlib.pyplot as plt
import os

from mpl_toolkits.basemap import Basemap
from netCDF4 import Dataset as NetCDFFile
from utils.visualization import figure_basemap, basemap_cmap_norm, basemap_colorbar
from utils.data_loader import read_chl


variable = "chl"
figure_save_dir = f"../figure/org_data/{variable}"
data_dir = "/home/heejun/share/data/goci_chl"

os.makedirs(f"{figure_save_dir}/entire_area", exist_ok=True)
os.makedirs(f"{figure_save_dir}/target_area", exist_ok=True)


def read_chl(cnt_dt, data_dir=data_dir, check_vars=False):
    year = cnt_dt.year
    month = cnt_dt.month
    data_fn = f'UST21_L3_Merged-Chla-1D_{cnt_dt.strftime("%Y%m%d")}.nc'
    print(data_fn)
    fn_path = f"{data_dir}/{year}/{str(month).zfill(2)}/{data_fn}"
    enc = NetCDFFile(fn_path, encoding="CP949")
    if check_vars:
        # 변수 목록 확인
        for ei in enc.variables:
            print(enc.variables[ei])
    # 변수 읽기
    chl_a = enc.variables["merged_daily_Chl"][:].data
    lon = enc.variables["lon"][:].data
    lat = enc.variables["lat"][:].data

    return lon, lat, chl_a


# 1) 전체 영역
def draw_entire_area(cnt_dt, lat, lon, var):
    urcrnrlat, llcrnrlat, llcrnrlon, urcrnrlon = (
        lat.max() - 2,
        lat.min(),
        lon.min() - 2,
        lon.max() + 2,
    )

    plt.figure(figsize=(20, 15))
    title = f'GOCI Chl-a ({(cnt_dt).strftime("%Y%m%d")})'
    plt.title(title)
    # m = Basemap()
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
    parallels = np.arange(-80.0, 80.0, 5)
    m.drawparallels(parallels, labels=[1, 0, 0, 0], linewidth=0.1)
    meridians = np.arange(-180.0, 180.0, 5)
    m.drawmeridians(meridians, labels=[True, False, False, True], linewidth=0.1)

    x, y = m(lon, lat)

    norm = basemap_cmap_norm(vmax=10)
    pcm = m.pcolormesh(x, y, var, cmap="jet", norm=norm)
    basemap_colorbar(pcm, applyNorm=True, label="Chl-a $(mg/m^3)$")
    plt.tight_layout()


year = 2021
print(year)
all_chl = []
# for month in range(1,13):
for month in [10]:
    start_dt = datetime(year, month, 1, 0, 0)
    end_dt = start_dt + relativedelta(months=1)
    dt_range = pd.date_range(start_dt, end_dt, freq="D")[:-1]

    for cnt_dt in dt_range:
        try:
            lon, lat, chl_a = read_chl(cnt_dt)
        except:
            continue
        # 전체 영역 데이터 그리기
        if cnt_dt.day == 1:
            fn = f'{variable}_{(cnt_dt).strftime("%Y%m%d")}'
            draw_entire_area(cnt_dt, lat, lon, chl_a)
            plt.savefig(f"{figure_save_dir}/entire_area/{fn}", bbox_inches="tight")

        # 타겟영역 자르기
        lon = lon[3740:4120, 4020:4720]
        lat = lat[3740:4120, 4020:4720]
        chl_a = chl_a[3740:4120, 4020:4720]

        fn = f'{variable}_{(cnt_dt).strftime("%Y%m%d")}'
        title = f'GOCI Chl-a ({(cnt_dt).strftime("%Y%m%d")})'
        figure_basemap(lat, lon, chl_a, title=title)
        plt.savefig(f"{figure_save_dir}/target_area/{fn}", bbox_inches="tight")

        del lon, lat, chl_a

# 경고메세지 끄기
import warnings

warnings.filterwarnings(action="ignore")
# import h5py
import numpy as np
import pandas as pd

# from haversine import haversine
from os.path import join
from os import listdir
from netCDF4 import Dataset as NetCDFFile
from pyproj import Proj, transform
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
from matplotlib import font_manager, offsetbox
import matplotlib.ticker as ticker
import matplotlib.dates as mdates
from matplotlib.patches import Polygon
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.colors as colors
from matplotlib.colors import ListedColormap, LogNorm
import matplotlib.cm as cm

# 지도에 그려보기
font_size = 24
matplotlib.rcParams.update({"font.size": font_size})
# plt.rcParams["font.family"] = 'Times New Roman'
# plt.rcParams['font.family'] = 'NanumGothic'
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.facecolor"] = "white"

# color bar 만들기
month_colors = [
    "#80B1D3",
    "#8DD3C7",
    "#CCEBC5",
    "#B3DE69",
    "#FFED6F",
    "#FFFFB3",
    "#FDB462",
    "#FB8072",
    "#FCCDE5",
    "#D9D9D9",
    "#BEBADA",
    "#BC80BD",
]
month_cmap = ListedColormap(month_colors)


# basemap 지도생성
def basemap_nipa(lat_ticks=True, lon_ticks=True):
    # 기본 map 생성
    lat_0, lon_0, urcrnrlat, llcrnrlat, llcrnrlon, urcrnrlon = (
        34.525,  # FIXME:
        127.831,
        34.8,
        33.8,
        125.5,
        127.5,
    )
    m = Basemap(
        projection="merc",
        lat_0=lat_0,
        lon_0=lon_0,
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
    if lat_ticks:
        parallels = np.arange(20.0, 50.0, 0.5)
        m.drawparallels(parallels, labels=[1, 0, 0, 0], linewidth=0.1)
    if lon_ticks:
        meridians = np.arange(110.0, 150.0, 0.5)
        m.drawmeridians(meridians, labels=[True, False, False, True], linewidth=0.1)
    return m


# basemap 지도생성
def basemap_namhae(lat_ticks=True, lon_ticks=True):
    # 기본 map 생성
    lat_0, lon_0, urcrnrlat, llcrnrlat, llcrnrlon, urcrnrlon = (
        34.525,
        127.831,
        35.106,
        33.945,
        126.839,
        128.822,
    )
    m = Basemap(
        projection="merc",
        lat_0=lat_0,
        lon_0=lon_0,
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
    if lat_ticks:
        parallels = np.arange(20.0, 50.0, 0.5)
        m.drawparallels(parallels, labels=[1, 0, 0, 0], linewidth=0.1)
    if lon_ticks:
        meridians = np.arange(110.0, 150.0, 0.5)
        m.drawmeridians(meridians, labels=[True, False, False, True], linewidth=0.1)
    return m


# colorbar 생성
def basemap_colorbar(pcm, applyNorm, label, **kwargs):
    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cb = plt.colorbar(pcm, cax=cax, label=label)
    if applyNorm:
        cb.set_ticks([1, 3, 5, 10])


# cmap norm
def basemap_cmap_norm(vmax=10):
    def _forward(x):
        return x ** (1 / 2.5)

    def _inverse(x):
        return x**2.5

    norm = colors.FuncNorm((_forward, _inverse), vmin=0, vmax=vmax)
    return norm


def figure_basemap(
    lat,
    lon,
    var,
    title="",
    cmap="jet",
    vmax=10,
    font_size=24,
    applyNorm=True,
    label="Chl-a $(mg/m^3)$",
    level=False,
    figure_save_dir="./figure",
    img_name="img.png",
):
    matplotlib.rcParams.update({"font.size": font_size})
    fig = plt.figure(figsize=(15, 15), facecolor="white")

    plt.title(title)
    m = basemap_nipa()
    # m = basemap_namhae()
    # lons, lats = np.meshgrid(lon,lat)
    x, y = m(lon, lat)
    if level == True:
        cmap = matplotlib.cm.get_cmap(cmap, lut=40)
    if applyNorm:
        norm = basemap_cmap_norm(vmax)
        pcm = m.pcolormesh(x, y, var, cmap=cmap, norm=norm)
    else:
        pcm = m.pcolormesh(x, y, var, cmap=cmap, vmin=0, vmax=vmax)
    basemap_colorbar(pcm, applyNorm, label)
    plt.tight_layout()
    plt.savefig(f"{figure_save_dir}/target_area/{img_name}", bbox_inches="tight")
    plt.close()


def figure_result(df, lat_name, lon_name, var_name, title="", cmap="jet"):
    lon = df[lon_name].to_numpy().reshape(380, 700)
    lat = df[lat_name].to_numpy().reshape(380, 700)
    var = df[var_name].to_numpy().reshape(380, 700)

    fig = plt.figure(figsize=(15, 15), facecolor="white")
    plt.title(title)
    m = basemap_namhae()
    # lon, lat = np.meshgrid(lon,lat)
    x, y = m(lon, lat)
    norm = basemap_cmap_norm()
    pcm = m.pcolormesh(x, y, var, vmin=0, vmax=5, cmap=cmap, norm=norm)
    basemap_colorbar(pcm)
    plt.tight_layout()


def figure_result_compare(
    df, lat_name, lon_name, ans_name, pred_name, title="", target="chl"
):
    if target == "chl":
        vmax = 5
        cmap = "rainbow"
    elif target == "bloom":
        vmax = 1
        cmap = "coolwarm"

    lon = df[lon_name].to_numpy().reshape(380, 700)
    lat = df[lat_name].to_numpy().reshape(380, 700)
    ans = df[ans_name].to_numpy().reshape(380, 700)
    pred = df[pred_name].to_numpy().reshape(380, 700)
    # 지도에 그려보기
    font_size = 20
    matplotlib.rcParams.update({"font.size": font_size})

    fig = plt.figure(figsize=(20, 8), facecolor="white")
    plt.suptitle(title)
    subtitle = ["original", "prediction"]
    vars = [ans, pred]
    for i in range(2):
        fig.add_subplot(1, 2, i + 1)
        plt.title(subtitle[i])
        m = basemap_namhae()
        x, y = m(lon, lat)
        norm = basemap_cmap_norm()
        pcm = m.pcolormesh(x, y, vars[i], vmin=0, vmax=vmax, cmap=cmap, norm=norm)
        basemap_colorbar(pcm)
    plt.tight_layout()


def figure_result_bloom(df, lat_name, lon_name, var_names, title=""):
    # figure 설정값
    font_size = 20
    matplotlib.rcParams.update({"font.size": font_size})
    subtitle = ["chl original", "chl prediction", "bloom original", "bloom prediction"]
    vmax = [10, 10, 1, 1]
    coolwarm = matplotlib.cm.get_cmap("coolwarm", 2)
    cmaps = ["rainbow", "rainbow", coolwarm, coolwarm]
    # 위경도
    lon = df[lon_name].to_numpy().reshape(380, 700)
    lat = df[lat_name].to_numpy().reshape(380, 700)
    # 지도에 그려보기
    fig = plt.figure(figsize=(20, 15), facecolor="white")
    plt.suptitle(title)
    for i in range(len(var_names)):
        var = df[var_names[i]].to_numpy().reshape(380, 700)
        fig.add_subplot(2, 2, i + 1)
        plt.title(subtitle[i])
        m = basemap_namhae()
        x, y = m(lon, lat)
        # norm = basemap_cmap_norm()
        if i in [0, 1]:
            norm = basemap_cmap_norm(vmax[i])
            pcm = m.pcolormesh(x, y, var, cmap=cmaps[i], norm=norm)
            basemap_colorbar(pcm, applyNorm=True, label="Chl-a $(mg/m^3)$")
        elif i in [2, 3]:
            pcm = m.pcolormesh(x, y, var, vmin=0, vmax=2, cmap=cmaps[i])
            ax = plt.gca()
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.05)
            plt.clim(-0.5, 2 - 0.5)
            cb = plt.colorbar(pcm, cax=cax, ticks=[0, 1], label="Bloom or not")
    plt.tight_layout()


# 히스토그램
def figure_histogram(bins, counts, xlabel="", ylabel="", font_size=14):
    matplotlib.rcParams.update({"font.size": font_size})
    plt.figure(figsize=(10, 6))
    plt.grid(True, color="lightgray", zorder=1)
    plt.hist(
        bins[:-1],
        bins,
        weights=counts / sum(counts) * 100,
        edgecolor="black",
        linewidth=0.8,
        zorder=2,
        color="lightgray",
    )
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()


# # bloom 라벨링 그리기
# def figure_bloom_label(lat,lon,var,title='',cmap='jet',vmax=10,font_size=24,applyNorm=True,label='Chl-a $(mg/m^3)$'):
#     matplotlib.rcParams.update({'font.size': font_size})
#     fig = plt.figure(figsize=(15,15),facecolor='white')
#     plt.title(title)
#     m = basemap_namhae()
#     # lons, lats = np.meshgrid(lon,lat)
#     x,y = m(lon, lat)
#     coolwarm = matplotlib.cm.get_cmap('coolwarm', 2)
#     pcm = m.pcolormesh(x,y,var,vmin=0,vmax=2,cmap=coolwarm)
#     ax = plt.gca()
#     divider = make_axes_locatable(ax)
#     cax = divider.append_axes("right", size="5%", pad=0.05)
#     plt.clim(-0.5, 2-0.5)
#     cb=plt.colorbar(pcm,cax=cax,ticks=[0,1],label='Bloom or not')
#     plt.tight_layout()


def figure_bloom_label(lat, lon, chl, bloom, title=""):
    # figure 설정값
    font_size = 20
    matplotlib.rcParams.update({"font.size": font_size})
    # 지도에 그려보기

    fig = plt.figure(figsize=(20, 7), facecolor="white")
    plt.suptitle(title)
    # chl
    fig.add_subplot(1, 2, 1)
    plt.title("chl-a")
    m = basemap_namhae(lat_ticks=True, lon_ticks=True)
    x, y = m(lon, lat)
    norm = basemap_cmap_norm(vmax=10)
    pcm = m.pcolormesh(x, y, chl, cmap="jet", norm=norm)
    basemap_colorbar(pcm, applyNorm=True, label="Chl-a $(mg/m^3)$")
    # bloom
    fig.add_subplot(1, 2, 2)
    plt.title("bloom")
    m = basemap_namhae(lat_ticks=False, lon_ticks=True)
    x, y = m(lon, lat)
    coolwarm = matplotlib.cm.get_cmap("coolwarm", 2)
    pcm = m.pcolormesh(x, y, bloom, vmin=0, vmax=2, cmap=coolwarm)
    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.clim(-0.5, 2 - 0.5)
    cb = plt.colorbar(pcm, cax=cax, ticks=[0, 1], label="Bloom or not")
    plt.tight_layout()


# 다른 위성자료
def figure_par(lat, lon, data, title=""):
    fig = plt.figure(figsize=(15, 15), facecolor="white")
    plt.title(title)
    m = basemap_namhae()
    if len(lon.shape) >= 2:
        lons = lon
        lats = lat
    else:
        lons, lats = np.meshgrid(lon, lat)
    x, y = m(lons, lats)
    pcm = m.pcolormesh(x, y, data, vmin=0, vmax=70, cmap="jet")

    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(pcm, cax=cax, label="PAR $(E/m^2/day)$")
    plt.tight_layout()


def figure_kd(lat, lon, data, title=""):
    fig = plt.figure(figsize=(15, 15), facecolor="white")
    plt.title(title)
    m = basemap_namhae()
    if len(lon.shape) >= 2:
        lons = lon
        lats = lat
    else:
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


def figure_poc(lat, lon, data, title=""):
    fig = plt.figure(figsize=(15, 15), facecolor="white")
    plt.title(title)
    m = basemap_namhae()
    if len(lon.shape) >= 2:
        lons = lon
        lats = lat
    else:
        lons, lats = np.meshgrid(lon, lat)
    x, y = m(lons, lats)

    # 로그 스케일로 데이터 정규화
    norm = LogNorm(vmin=10, vmax=1000)
    pcm = m.pcolormesh(x, y, data, cmap="jet", norm=norm)

    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    cb = plt.colorbar(
        pcm,
        cax=cax,
        label="POC $(mg/m^3)$",
        ticks=[10, 20, 50, 100, 200, 500, 1000],
        format="%.0f",
    )
    plt.tight_layout()


def figure_vars(lat, lon, data, variable, title=""):
    if variable == "poc":
        figure_poc(lat, lon, data, title=title)
    elif variable == "par":
        figure_par(lat, lon, data, title=title)
    elif variable == "Kd_490":
        figure_kd(lat, lon, data, title=title)

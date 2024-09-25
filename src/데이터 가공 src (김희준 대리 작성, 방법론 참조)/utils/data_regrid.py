import h5py
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from netCDF4 import Dataset as NetCDFFile
from pyproj import Proj, crs, transform
from scipy.io import loadmat
from pyhdf import SD
from scipy.interpolate import griddata
from omegaconf import OmegaConf


# GOCI 격자 정보
g2_mat = loadmat(
    "/home/heejun/project/2023/RND_chlorophyll/1_data_preprocessing/data/GOCI2_coordinate.mat"
)
goci_lon = g2_mat["lon"][:]
goci_lat = g2_mat["lat"][:]
goci_x = g2_mat["x"][:]
goci_y = g2_mat["y"][:]


# 재격자화 함수
def regrid_data(lat, lon, data, method):
    # meshgrid
    lon, lat = np.meshgrid(lon, lat)

    ## Pyproj 툴 사용 ("EPSG : 4326" -> "GOCI-II 좌표" )
    # EPSG : 4326 (단위 : degree)
    inProj = Proj(init="EPSG:4326")

    # GOCI-II 좌표 정보 (단위 : m)
    geos = crs.CRS("+proj=geos +h=35785863.0 +lon_0=128.2 +units=m +sweep=y")
    outProj = Proj(geos)

    # 좌표변환
    data_x, data_y = transform(inProj, outProj, lon, lat)
    ind = np.where(
        (data_x >= np.min(goci_x))
        & (data_x <= np.max(goci_x))
        & (data_y >= np.min(goci_y))
        & (data_y <= np.max(goci_y))
    )
    reg_data = griddata(
        (data_x[ind], data_y[ind]), data[ind], (goci_x, goci_y), method=method
    )
    return goci_lat, goci_lon, reg_data

import os
import numpy as np
import matplotlib.pyplot as plt
from os import listdir
import matplotlib
from scipy.interpolate import griddata
from pyproj import Proj, crs, transform
from scipy.io import loadmat
from multiprocessing import Pool

from utils.data_loader import create_dt_range, read_modis, read_viirs


if __name__ == "__main__":
    font_size = 24
    plt.rcParams["font.family"] = "Times New Roman"
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams.update({"font.size": font_size})
    matplotlib.rcParams["figure.facecolor"] = "white"

    # 경로
    data_load_dir = f"../output/org_data/ecmwf/"
    data_save_dir = f"../output/regrid_data/ecmwf"
    figure_save_dir = f"../figure/regrid_data/ecmwf"

    os.makedirs(data_save_dir, exist_ok=True)
    os.makedirs(figure_save_dir, exist_ok=True)

    # 위경도 불러오기
    lat = np.load(f"../output/latlon/ecmwf_lat.npy")
    lon = np.load(f"../output/latlon/ecmwf_lon.npy")

    # GOCI 격자 정보
    g2_mat = loadmat("../data/GOCI2_coordinate.mat")
    goci_lon = g2_mat["lon"][:]
    goci_lat = g2_mat["lat"][:]
    goci_x = g2_mat["x"][:]
    goci_y = g2_mat["y"][:]

    ## Pyproj 툴 사용 ("EPSG : 4326" -> "GOCI-II 좌표" )
    # EPSG : 4326 (단위 : degree)
    inProj = Proj(init="EPSG:4326")

    # GOCI-II 좌표 정보 (단위 : m)
    geos = crs.CRS("+proj=geos +h=35785863.0 +lon_0=128.2 +units=m +sweep=y")
    outProj = Proj(geos)

    for variable in ["wu", "wv", "rain"]:
        for year in np.arange(2012, 2022):  # FIXME:
            if f"{variable}_{year}.npy" in listdir(data_save_dir):
                continue
            print(variable, year)
            dt_range = create_dt_range(year)
            all_data = np.load(f"{data_load_dir}/{variable}_{year}.npy")

            # target area에 해당하는 그리드 인덱스 찾기
            def find_target_grid(lat, lon, var):
                tgt_lats = np.where((lat >= 33.945034) & (lat <= 35.10608))[0]
                tgt_lons = np.where((lon >= 126.83982) & (lon <= 128.82256))[0]
                # TODO: 한격자씩 남겨두기
                tgt_lat = lat[tgt_lats[0] - 2 : tgt_lats[-1] + 2]
                tgt_lon = lon[tgt_lons[0] - 2 : tgt_lons[-1] + 2]
                var = var[
                    :,
                    tgt_lats[0] - 2 : tgt_lats[-1] + 2,
                    tgt_lons[0] - 2 : tgt_lons[-1] + 2,
                ]
                return tgt_lat, tgt_lon, var

            # 연구해역 자르기
            tgt_lat, tgt_lon, all_data = find_target_grid(lat, lon, all_data)
            tgt_lons, tgt_lats = np.meshgrid(tgt_lon, tgt_lat)

            # 재격자화 함수
            def regrid_data(data, lats=tgt_lats, lons=tgt_lons):
                # 좌표변환
                data_x, data_y = transform(inProj, outProj, lons, lats)
                ind = np.where(
                    (data_x >= np.min(goci_x))
                    & (data_x <= np.max(goci_x))
                    & (data_y >= np.min(goci_y))
                    & (data_y <= np.max(goci_y))
                )
                reg = griddata(
                    (data_x[ind], data_y[ind]),
                    data[ind],
                    (goci_x, goci_y),
                    method="linear",
                )
                reg = reg[3740:4120, 4020:4720]
                return reg

            # 재격자화
            num_cores = 5
            pool = Pool(num_cores)
            reg_data = pool.map(regrid_data, all_data)
            reg_data = np.array(reg_data)

            # 데이터저장
            np.save(f"{data_save_dir}/{variable}_{year}.npy", reg_data)
            del reg_data, all_data

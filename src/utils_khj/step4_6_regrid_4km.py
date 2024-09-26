import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.interpolate import griddata
from pyproj import Proj, crs, transform
from multiprocessing import Pool

from utils.visualization import figure_basemap


if __name__ == "__main__":
    font_size = 24
    plt.rcParams["font.family"] = "Times New Roman"
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams.update({"font.size": font_size})
    matplotlib.rcParams["figure.facecolor"] = "white"

    # 경로
    save_dir = "../output/regrid_4km"

    # 1. copernicus
    load_dir = "../output/org_data/copernicus"
    lon = np.load("../output/latlon/copernicus_lon.npy")
    lat = np.load("../output/latlon/copernicus_lat.npy")
    variables = ["chl", "Kd_490", "zsd"]
    for year in np.arange(2012, 2022):
        for var in variables:
            # 저장 폴더 생성
            os.makedirs(f"{save_dir}/{var}", exist_ok=True)

            # 데이터 로드
            data = np.load(f"{load_dir}/{var}_{year}.npy")

            # target area에 해당하는 그리드 인덱스 찾기
            def find_target_grid(lat, lon, var):
                tgt_lats = np.where((lat >= 33.945034) & (lat <= 35.10608))[0]
                tgt_lons = np.where((lon >= 126.83982) & (lon <= 128.82256))[0]
                lat = lat[tgt_lats[0] : tgt_lats[-1]]
                lon = lon[tgt_lons[0] : tgt_lons[-1]]
                var = var[:, tgt_lats[0] : tgt_lats[-1], tgt_lons[0] : tgt_lons[-1]]
                idxs = [tgt_lats[0], tgt_lats[-1], tgt_lons[0], tgt_lons[-1]]
                return idxs, lat, lon, var

            _, tgt_lat, tgt_lon, tgt_data = find_target_grid(lat, lon, data)

            np.save(f"{save_dir}/{var}/{var}_{year}.npy", tgt_data)

    # 그림확인
    lons, lats = np.meshgrid(lon, lat)
    figure_basemap(lats, lons, data[0], figure="copernicus")

    # 2. 재격자화 수행
    # 준비
    chl_lon = np.load("../output/latlon/copernicus_lon.npy")
    chl_lat = np.load("../output/latlon/copernicus_lat.npy")
    chl_lons, chl_lats = np.meshgrid(chl_lon, chl_lat)
    ## Pyproj 툴 사용 ("EPSG : 4326" -> "GOCI-II 좌표" )
    # EPSG : 4326 (단위 : degree)
    inProj = Proj(init="EPSG:4326")
    # GOCI-II 좌표 정보 (단위 : m)
    geos = crs.CRS("+proj=geos +h=35785863.0 +lon_0=128.2 +units=m +sweep=y")
    outProj = Proj(geos)
    # chl x,y격자로
    chl_x, chl_y = transform(inProj, outProj, chl_lons, chl_lats)

    # 2-1. glorys
    load_dir = "../output/org_data/glorys"
    lon = np.load("../output/latlon/glorys_lon.npy")
    lat = np.load("../output/latlon/glorys_lat.npy")
    variables = ["salt", "u", "v"]
    for year in np.arange(2012, 2022):
        for var in variables:
            # 저장 폴더 생성
            os.makedirs(f"{save_dir}/{var}", exist_ok=True)

            # 데이터 로드
            data = np.load(f"{load_dir}/{var}_{year}.npy")

            # target area에 해당하는 그리드 인덱스 찾기
            def find_target_grid(lat, lon, var):
                tgt_lats = np.where((lat >= 33.945034) & (lat <= 35.10608))[0]
                tgt_lons = np.where((lon >= 126.83982) & (lon <= 128.82256))[0]
                # TODO: 두 격자씩 남겨두기
                tgt_lat = lat[tgt_lats[0] - 2 : tgt_lats[-1] + 2]
                tgt_lon = lon[tgt_lons[0] - 2 : tgt_lons[-1] + 2]
                var = var[
                    :,
                    tgt_lats[0] - 2 : tgt_lats[-1] + 2,
                    tgt_lons[0] - 2 : tgt_lons[-1] + 2,
                ]
                return tgt_lat, tgt_lon, var

            # 연구해역 자르기
            tgt_lat, tgt_lon, data = find_target_grid(lat, lon, data)
            tgt_lons, tgt_lats = np.meshgrid(tgt_lon, tgt_lat)

            # 재격자화 함수
            def regrid_data(data, lats=tgt_lats, lons=tgt_lons):
                # 좌표변환
                inProj = Proj(init="EPSG:4326")
                data_x, data_y = transform(inProj, outProj, lons, lats)
                ind = np.where(
                    (data_x >= np.min(chl_x))
                    & (data_x <= np.max(chl_x))
                    & (data_y >= np.min(chl_y))
                    & (data_y <= np.max(chl_y))
                )
                reg = griddata(
                    (data_x[ind], data_y[ind]),
                    data[ind],
                    (chl_x, chl_y),
                    method="linear",
                )
                reg = reg[166:193, 165:212]
                return reg

            # 재격자화
            num_cores = 5
            pool = Pool(num_cores)
            reg_data = pool.map(regrid_data, data)
            reg_data = np.array(reg_data)

            # 데이터저장
            np.save(f"{save_dir}/{var}/{var}_{year}.npy", reg_data)

    # 2-2. ecmwf
    load_dir = "../output/org_data/ecmwf"
    lon = np.load("../output/latlon/ecmwf_lon.npy")
    lat = np.load("../output/latlon/ecmwf_lat.npy")
    variables = ["wu", "wv", "rain"]
    for year in np.arange(2012, 2022):
        for var in variables:
            # 저장 폴더 생성
            os.makedirs(f"{save_dir}/{var}", exist_ok=True)

            # 데이터 로드
            data = np.load(f"{load_dir}/{var}_{year}.npy")

            # target area에 해당하는 그리드 인덱스 찾기
            def find_target_grid(lat, lon, var):
                tgt_lats = np.where((lat >= 33.945034) & (lat <= 35.10608))[0]
                tgt_lons = np.where((lon >= 126.83982) & (lon <= 128.82256))[0]
                # TODO: 두 격자씩 남겨두기
                tgt_lat = lat[tgt_lats[0] - 2 : tgt_lats[-1] + 2]
                tgt_lon = lon[tgt_lons[0] - 2 : tgt_lons[-1] + 2]
                var = var[
                    :,
                    tgt_lats[0] - 2 : tgt_lats[-1] + 2,
                    tgt_lons[0] - 2 : tgt_lons[-1] + 2,
                ]
                return tgt_lat, tgt_lon, var

            # 연구해역 자르기
            tgt_lat, tgt_lon, data = find_target_grid(lat, lon, data)
            tgt_lons, tgt_lats = np.meshgrid(tgt_lon, tgt_lat)

            # 재격자화 함수
            def regrid_data(data, lats=tgt_lats, lons=tgt_lons):
                # 좌표변환
                inProj = Proj(init="EPSG:4326")
                data_x, data_y = transform(inProj, outProj, lons, lats)
                ind = np.where(
                    (data_x >= np.min(chl_x))
                    & (data_x <= np.max(chl_x))
                    & (data_y >= np.min(chl_y))
                    & (data_y <= np.max(chl_y))
                )
                reg = griddata(
                    (data_x[ind], data_y[ind]),
                    data[ind],
                    (chl_x, chl_y),
                    method="linear",
                )
                reg = reg[166:193, 165:212]
                return reg

            # 재격자화
            num_cores = 5
            pool = Pool(num_cores)
            reg_data = pool.map(regrid_data, data)
            reg_data = np.array(reg_data)

            # 데이터저장
            np.save(f"{save_dir}/{var}/{var}_{year}.npy", reg_data)

    # 2-3. modis(POC, PAR)
    load_dir = "../output/interpolate"
    lon = np.load("../output/latlon/modis_lon.npy")
    lat = np.load("../output/latlon/modis_lat.npy")
    variables = ["poc", "par"]
    for year in np.arange(2012, 2022):
        for var in variables:
            # 저장 폴더 생성
            os.makedirs(f"{save_dir}/{var}", exist_ok=True)

            # 데이터 로드
            data = np.load(f"{load_dir}/{var}/{var}_{year}.npy")

            # target area에 해당하는 그리드 인덱스 찾기
            def find_target_grid(lat, lon, var):
                tgt_lats = np.where((lat >= 33.945034) & (lat <= 35.10608))[0]
                tgt_lons = np.where((lon >= 126.83982) & (lon <= 128.82256))[0]
                # TODO: 두 격자씩 남겨두기
                tgt_lat = lat[tgt_lats[0] - 2 : tgt_lats[-1] + 2]
                tgt_lon = lon[tgt_lons[0] - 2 : tgt_lons[-1] + 2]
                var = var[
                    :,
                    tgt_lats[0] - 2 : tgt_lats[-1] + 2,
                    tgt_lons[0] - 2 : tgt_lons[-1] + 2,
                ]
                return tgt_lat, tgt_lon, var

            # 연구해역 자르기
            tgt_lat, tgt_lon, data = find_target_grid(lat, lon, data)
            tgt_lons, tgt_lats = np.meshgrid(tgt_lon, tgt_lat)

            # 재격자화 함수
            def regrid_data(data, lats=tgt_lats, lons=tgt_lons):
                # 좌표변환
                inProj = Proj(init="EPSG:4326")
                data_x, data_y = transform(inProj, outProj, lons, lats)
                ind = np.where(
                    (data_x >= np.min(chl_x))
                    & (data_x <= np.max(chl_x))
                    & (data_y >= np.min(chl_y))
                    & (data_y <= np.max(chl_y))
                )
                reg = griddata(
                    (data_x[ind], data_y[ind]),
                    data[ind],
                    (chl_x, chl_y),
                    method="linear",
                )
                reg = reg[166:193, 165:212]
                return reg

            # 재격자화
            num_cores = 5
            pool = Pool(num_cores)
            reg_data = pool.map(regrid_data, data)
            reg_data = np.array(reg_data)

            # 데이터저장
            np.save(f"{save_dir}/{var}/{var}_{year}.npy", reg_data)

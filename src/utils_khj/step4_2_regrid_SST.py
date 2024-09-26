import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from netCDF4 import Dataset as NetCDFFile
from os import listdir
import matplotlib

from utils.visualization import basemap_namhae, figure_basemap
from utils.data_loader import create_dt_range
from utils.data_regrid import regrid_data

if __name__ == "__main__":
    font_size = 24
    plt.rcParams["font.family"] = "Times New Roman"
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams.update({"font.size": font_size})
    matplotlib.rcParams["figure.facecolor"] = "white"

    figure_save_dir = "../figure/regrid_data/SST"
    data_save_dir = "../output/regrid_data/SST"

    # 절대온도 -> 상대온도
    def kelvin_to_celsius(sst):
        return sst - 273.15

    years = np.arange(2012, 2022)
    for year in years:
        dt_range = create_dt_range(year)
        for cnt_dt in dt_range:

            if cnt_dt in [datetime(2021, 2, 20), datetime(2021, 2, 21)]:
                print(f"{cnt_dt} not exist!")
                continue

            data_save_fn = f'sst_{cnt_dt.strftime("%Y%m%d")}.npy'
            if data_save_fn in listdir(data_save_dir):
                continue

            # SST 자료 불러오기
            data_dir = "/home/parksh/share/chl/data/SST"
            year = cnt_dt.year
            month = cnt_dt.month

            data_fn = f'{cnt_dt.strftime("%Y%m%d")}090000-JPL-L4_GHRSST-SST.nc4'
            print(data_fn)
            enc = NetCDFFile(f"{data_dir}/{data_fn}", encoding="CP949")

            # # 변수 목록 확인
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

            # 공간해상도 구하기
            # 위경도 거리구하기
            def haversine(lat1, lon1, lat2, lon2):
                R = 6371
                lat1, lon1, lat2, lon2 = map(np.deg2rad, [lat1, lon1, lat2, lon2])
                dlat = lat2 - lat1
                dlon = lon2 - lon1
                a = (
                    np.sin(dlat / 2) ** 2
                    + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
                )
                c = 2 * np.arcsin(np.sqrt(a))
                total_km = R * c
                return total_km

            # print('위도:',lat[1]-lat[0])
            # print('경도:',lon[1]-lon[0])
            # print(haversine(lat[0], lon[0], lat[1], lon[0]),'km')

            # TODO: 작업속도를 위해 주변만 자르기
            # target area에 해당하는 그리드 인덱스 찾기
            def find_target_grid(lat, lon, var):
                tgt_lats = np.where((lat >= 33.945034 - 1) & (lat <= 35.10608 + 1))[0]
                tgt_lons = np.where((lon >= 126.83982 - 1) & (lon <= 128.82256 + 1))[0]
                lat = lat[tgt_lats[0] : tgt_lats[-1]]
                lon = lon[tgt_lons[0] : tgt_lons[-1]]
                var = var[tgt_lats[0] : tgt_lats[-1], tgt_lons[0] : tgt_lons[-1]]
                idxs = [tgt_lats[0], tgt_lats[-1], tgt_lons[0], tgt_lons[-1]]
                return idxs, lat, lon, var

            # 2) target 영역
            idxs, lat, lon, sst = find_target_grid(lat, lon, sst)
            print(sst.shape)

            # 육지 경계면 제거되는것을 방지하기 위해 주변값으로 채우기
            sst[:-1, :][np.isnan(sst[:-1, :])] = sst[1:, :][np.isnan(sst[:-1, :])]
            sst[1:, :][np.isnan(sst[1:, :])] = sst[:-1, :][np.isnan(sst[1:, :])]
            sst[:, :-1][np.isnan(sst[:, :-1])] = sst[:, 1:][np.isnan(sst[:, :-1])]
            sst[:, 1:][np.isnan(sst[:, 1:])] = sst[:, :-1][np.isnan(sst[:, 1:])]
            lons, lats = np.meshgrid(lon, lat)
            # figure_basemap(lats,lons,sst,vmax=40,applyNorm=False,label='SST (°C)')

            # 재격자화하기
            goci_lat, goci_lon, reg_sst = regrid_data(lat, lon, sst)

            # target area 범위 자르기
            goci_lon = goci_lon[3740:4120, 4020:4720]
            goci_lat = goci_lat[3740:4120, 4020:4720]
            reg_sst = reg_sst[3740:4120, 4020:4720]

            # 데이터저장
            np.save(f"{data_save_dir}/{data_save_fn}", reg_sst)

            if year == 2021:
                # TODO: 그림그리기
                figure_fn = f'sst_{cnt_dt.strftime("%Y%m%d")}.png'
                figure_basemap(
                    goci_lat,
                    goci_lon,
                    reg_sst,
                    vmax=40,
                    applyNorm=False,
                    label="SST (°C)",
                )
                plt.savefig(f"{figure_save_dir}/{figure_fn}", bbox_inches="tight")

            del reg_sst, sst

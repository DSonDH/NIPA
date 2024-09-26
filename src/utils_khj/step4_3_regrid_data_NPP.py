import os
import numpy as np
import matplotlib.pyplot as plt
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

    # 경로
    variable = "npp"
    data_load_dir = f"../output/interpolate/{variable}"
    figure_save_dir = f"../figure/regrid_data/{variable}"
    data_save_dir = f"../output/regrid_data/{variable}"

    os.makedirs(figure_save_dir, exist_ok=True)
    os.makedirs(data_save_dir, exist_ok=True)

    def interpolate_timeseries(data):
        # FIXME: (전처리) 앞뒤 평균 시계열 보간
        data_avg = (data[2:] + data[:-2]) / 2
        data[1:-1] = np.where(np.isnan(data[1:-1]), data_avg, data[1:-1])
        return data

    # 위경도 불러오기
    lat = np.load("../output/latlon/npp_lat.npy")
    lon = np.load("../output/latlon/npp_lon.npy")
    goci_mask = np.load("../output/latlon/goci_mask.npy")

    for year in np.arange(2012, 2022):
        dt_range0 = create_dt_range(year)
        days = np.arange(1, len(dt_range0) + 1)[::8]
        dt_range = create_dt_range(year)[::8]

        # 자료 불러오기
        all_data = np.load(f"{data_load_dir}/{variable}_{year}.npy")
        for i, i_day in enumerate(days):
            cnt_dt = dt_range[i]
            data_save_fn = f'{variable}_{cnt_dt.strftime("%Y%m%d")}.npy'

            if data_save_fn in listdir(data_save_dir):
                continue

            print(data_save_fn)
            data = all_data[i]

            # 육지 경계면 제거되는것을 방지하기 위해 주변값으로 채우기
            def fill_with_surrounding_values(data):
                data[:-1, :][np.isnan(data[:-1, :])] = data[1:, :][
                    np.isnan(data[:-1, :])
                ]
                data[1:, :][np.isnan(data[1:, :])] = data[:-1, :][np.isnan(data[1:, :])]
                data[:, :-1][np.isnan(data[:, :-1])] = data[:, 1:][
                    np.isnan(data[:, :-1])
                ]
                data[:, 1:][np.isnan(data[:, 1:])] = data[:, :-1][np.isnan(data[:, 1:])]
                return data

            lons, lats = np.meshgrid(lon, lat)

            data = fill_with_surrounding_values(data)
            mask = np.where(np.isnan(data), np.nan, 1)
            data = np.where(np.isnan(data), -1, data)

            # figure_basemap(lats,lons,sst,vmax=40,applyNorm=False,label='SST (°C)')

            # 재격자화하기
            goci_lat, goci_lon, reg_data = regrid_data(lat, lon, data, method="cubic")
            _, _, mask = regrid_data(lat, lon, mask, method="linear")
            # target area 범위 자르기
            goci_lon = goci_lon[3740:4120, 4020:4720]
            goci_lat = goci_lat[3740:4120, 4020:4720]
            reg_data = reg_data[3740:4120, 4020:4720]
            mask = mask[3740:4120, 4020:4720]

            # 마스크 적용
            reg_data = np.where(goci_mask == True, np.nan, reg_data)
            reg_data = np.where(np.isnan(mask), np.nan, reg_data)

            # 데이터저장
            np.save(f"{data_save_dir}/{data_save_fn}", reg_data)

            if year == 2021:
                # TODO: 그림그리기
                figure_fn = f'{variable}_{cnt_dt.strftime("%Y%m%d")}.png'
                title = f'MODIS Standard VGPM {variable} ({cnt_dt.strftime("%Y%m%d")})'
                figure_basemap(
                    goci_lat,
                    goci_lon,
                    reg_data,
                    vmax=3000,
                    applyNorm=False,
                    title=title,
                    label="NPP $(mgC/m^2/day)$",
                )
                plt.savefig(f"{figure_save_dir}/{figure_fn}", bbox_inches="tight")
            del goci_lon, goci_lat, reg_data, data

    for year in np.arange(2012, 2022):
        all_data = []
        dt_range = create_dt_range(year)[::8]
        for cnt_dt in dt_range:
            data = np.load(
                f'{data_save_dir}/{variable}_{(cnt_dt).strftime("%Y%m%d")}.npy'
            )
            all_data.append(data)

        all_data = np.array(all_data)
        np.save(f"{data_save_dir}/{variable}_{year}.npy", all_data)
        print(year, all_data.shape)

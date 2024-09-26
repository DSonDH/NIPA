import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pyhdf import SD
from utils.data_loader import create_dt_range


if __name__ == "__main__":
    font_size = 24
    plt.rcParams["font.family"] = "Times New Roman"
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams.update({"font.size": font_size})
    matplotlib.rcParams["figure.facecolor"] = "white"

    # 경로
    variable = "npp"
    figure_save_dir = f"../figure/org_data/{variable}"
    data_save_dir = f"../output/org_data/{variable}"

    os.makedirs(figure_save_dir, exist_ok=True)
    os.makedirs(data_save_dir, exist_ok=True)

    # 1. 파일 구조 확인
    def read_npp(year, i_day):
        data_dir = "/home/heejun/share/data/modis_npp"
        fn = f"vgpm.{year}{str(i_day).zfill(3)}.hdf"
        sd = SD.SD(f"{data_dir}/{year}/{fn}")
        # print(sd.info())
        # Read data from a data field.
        DATAFIELD_NAME = "npp"
        sds = sd.select(DATAFIELD_NAME)
        # 기초생산력 데이터 (1080,2160)
        data = sds[:, :].astype(np.float32)
        data = np.where(data == -9999.0, np.nan, data)
        # 위경도 생성
        lat = np.arange(90, -90, -1 / 12)
        lon = np.arange(-180, 180, 1 / 12)
        return lat, lon, data

    # target area에 해당하는 그리드 인덱스 찾기
    def find_target_grid(lat, lon, var):
        tgt_lats = np.where((lat >= 33.945034 - 0.5) & (lat <= 35.10608 + 0.5))[0]
        tgt_lons = np.where((lon >= 126.83982 - 0.5) & (lon <= 128.82256 + 0.5))[0]
        lat = lat[tgt_lats[0] : tgt_lats[-1]]
        lon = lon[tgt_lons[0] : tgt_lons[-1]]
        var = var[tgt_lats[0] : tgt_lats[-1], tgt_lons[0] : tgt_lons[-1]]
        idxs = [tgt_lats[0], tgt_lats[-1], tgt_lons[0], tgt_lons[-1]]
        return idxs, lat, lon, var

    for year in np.arange(2021, 2022):
        print(year)
        dt_range0 = create_dt_range(year)
        days = np.arange(1, len(dt_range0) + 1)[::8]
        dt_range = create_dt_range(year)[::8]

        all_data = []
        for i, i_day in enumerate(days):
            cnt_dt = dt_range[i]
            data_save_fn = f"{variable}_{cnt_dt.year}.npy"

            # SST 자료 불러오기
            lat, lon, data = read_npp(year, i_day)

            # 2) target 영역
            idxs, lat, lon, data = find_target_grid(lat, lon, data)

            # 1년치 데이터 합치기
            all_data.append(data)

            if i == 0:
                np.save("../output/npp_lat.npy", lat)
                np.save("../output/npp_lon.npy", lon)

            del lat, lon, data

        # 데이터저장
        all_data = np.array(all_data)
        print(all_data.shape)
        np.save(f"{data_save_dir}/{data_save_fn}", all_data)

        del all_data

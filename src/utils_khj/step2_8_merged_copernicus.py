import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset as NetCDFFile


if __name__ == "__main__":
    font_size = 24
    plt.rcParams["font.family"] = "Times New Roman"
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams.update({"font.size": font_size})
    matplotlib.rcParams["figure.facecolor"] = "white"

    # 경로
    data_dir = "/home/heejun/share/data/Copernicus-GlobColour"
    save_dir = "../output/org_data/copernicus"
    figure_save_path = f"../figure/org_data/copernicus"

    # 1. 2012~2021년 데이터 확인
    for year in np.arange(2012, 2022):
        data_fn = f"Copernicus-GlobColour_chl_{year}.nc"
        print(data_fn)

        fn_path = f"{data_dir}/chl/{data_fn}"
        enc = NetCDFFile(fn_path, encoding="CP949")

        # # 변수 목록 확인
        # for ei in enc.variables:
        #     print(enc.variables[ei])

        # 변수 읽기
        chl = enc.variables["CHL"][:]
        lon = enc.variables["lon"][:].data
        lat = enc.variables["lat"][:].data
        enc.close()

        # fillvalue 제거
        chl = np.where(chl.mask, np.nan, chl)
        chl = np.where(chl == -999.0, np.nan, chl)

        # # target area에 해당하는 그리드 인덱스 찾기
        # def find_target_grid(lat,lon,var):
        #     tgt_lats = np.where((lat>=33.945034)&(lat<=35.10608))[0]
        #     tgt_lons = np.where((lon>=126.83982)&(lon<=128.82256))[0]
        #     lat = lat[tgt_lats[0]:tgt_lats[-1]]
        #     lon = lon[tgt_lons[0]:tgt_lons[-1]]
        #     var = var[:,tgt_lats[0]:tgt_lats[-1],tgt_lons[0]:tgt_lons[-1]]
        #     idxs = [tgt_lats[0],tgt_lats[-1],tgt_lons[0],tgt_lons[-1]]
        #     return idxs, lat,lon,var

        # _, _, _, target_chl = find_target_grid(lat,lon,chl)

        np.save(f"{save_dir}/chl_{year}.npy", np.squeeze(chl))

    # 위경도 저장하기
    np.save("../output/latlon/copernicus_lon.npy", lon)
    np.save("../output/latlon/copernicus_lat.npy", lat)

    # ==================================================================#

    # 경로
    data_dir = "/home/heejun/share/data/Copernicus-GlobColour"
    save_dir = "../output/org_data/copernicus"
    figure_save_path = f"../figure/org_data/copernicus"

    # 1. 2012~2021년 데이터 확인
    for year in np.arange(2012, 2022):
        data_fn = f"Copernicus-GlobColour_kd490_{year}.nc"
        print(data_fn)

        fn_path = f"{data_dir}/kd490/{data_fn}"
        enc = NetCDFFile(fn_path, encoding="CP949")

        # # 변수 목록 확인
        # for ei in enc.variables:
        #     print(enc.variables[ei])

        # 변수 읽기
        lon = enc.variables["lon"][:].data
        lat = enc.variables["lat"][:].data
        kd = enc.variables["KD490"][:]
        zsd = enc.variables["ZSD"][:]
        enc.close()

        # fillvalue 제거
        kd = np.where(kd.mask, np.nan, kd)
        zsd = np.where(zsd.mask, np.nan, zsd)
        kd = np.where(kd == -999.0, np.nan, kd)
        zsd = np.where(zsd == -999.0, np.nan, zsd)

        # # target area에 해당하는 그리드 인덱스 찾기
        # def find_target_grid(lat,lon,var):
        #     tgt_lats = np.where((lat>=33.945034)&(lat<=35.10608))[0]
        #     tgt_lons = np.where((lon>=126.83982)&(lon<=128.82256))[0]
        #     lat = lat[tgt_lats[0]:tgt_lats[-1]]
        #     lon = lon[tgt_lons[0]:tgt_lons[-1]]
        #     var = var[:,tgt_lats[0]:tgt_lats[-1],tgt_lons[0]:tgt_lons[-1]]
        #     idxs = [tgt_lats[0],tgt_lats[-1],tgt_lons[0],tgt_lons[-1]]
        #     return idxs, lat,lon,var

        # _, _, _, target_chl = find_target_grid(lat,lon,chl)

        np.save(f"{save_dir}/Kd_490_{year}.npy", np.squeeze(kd))
        np.save(f"{save_dir}/zsd_{year}.npy", np.squeeze(zsd))

    # # 위경도 저장하기
    # np.save('../output/latlon/copernicus_lon.npy',lon)
    # np.save('../output/latlon/copernicus_lat.npy',lat)

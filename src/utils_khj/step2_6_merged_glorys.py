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
    data_dir = "/home/heejun/share/data/glorys"
    save_dir = "../output/org_data/glorys"
    figure_save_path = f"../figure/org_data/glorys"

    # 1. 2012~2020년 데이터 확인
    for year in np.arange(2012, 2021):
        data_fn = f"glorys_{year}.nc"
        print(data_fn)

        fn_path = f"{data_dir}/{data_fn}"
        enc = NetCDFFile(fn_path, encoding="CP949")

        # 변수 목록 확인
        for ei in enc.variables:
            print(enc.variables[ei])

        # 변수 읽기
        u = enc.variables["uo"][:]
        v = enc.variables["vo"][:]
        salt = enc.variables["so"][:]
        lon = enc.variables["longitude"][:].data
        lat = enc.variables["latitude"][:].data
        enc.close()

        # 마스크된 부분 날리기
        u = np.where(u.mask, np.nan, u)
        v = np.where(v.mask, np.nan, v)
        salt = np.where(salt.mask, np.nan, salt)

        # fillvalue 제거
        u = np.where(u == -32767, np.nan, u)
        v = np.where(v == -32767, np.nan, v)
        salt = np.where(salt == -32767, np.nan, salt)

        # # target area에 해당하는 그리드 인덱스 찾기
        # def find_target_grid(lat,lon,var):
        #     tgt_lats = np.where((lat>=33.945034)&(lat<=35.10608))[0]
        #     tgt_lons = np.where((lon>=126.83982)&(lon<=128.82256))[0]
        #     lat = lat[tgt_lats[0]:tgt_lats[-1]]
        #     lon = lon[tgt_lons[0]:tgt_lons[-1]]
        #     var = var[:,:,tgt_lats[0]:tgt_lats[-1],tgt_lons[0]:tgt_lons[-1]]
        #     idxs = [tgt_lats[0],tgt_lats[-1],tgt_lons[0],tgt_lons[-1]]
        #     return idxs, lat,lon,var

        # _, _, _, u = find_target_grid(lat,lon,u)
        # _, _, _, v = find_target_grid(lat,lon,v)
        # _, _, _, salt = find_target_grid(lat,lon,salt)

        np.save(f"{save_dir}/u_{year}.npy", np.squeeze(u))
        np.save(f"{save_dir}/v_{year}.npy", np.squeeze(v))
        np.save(f"{save_dir}/salt_{year}.npy", np.squeeze(salt))

    # 2-1. 2021년 데이터 : u, v
    year = 2021
    data_fn = f"glorys_{year}.nc"
    print(data_fn)

    fn_path = f"{data_dir}/{data_fn}"
    enc = NetCDFFile(fn_path, encoding="CP949")

    # 변수 목록 확인
    for ei in enc.variables:
        print(enc.variables[ei])

    # 변수 읽기
    u = enc.variables["uo"][:]
    v = enc.variables["vo"][:]
    lon = enc.variables["longitude"][:].data
    lat = enc.variables["latitude"][:].data
    enc.close()

    # 마스크된 부분 날리기
    u = np.where(u.mask, np.nan, u)
    v = np.where(v.mask, np.nan, v)

    # fillvalue 제거
    u = np.where(u > 9.96921e35, np.nan, u)
    v = np.where(v > 9.96921e35, np.nan, v)

    # # target area에 해당하는 그리드 인덱스 찾기
    # def find_target_grid(lat,lon,var):
    #     tgt_lats = np.where((lat>=33.945034)&(lat<=35.10608))[0]
    #     tgt_lons = np.where((lon>=126.83982)&(lon<=128.82256))[0]
    #     lat = lat[tgt_lats[0]:tgt_lats[-1]]
    #     lon = lon[tgt_lons[0]:tgt_lons[-1]]
    #     var = var[:,:,tgt_lats[0]:tgt_lats[-1],tgt_lons[0]:tgt_lons[-1]]
    #     idxs = [tgt_lats[0],tgt_lats[-1],tgt_lons[0],tgt_lons[-1]]
    #     return idxs, lat,lon,var

    # _, _, _, u = find_target_grid(lat,lon,u)
    # _, _, _, v = find_target_grid(lat,lon,v)

    np.save(f"{save_dir}/u_{year}.npy", np.squeeze(u))
    np.save(f"{save_dir}/v_{year}.npy", np.squeeze(v))

    # 2-2. 2021년 데이터: salt
    year = 2021
    data_fn = f"glorys_{year}_salt.nc"
    print(data_fn)

    fn_path = f"{data_dir}/{data_fn}"
    enc = NetCDFFile(fn_path, encoding="CP949")

    # 변수 목록 확인
    for ei in enc.variables:
        print(enc.variables[ei])

    # 변수 읽기
    salt = enc.variables["so"][:]
    lon = enc.variables["longitude"][:].data
    lat = enc.variables["latitude"][:].data
    enc.close()

    # 마스크된 부분 날리기
    salt = np.where(salt.mask, np.nan, salt)

    # fillvalue 제거
    salt = np.where(salt > 9.96921e35, np.nan, salt)

    np.save(f"{save_dir}/salt_{year}.npy", np.squeeze(salt))

    # # 위경도 저장
    # np.save(f'../output/latlon/glorys_lat.npy',lat)
    # np.save(f'../output/latlon/glorys_lon.npy',lon)

"""
method3. (38,50)씩 나눠서 rbf수행함
- 하나의 격자당 결측이 40% 이상이면 보간안함
- 결측이 적은경우만 보간하도록하여, 결과값이 이상하지 않도록!
"""

# 경고메세지 끄기
import warnings

warnings.filterwarnings(action="ignore")
# import h5py
import numpy as np
from os import listdir
from pyproj import Proj, transform

import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from pyproj import Proj, crs, transform

# from scipy.interpolate import Rbf

from utils.visualization import figure_basemap
from utils.data_loader import read_chl, isin_data, create_dt_range
from utils.data_preprocessing import remove_outlier

if __name__ == "__main__":

    # config가져오기
    cfg = OmegaConf.load("/home/heejun/project/2023/RND_chlorophyll/conf/config.yaml")

    # nc파일 읽기
    # 스펙클제거 / 1차 공간보간
    data_load_path = f"{cfg.work_space}/data/2_merged_chl"
    figure_save_path = (
        f"{cfg.work_space}/1_data_preprocessing/figure/1_interpolate/chl/method3_rbf"
    )
    data_save_path = f"{cfg.work_space}/1_data_preprocessing/output/1_interpolate/chl"

    # mask 생성
    mask = np.load(f"{cfg.work_space}/data/mask.npy")
    lon = np.load(f"{data_load_path}/lon.npy")
    lat = np.load(f"{data_load_path}/lat.npy")

    # 공간보간 함수정의
    # 38X50 격자크기로 잘라서 병렬수행
    # 하나의 격자당 결측이 40% 이상이면 보간안함
    def chl_rbf(total_data):
        x, y, data = total_data
        # 결측이 40% 이상이면 하지말기
        if np.sum(np.isnan(data)) > 1900 * 0.4:
            result = data
        else:
            # 자료있는 곳만 추출
            obs_xy = np.array(list(zip(x.flatten(), y.flatten())))
            data = data.flatten()
            obs_idx = ~np.isnan(data)
            # rbf = Rbf(obs_xy[obs_idx][:,0], obs_xy[obs_idx][:,1], data[obs_idx],
            #     function='multiquadric',smooth=1,epsilon=1)
            # data[~obs_idx] = rbf(obs_xy[~obs_idx][:, 0], obs_xy[~obs_idx][:, 1])

            interpolation_method = None
            data[~obs_idx] = interpolation_method(
                obs_xy[~obs_idx][:, 0], obs_xy[~obs_idx][:, 1]
            )

            result = data.reshape((38, 50))
        return result

    def data_reshape(data, shape=(38, 50)):
        window = np.lib.stride_tricks.sliding_window_view(data, window_shape=shape)
        window = window[:: shape[0], :: shape[1]].reshape(-1, shape[0], shape[1])
        return window

    def interpolate_rbf(x, y, chl_a):
        x2 = data_reshape(x)
        y2 = data_reshape(y)
        window = data_reshape(chl_a)
        total_data = np.concatenate(
            [
                x2[:, np.newaxis, :, :],
                y2[:, np.newaxis, :, :],
                window[:, np.newaxis, :, :],
            ],
            axis=1,
        )

        new_chl = []
        for i in range(total_data.shape[0]):
            print(i)
            new_chl.append(chl_rbf(total_data[i]))
        new_chl = np.array(new_chl)
        chl_a = np.concatenate(
            [np.concatenate(new_chl[14 * i : 14 * (i + 1)], axis=1) for i in range(10)],
            axis=0,
        )
        return chl_a

    # 공간보간 수행
    years = np.arange(2012, 2022)
    for year in years:

        # 클로로필 데이터 로드
        all_chl = np.load(f"{data_load_path}/chl_{year}.npy")
        dt_range = create_dt_range(year)

        # 이상치제거
        all_chl = remove_outlier(all_chl)

        for i in range((all_chl).shape[0]):
            chl_fn = f'Chla_{(dt_range[i]).strftime("%Y%m%d")}.npy'
            if chl_fn in listdir(data_save_path):
                continue
            print(dt_range[i])
            now = datetime.now()
            chl_a = all_chl[i, :, :]
            fn = f'UST21_L3_Merged-Chla-1D_{(dt_range[i]).strftime("%Y%m%d")}'
            # figure_basemap(lat,lon,chl_a,title=fn)
            # plt.savefig(f'{figure_save_path}/{fn}_1_before',bbox_inches='tight')

            # 정방격자로 변환
            ## Pyproj 툴 사용 ("EPSG : 4326" -> "GOCI-II 좌표" )
            # EPSG : 4326 (단위 : degree)
            inProj = Proj(init="EPSG:4326")
            # GOCI-II 좌표 정보 (단위 : m)
            geos = crs.CRS("+proj=geos +h=35785863.0 +lon_0=128.2 +units=m +sweep=y")
            outProj = Proj(geos)
            # 좌표변환
            x, y = transform(inProj, outProj, lon, lat)

            # # RBF 공간보간
            # # chl_a=interpolate_rbf(x,y,chl_a)
            # from multiprocessing import Pool
            # x=data_reshape(x)
            # y=data_reshape(y)
            # window=data_reshape(chl_a)
            # total_data=np.concatenate([x[:,np.newaxis,:,:],y[:,np.newaxis,:,:],window[:,np.newaxis,:,:]],axis=1)
            # num_cores = 5
            # pool = Pool(num_cores)
            # new_chl=pool.map(chl_rbf, total_data)
            # new_chl=np.array(new_chl)
            # chl_a=np.concatenate([np.concatenate(new_chl[14*i:14*(i+1)],axis=1) for i in range(10)],axis=0)

            # 보간 데이터 저장
            np.save(f"{data_save_path}/{chl_fn}", chl_a.data)
            chl_a = np.ma.MaskedArray(chl_a, mask=mask)

            # 그림그리기
            figure_basemap(lat, lon, chl_a, title=fn)
            plt.savefig(f"{figure_save_path}/{fn}_2_after", bbox_inches="tight")
            plt.close("all")
            print(datetime.now() - now)
            del chl_a, new_chl, total_data, window, x, y

    # year=2012
    # # 연도별 저장
    # all_chl0=np.load(f'{data_load_path}/chl_{year}.npy')
    # mask=np.nansum(all_chl0,axis=0)==0
    # data_save_path=f'{cfg.work_space}/data/0_interpolate_chl/method3_rbf'
    # dt_range=create_dt_range(year)
    # all_chl=[]
    # for i in range(len(dt_range)):
    #     # dt_range=pd.date_range(datetime(2021,month,1),datetime(2021,month+1,1),freq='D')[:-1]
    #     chl_fn=f'Chla_{(dt_range[i]).strftime("%Y%m%d")}.npy'
    #     chl_a=np.load(f'{data_save_path}/{chl_fn}')
    #     all_chl.append(chl_a)
    # all_chl=np.array(all_chl)
    # print(all_chl.shape)
    # all_chl[:,mask]=np.nan  # 육지 마스킹 처리
    # np.save(f'{data_save_path}/chl_{year}.npy',all_chl)

    lat = np.load("../output/latlon/goci_lat.npy")
    lon = np.load("../output/latlon/goci_lon.npy")
    data1 = np.load("../output/interpolate/chl/chl_2021.npy")

    def interpolate_timeseries(data):
        # FIXME: (전처리) 앞뒤 평균 시계열 보간
        data_avg = (data[2:] + data[:-2]) / 2
        data[1:-1] = np.where(np.isnan(data[1:-1]), data_avg, data[1:-1])
        return data

    data2 = interpolate_timeseries(data1)

    dt_range = create_dt_range(2021)
    for i, cnt_dt in enumerate(dt_range):
        fn = f'chl_{(cnt_dt).strftime("%Y%m%d")}'
        title = f'GOCI Chl-a ({(cnt_dt).strftime("%Y%m%d")})'
        figure_basemap(lat, lon, data1[i], title=title)
        plt.savefig(f"../figure/interpolate/chl/1_rbf/{fn}", bbox_inches="tight")
        figure_basemap(lat, lon, data2[i], title=title)
        plt.savefig(f"../figure/interpolate/chl/2_time/{fn}", bbox_inches="tight")

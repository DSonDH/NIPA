import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from multiprocessing import Pool
import cv2
from utils.visualization import basemap_namhae, figure_basemap
from utils.data_loader import create_dt_range
from utils.data_preprocessing import interpolate_2d, speckle_removal, remove_outlier

if __name__ == "__main__":

    """
    NPP의 경우 결측은 X
    따러서 튐값제거 등 전처리 수행
    """

    font_size = 24
    plt.rcParams["font.family"] = "Times New Roman"
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams.update({"font.size": font_size})
    matplotlib.rcParams["figure.facecolor"] = "white"

    # 경로
    variable = "npp"
    data_load_dir = f"../output/org_data/{variable}"
    figure_save_dir = f"../figure/interpolate/{variable}"
    data_save_dir = f"../output/interpolate/{variable}"

    os.makedirs(figure_save_dir, exist_ok=True)
    os.makedirs(data_save_dir, exist_ok=True)

    def interpolate_timeseries(data):
        # FIXME: (전처리) 앞뒤 평균 시계열 보간
        data_avg = (data[2:] + data[:-2]) / 2
        data[1:-1] = np.where(np.isnan(data[1:-1]), data_avg, data[1:-1])
        return data

    # 전처리
    all_data = []
    for year in np.arange(2012, 2022):
        cnt_data = np.load(f"{data_load_dir}/{variable}_{year}.npy")
        all_data.append(cnt_data)
        print(year, cnt_data.shape)
        del cnt_data
    all_data = np.concatenate(all_data, axis=0)
    print(all_data.shape)

    # FIXME: 전처리1. 스펙클 제거
    num_cores = 5
    pool = Pool(num_cores)
    all_data = pool.map(speckle_removal, all_data)
    all_data = np.array(all_data)

    # FIXME: 전처리2. IQR 이상치제거
    all_data = remove_outlier(all_data)

    # FIXME: 전처리3. 공간보간 3X3
    num_cores = 5
    pool = Pool(num_cores)
    all_data = pool.map(interpolate_2d, all_data)
    all_data = np.array(all_data)

    # FIXME: 전처리4. 앞뒤 평균 시계열 보간
    all_data = interpolate_timeseries(all_data)

    # 데이터 저장
    nday = 46
    for i, year in enumerate(np.arange(2012, 2022)):
        data = all_data[nday * i : nday * (i + 1)]
        print(data.shape)
        np.save(f"{data_save_dir}/{variable}_{year}.npy", data)
        del data

    # 그림그리기
    year = 2021
    data = np.load(f"{data_save_dir}/{variable}_{year}.npy")
    dt_range0 = create_dt_range(year)
    days = np.arange(1, len(dt_range0) + 1)[::8]
    dt_range = create_dt_range(year)[::8]

    lat = np.load("../output/latlon/npp_lat.npy")
    lon = np.load("../output/latlon/npp_lon.npy")
    lon, lat = np.meshgrid(lon, lat)
    for i, i_day in enumerate(days):
        cnt_dt = dt_range[i]
        # TODO: 그림그리기
        figure_fn = f'{variable}_{cnt_dt.strftime("%Y%m%d")}.png'
        title = f'MODIS Standard VGPM {variable} ({cnt_dt.strftime("%Y%m%d")})'
        figure_basemap(
            lat,
            lon,
            data[i],
            vmax=3000,
            applyNorm=False,
            label="NPP $(mgC/m^2/day)$",
            title=title,
        )
        plt.savefig(f"{figure_save_dir}/step1/{figure_fn}", bbox_inches="tight")

    # 가우시안 필터
    def gaussian_filter(data):
        kernel1d = cv2.getGaussianKernel(3, 0)
        kernel2d = np.outer(kernel1d, kernel1d.transpose())
        low_im_array = cv2.filter2D(data, -1, kernel2d)  # convolve
        # low_im = Image.fromarray(low_im_array) # np.array to Image
        return low_im_array

    def fill_with_surrounding_values(data):
        # 육지 경계면 제거되는것을 방지하기 위해 주변값으로 채우기
        data[:-1, :][np.isnan(data[:-1, :])] = data[1:, :][np.isnan(data[:-1, :])]
        data[1:, :][np.isnan(data[1:, :])] = data[:-1, :][np.isnan(data[1:, :])]
        data[:, :-1][np.isnan(data[:, :-1])] = data[:, 1:][np.isnan(data[:, :-1])]
        data[:, 1:][np.isnan(data[:, 1:])] = data[:, :-1][np.isnan(data[:, 1:])]
        return data

    # year = 2021
    # all_data=np.load(f'{data_save_dir}/{variable}_{year}.npy')
    # dt_range0=create_dt_range(year)
    # days=np.arange(1,len(dt_range0)+1)[::8]
    # dt_range=create_dt_range(year)[::8]

    # lat=np.load('../output/npp_lat.npy')
    # lon=np.load('../output/npp_lon.npy')
    # lon,lat=np.meshgrid(lon,lat)

    # # 좌표변환
    # inProj = Proj(init = 'EPSG:4326')
    # geos=crs.CRS("+proj=geos +h=35785863.0 +lon_0=128.2 +units=m +sweep=y")
    # outProj = Proj(geos)
    # x,y=transform(inProj,outProj,lon,lat)

    # for i,i_day in enumerate(days):
    #     data=all_data[i]
    #     cnt_dt=dt_range[i]
    #     print(cnt_dt)

    #     # 공간보간
    #     mask0=np.where(np.isnan(data),np.nan,1)
    #     mask=fill_with_surrounding_values(mask0)

    #     shape=data.shape
    #     # 자료있는 곳만 추출
    #     obs_xy=np.array(list(zip(x.flatten(),y.flatten())))
    #     data=data.flatten()
    #     obs_idx=~np.isnan(data)
    #     rbf = Rbf(obs_xy[obs_idx][:,0], obs_xy[obs_idx][:,1], data[obs_idx],
    #         function='multiquadric',smooth=1,epsilon=1)
    #     data[~obs_idx]=rbf(obs_xy[~obs_idx][:,0], obs_xy[~obs_idx][:,1])
    #     data=data.reshape(shape)

    #     # 가우시안 필터 적용
    #     data=gaussian_filter(data)
    #     data=np.where(mask0!=1,np.nan,data)

    #     # TODO: 그림그리기
    #     figure_fn=f'{variable}_{cnt_dt.strftime("%Y%m%d")}.png'
    #     title=f'MODIS Standard VGPM {variable} ({cnt_dt.strftime("%Y%m%d")})'
    #     figure_basemap(lat,lon,data,vmax=3000,applyNorm=False,label='NPP $(mgC/m^2/day)$',title=title)
    #     plt.savefig(f'{figure_save_dir}/step2/{figure_fn}',bbox_inches='tight')
    #     plt.close('all')
    #     del data

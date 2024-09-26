import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pyproj import Proj, crs, transform
import cv2

from utils.visualization import figure_kd, figure_poc, figure_par, figure_vars
from utils.data_loader import create_dt_range, read_modis, read_viirs

if __name__ == "__main__":

    font_size = 24
    plt.rcParams["font.family"] = "Times New Roman"
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams.update({"font.size": font_size})
    matplotlib.rcParams["figure.facecolor"] = "white"

    # 경로
    variable = "par"
    data_load_dir = f"../output/interpolate/{variable}"

    data_save_dir = f"../output/regrid_data/{variable}"
    figure_save_dir = f"../figure/regrid_data/{variable}"
    figure_save_dir2 = f"../figure/interpolate/{variable}/step3"

    os.makedirs(data_save_dir, exist_ok=True)
    os.makedirs(figure_save_dir, exist_ok=True)
    os.makedirs(figure_save_dir2, exist_ok=True)

    # 위경도 불러오기
    lat = np.load(f"../output/latlon/modis_lat.npy")
    lon = np.load(f"../output/latlon/modis_lon.npy")
    goci_mask = np.load(f"../output/latlon/goci_mask.npy")

    # 좌표변환
    inProj = Proj(init="EPSG:4326")
    geos = crs.CRS("+proj=geos +h=35785863.0 +lon_0=128.2 +units=m +sweep=y")
    outProj = Proj(geos)
    lons, lats = np.meshgrid(lon, lat)
    x, y = transform(inProj, outProj, lons, lats)

    def gaussian_filter(data):
        kernel1d = cv2.getGaussianKernel(5, 3)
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

    # print('Regrid Start:',variable)
    # for year in np.arange(2012,2022):    #FIXME:
    #     dt_range = create_dt_range(year)
    #     all_data = np.load(f'{data_load_dir}/{variable}_{year}.npy')

    #     # 재격자화
    #     for i,cnt_dt in enumerate(dt_range):
    #         # 저장 파일명
    #         data_save_fn = f'{variable}_{cnt_dt.strftime("%Y%m%d")}.npy'
    #         if data_save_fn in listdir(data_save_dir):
    #             continue

    #         print(cnt_dt)
    #         data = all_data[i].copy()
    #         mask0=np.where(np.isnan(data),np.nan,1)
    #         mask=fill_with_surrounding_values(mask0)

    #         # 결측이 60% 이상이면 보간안함
    #         if np.sum(~np.isnan(data))<10:
    #             pass
    #         else:
    #             shape=data.shape
    #             # 자료있는 곳만 추출
    #             obs_xy=np.array(list(zip(x.flatten(),y.flatten())))
    #             data=data.flatten()
    #             obs_idx=~np.isnan(data)
    #             rbf = Rbf(obs_xy[obs_idx][:,0], obs_xy[obs_idx][:,1], data[obs_idx],
    #                 function='multiquadric',smooth=1,epsilon=1)
    #             data[~obs_idx]=rbf(obs_xy[~obs_idx][:,0], obs_xy[~obs_idx][:,1])
    #             data=data.reshape(shape)

    #         # 가우시안 필터 적용
    #         data=gaussian_filter(data)

    #         # # 그림그리기
    #         # if cnt_dt.year == 2021:
    #         #     data2=np.where(mask0!=1,np.nan,data)
    #         #     # TODO: 그림그리기
    #         #     figure_fn=f'{variable}_{cnt_dt.strftime("%Y%m%d")}.png'
    #         #     title=f'MODIS {variable} ({cnt_dt.strftime("%Y%m%d")})'
    #         #     figure_vars(lat,lon,data2,variable=variable,title=title)
    #         #     plt.savefig(f'{figure_save_dir2}/{figure_fn}',bbox_inches='tight')

    #         # 1d => 2d로
    #         lons, lats = np.meshgrid(lon,lat)

    #         # 재격자화하기
    #         goci_lat, goci_lon, reg_data = regrid_data(lat,lon,data)
    #         _, _, mask = regrid_data(lat,lon,mask)

    #         #target area 범위 자르기
    #         goci_lon=goci_lon[3740:4120,4020:4720]
    #         goci_lat=goci_lat[3740:4120,4020:4720]
    #         reg_data=reg_data[3740:4120,4020:4720]
    #         mask=mask[3740:4120,4020:4720]

    #         # 마스크 적용
    #         mask=np.where(np.isnan(mask),True,False)
    #         reg_data=np.where(mask==True,np.nan,reg_data)
    #         reg_data=np.where(goci_mask==True,np.nan,reg_data)

    #         # 데이터저장
    #         np.save(f'{data_save_dir}/{data_save_fn}',reg_data)

    #         if cnt_dt.year == 2021:
    #             # TODO: 그림그리기
    #             figure_fn=f'{variable}_{cnt_dt.strftime("%Y%m%d")}.png'
    #             title=f'MODIS {variable} ({cnt_dt.strftime("%Y%m%d")})'
    #             figure_vars(goci_lat,goci_lon,reg_data,variable=variable,title=title)
    #             plt.savefig(f'{figure_save_dir}/{figure_fn}',bbox_inches='tight')

    #         del reg_data, data,goci_lon,goci_lat
    #     del all_data

    #
    goci_lat = np.load(f"../output/latlon/goci_lat.npy")
    goci_lon = np.load(f"../output/latlon/goci_lon.npy")
    goci_mask = np.load(f"../output/latlon/goci_mask.npy")
    for year in np.arange(2012, 2022):
        print(year)
        dt_range = create_dt_range(year)
        all_data = []
        for cnt_dt in dt_range:
            cnt_data = np.load(
                f'{data_save_dir}/{variable}_{cnt_dt.strftime("%Y%m%d")}.npy'
            )
            cnt_data = np.where(goci_mask == True, np.nan, cnt_data)
            all_data.append(cnt_data)
        all_data = np.array(all_data)
        print(all_data.shape)
        np.save(f"{data_save_dir}/{variable}_{year}.npy", all_data)
        figure_fn = f"{variable}_{cnt_dt.year}.png"
        title = f"MODIS {variable} ({cnt_dt.year})"
        figure_vars(
            goci_lat,
            goci_lon,
            np.nanmean(all_data, axis=0),
            variable=variable,
            title=title,
        )
        plt.savefig(f"{figure_save_dir}/{figure_fn}", bbox_inches="tight")
        del all_data, cnt_data

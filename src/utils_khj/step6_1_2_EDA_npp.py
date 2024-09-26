import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib
from utils.visualization import figure_basemap, figure_histogram, basemap_namhae, basemap_cmap_norm
from utils.data_loader import create_dt_range


if __name__ == "__main__":
    # 지도에 그려보기
    font_size=24
    matplotlib.rcParams.update({'font.size': font_size})
    # plt.rcParams["font.family"] = 'DejaVu Sans' #  DejaVu Sans
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams['axes.unicode_minus'] = False
    matplotlib.rcParams["figure.facecolor"]='white'

    #
    figure_save_path='../figure/EDA'

    target='npp'

    def interpolate_timeseries(data):
        #FIXME: (전처리) 앞뒤 평균 시계열 보간
        data_avg=(data[2:]+data[:-2])/2
        data[1:-1]=np.where(np.isnan(data[1:-1]),data_avg,data[1:-1])
        return data

    all_data=[]
    for year in np.arange(2012,2022):
        print(year)
        dt_range=create_dt_range(year)
        # 데이터 읽기
        lat=np.load('../output/latlon/npp_lat.npy')
        lon=np.load('../output/latlon/npp_lon.npy')
        label='NPP $(mgC/m^2/day)$'
        vmax=3000
        lon,lat = np.meshgrid(lon,lat)
        data=np.load(f'../output/interpolate/{target}/{target}_{year}.npy')
        all_data.append(data)
    all_data=np.array(all_data)


    # 2.29제거한 날짜 생성
    all_dt_range=pd.date_range(datetime(2012,1,1),datetime(2021,12,31),freq='D')
    all_dt_range=all_dt_range[~((all_dt_range.month==2)&(all_dt_range.day==29))]


    #
    shape = all_data.shape


    # 연평균 - 표준편차v1
    avg_chl=np.nanmean(all_data,axis=0)
    chl_std=np.nanstd(avg_chl.reshape(-1,shape[2],shape[3]),axis=0)
    figure_basemap(lat,lon,chl_std, vmax=1000, title='Standard deviation',label=label, cmap='rainbow',applyNorm=False)
    plt.savefig(f'{figure_save_path}/{target}_std_map_v1',bbox_inches='tight')

    #변동계수(CV, Coefficient of Variation, 변동 지수)= 표준편차/평균
    chl_std=np.nanstd(avg_chl.reshape(-1,shape[2],shape[3]),axis=0)
    chl_mean=np.nanmean(avg_chl.reshape(-1,shape[2],shape[3]),axis=0)
    figure_basemap(lat,lon,chl_std/chl_mean, vmax=0.4, title='Coefficient of Variation',
                label=label, cmap='rainbow',applyNorm=False)
    plt.savefig(f'{figure_save_path}/{target}_cv_map_v1',bbox_inches='tight')

    # 평균
    chl_mean=np.nanmean(avg_chl.reshape(-1,shape[2],shape[3]),axis=0)
    figure_basemap(lat,lon,chl_mean, vmax=3000, title='Mean',label=label, cmap='jet',applyNorm=False)
    plt.savefig(f'{figure_save_path}/{target}_mean_map_v1',bbox_inches='tight')


    # 히스토그램 그려보기
    font_size=18
    matplotlib.rcParams.update({'font.size': font_size})

    dt_range=np.load(f'../output/8day_data/dt_range.npy')
    dt_range=pd.DatetimeIndex(dt_range)
    # (1) 전체데이터
    all_chl = all_data.reshape(-1,shape[2],shape[3])
    mask=~np.isnan(all_chl)
    all_chl2=all_chl[mask]
    counts, bins = np.histogram(all_chl2, bins=50,range=[0,3000])
    figure_histogram(bins,counts,xlabel='NPP(net primary productivity)',ylabel='rate(%)',font_size=15)
    plt.xticks(np.arange(0,3001,500))
    plt.savefig(f'{figure_save_path}/{target}_histogram_monthAll',bbox_inches='tight')

    # (2) 1,7월 동시에 표현하기
    matplotlib.rcParams.update({'font.size': font_size})
    plt.figure(figsize=(10,6))
    plt.grid(True,color='lightgray', zorder=1)
    # 1월 
    all_chl = all_chl.reshape(-1,shape[2],shape[3])
    all_chl2 = all_chl[dt_range.month==1]
    mask=~np.isnan(all_chl2)
    all_chl2=all_chl2[mask]
    counts, bins = np.histogram(all_chl2, bins=50,range=[0,3000])
    plt.hist(bins[:-1], bins, weights=counts/sum(counts)*100, edgecolor='black',linewidth=0.8, 
            zorder=2,color='b', alpha=0.5, label='January(winter)')

    # 5월 
    all_chl = all_chl.reshape(-1,shape[2],shape[3])
    all_chl2 = all_chl[dt_range.month==5]
    mask=~np.isnan(all_chl2)
    all_chl2=all_chl2[mask]
    counts, bins = np.histogram(all_chl2, bins=50,range=[0,3000])
    plt.hist(bins[:-1], bins, weights=counts/sum(counts)*100, edgecolor='black',linewidth=0.8, 
    zorder=2,color='g', alpha=0.5, label='May(spring)')

    plt.xticks(np.arange(0,3001,500))
    plt.xlabel('NPP(net primary productivity)')
    plt.ylabel('rate(%)')
    plt.tight_layout()
    plt.legend(fontsize=font_size+4)
    plt.savefig(f'{figure_save_path}/{target}_histogram_month(1,5)',bbox_inches='tight')


    # 시계열
    plt.figure(figsize=(10,6))
    # plt.title('The entire study area')
    plt.plot(dt_range[dt_range.year==2021],np.nanmean(all_data,axis=(0,2,3)),color='black')
    plt.grid()
    plt.xlabel('Time')
    plt.ylabel('NPP $(mgC/m^2/day)$')
    plt.tight_layout()
    plt.savefig(f'{figure_save_path}/{target}_time_series',bbox_inches='tight')



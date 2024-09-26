import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib
from utils.data_loader import read_chl,speckle_removal,isin_data,create_dt_range


if __name__ == "__main__":
    # 지도에 그려보기
    font_size=24
    matplotlib.rcParams.update({'font.size': font_size})
    plt.rcParams["font.family"] = 'Times New Roman'
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams['axes.unicode_minus'] = False
    matplotlib.rcParams["figure.facecolor"]='white'

    #
    figure_dir='../figure/8day_data'
    data_save_dir='../output/8day_data'


    years=np.arange(2012,2022)
    all_data=dict()  

    # 1. npp 불러오기
    all_data['npp']=[]
    for year in years:
        print(year)
        data=np.load(f'../output/regrid_data/npp/npp_{year}.npy')
        all_data['npp'].append(data)
        del data
    all_data['npp']=np.array(all_data['npp'])   

    # 시각화 확인
    plt.figure(figsize=(15,5))
    plt.plot(np.nanmean(all_data['npp'],axis=(0,2,3)))


    # 2. 다른 인자 8일자료로 만들기

    def interpolate_timeseries(data):
        #FIXME: (전처리) 앞뒤 평균 시계열 보간
        data_avg=(data[2:]+data[:-2])/2
        data[1:-1]=np.where(np.isnan(data[1:-1]),data_avg,data[1:-1])
        return data


    variables=['par','poc','Kd_490','sst','chl']

    for var in variables:
        print(var)
        all_data[var]=[]
        for year in np.arange(2012,2022):
            print(year)
            dt_range=create_dt_range(year)
            if var == 'chl':
                data=np.load(f'../output/interpolate/{var}/{var}_{year}.npy')
                data = interpolate_timeseries(data)
            else:
                data=np.load(f'../output/regrid_data/{var}/{var}_{year}.npy')

            #2월 29일 제거하기
            if len(dt_range)>365:
                idxs=dt_range!=datetime(year,2,29)
                data=data[idxs]
                dt_range2=dt_range[idxs]

            # 8일 간격으로 만들기
            nan_arr=np.ones((3,380,700))*np.nan
            data=np.concatenate([data,nan_arr],axis=0)
            data=np.nanmean(data.reshape(46,8,380,700),axis=1)

            all_data[var].append(data)
        all_data[var]=np.array(all_data[var])   

        print(all_data[var].shape)
        # 시각화 확인
        plt.figure(figsize=(15,5))
        plt.plot(np.nanmean(all_data[var],axis=(0,2,3)))



    # 상관관계
    avg_chl=np.nanmean(all_data['chl'].reshape(-1,380,700),axis=(1,2))
    for var in variables:
        avg_data=np.nanmean(all_data[var].reshape(-1,380,700),axis=(1,2))

        mask=~(np.isnan(avg_chl) | np.isnan(avg_data))
        corr=np.corrcoef(avg_chl[mask],avg_data[mask])[0,1]
        print(var, corr)


    # 데이터 저장
    for var in variables + ['npp']:
        print(f'save: {var}')
        np.save(f'{data_save_dir}/{var}_8day.npy', all_data[var])


    all_dt_range=[]
    for year in np.arange(2012,2022):
        dt_range=create_dt_range(year)
        #2월 29일 제거하기
        if len(dt_range)>365:
            idxs=dt_range!=datetime(year,2,29)
            dt_range=dt_range[idxs]
        dt_range=dt_range[::8]
        all_dt_range.append(dt_range)
    all_dt_range=np.concatenate(all_dt_range,axis=0)
    len(all_dt_range)
    np.save(f'{data_save_dir}/dt_range.npy', all_dt_range)
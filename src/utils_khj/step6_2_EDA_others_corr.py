import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from utils.data_loader import read_chl,speckle_removal,isin_data,create_dt_range


if __name__ == "__main__":
    # 지도에 그려보기
    font_size=20
    matplotlib.rcParams.update({'font.size': font_size})
    plt.rcParams["font.family"] = 'DejaVu Sans'   #  DejaVu Sans, Times New Roman
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams['axes.unicode_minus'] = False
    matplotlib.rcParams["figure.facecolor"]='white'

    #
    figure_dir='../figure/EDA/corr'

    all_data=dict()
    variables=['par','poc','Kd_490','sst','chl']
    # variables=['par','poc','Kd_490','sst','chl','wv','wu','u','v','salt','rain']
    for var in variables:
        print(var)
        cnt_var=[]
        for year in np.arange(2012,2022):
            dt_range=create_dt_range(year)
            # 데이터로드
            if var == 'chl':
                data=np.load(f'../output/interpolate/{var}/{var}_{year}.npy')
            elif var in ['wu','wv','rain']:
                data=np.load(f'../output/regrid_data/ecmwf/{var}_{year}.npy')
            elif var in ['u','v','salt']:
                data=np.load(f'../output/regrid_data/glorys/{var}_{year}.npy')
            else:
                data=np.load(f'../output/regrid_data/{var}/{var}_{year}.npy')
            #2월 29일 제거하기
            if len(dt_range)>365:
                idxs=dt_range!=datetime(year,2,29)
                data=data[idxs]
            cnt_var.append(data)
        cnt_var=np.array(cnt_var)
        all_data[var]=cnt_var
        

    # 2.29제거한 날짜 생성
    dt_range=pd.date_range(datetime(2012,1,1),datetime(2021,12,31),freq='D')
    dt_range=dt_range[~((dt_range.month==2)&(dt_range.day==29))]

    # 상관계수 구하는 함수
    def get_corr(ans,pred):
        pred=np.array(pred).reshape(-1,); ans=np.array(ans).reshape(-1,)
        drop_mask = np.isnan(pred) | np.isnan(ans)
        pred = pred[~drop_mask]
        ans = ans[~drop_mask]
        corr=np.corrcoef(ans,pred)[0,1]
        return corr


    # 1.1 격자별로 corr 구하기
    df = pd.DataFrame(index=variables, columns=variables)
    for var1 in variables:
        for var2 in variables:
            # 이미 값이 채워져 있으면 넘기기
            if np.isnan(df.loc[var1,var2]) == False:
                continue
            # 이미 값이 채워져 있으면 넘기기
            if np.isnan(df.loc[var2,var1]) == False:
                continue
            # 같은 변수끼리는 상관계수 1로 채우기
            if var1 == var2:
                df.loc[var1,var2]=1
                continue
            corr = get_corr(all_data[var1].reshape(-1,),all_data[var2].reshape(-1,))
            df.loc[var1,var2] = corr
            print(f'{var1} - {var2}: {corr}')
    # 결과 저장
    df.to_csv(f'{figure_dir}/corr_eachGrid.csv')
    # heatmap 그리기
    df = pd.read_csv(f'{figure_dir}/corr_eachGrid.csv', index_col='fts')
    # figure
    plt.figure(figsize=(12,10))
    sns.heatmap(df, annot=True, fmt='.2f', vmin=-1, vmax=1, cmap='coolwarm')
    plt.savefig(f'{figure_dir}/corr_eachGrid.png', bbox_inches='tight')


    # 필요한 입력자료만 그리기
    fts = ['par', 'poc', 'Kd_490', 'sst', 'chl']
    renamer = {'par':'PAR', 'poc':'POC', 'Kd_490':'Kd490', 'sst':'SST', 'chl':'Chl-a'}
    df.index.name = 'Feature'
    df = df.loc[fts,fts].copy()
    df = df.rename(columns=renamer, index=renamer)
    # figure
    plt.figure(figsize=(12,10))
    sns.heatmap(df, annot=True, fmt='.2f', vmin=-1, vmax=1, cmap='coolwarm')
    plt.savefig(f'{figure_dir}/corr_eachGrid2.png', bbox_inches='tight')


    # 1.2 일평균 corr 구하기
    df = pd.DataFrame(index=variables, columns=variables)
    for var1 in variables:
        for var2 in variables:
            # 이미 값이 채워져 있으면 넘기기
            if np.isnan(df.loc[var1,var2]) == False:
                df.loc[var2,var1] = df.loc[var1,var2]
                continue
            # 이미 값이 채워져 있으면 넘기기
            if np.isnan(df.loc[var2,var1]) == False:
                df.loc[var1,var2] = df.loc[var2,var1]
                continue
            # 같은 변수끼리는 상관계수 1로 채우기
            if var1 == var2:
                df.loc[var1,var2]=1
                continue
            corr = get_corr(np.nanmean(all_data[var1],axis=(2,3)).reshape(-1,),np.nanmean(all_data[var2],axis=(2,3)).reshape(-1,))
            df.loc[var1,var2] = corr
            print(f'{var1} - {var2}: {corr}')
    df.to_csv(f'{figure_dir}/corr_gridMean_daily.csv')
    # figure
    plt.figure(figsize=(12,10))
    sns.heatmap(df, annot=True, fmt='.2f', vmin=-1, vmax=1, cmap='coolwarm')
    plt.savefig(f'{figure_dir}/corr_gridMean_daily.png', bbox_inches='tight')

    # 1.3 군집별 corr 구하기
    cluster = np.load('/home/heejun/project/2023/RND_chlorophyll/1_data_preprocessing/output/clustering/timeseries_kmeans/cluster.npy')
    i = 0
    df = pd.DataFrame(index=variables, columns=variables)
    for var1 in variables:
        for var2 in variables:
            # 이미 값이 채워져 있으면 넘기기
            if np.isnan(df.loc[var1,var2]) == False:
                df.loc[var2,var1] = df.loc[var1,var2]
                continue
            # 이미 값이 채워져 있으면 넘기기
            if np.isnan(df.loc[var2,var1]) == False:
                continue
            # 같은 변수끼리는 상관계수 1로 채우기
            if var1 == var2:
                df.loc[var1,var2]=1.0
                continue
            corr = get_corr(all_data[var1][:,:,cluster==i].reshape(-1,),all_data[var2][:,:,cluster==i].reshape(-1,))
            df.loc[var1,var2] = corr
            print(f'{var1} - {var2}: {corr}')
    df.to_csv(f'{figure_dir}/corr_eachGrid_group{i}.csv')
    # figure
    plt.figure(figsize=(12,10))
    sns.heatmap(df, annot=True, fmt='.2f', vmin=-1, vmax=1, cmap='coolwarm')
    plt.savefig(f'{figure_dir}/corr_eachGrid_group{i}.png', bbox_inches='tight')


    # 3. 시계열 그래프
    all_data['chl'].shape

    monthly_data=dict()
    for var in variables:
        print(var)
        data=[]
        for year in np.arange(2012,2022):
            for month in np.arange(1,13):
                dt_idx=(dt_range.year==year)&(dt_range.month==month)
                data.append(np.nanmean(all_data[var].reshape(3650,380,700)[dt_idx,:,:]))
        monthly_data[var]=np.array(data)


    font_size=18
    matplotlib.rcParams.update({'font.size': font_size})
    renamer = {'par':'PAR', 'poc':'POC', 'Kd_490':'Kd490', 'sst':'SST', 'chl':'Chl-a'}
    yticks = {'par':'PAR $(E/m^2/day)$', 'poc':'POC $(mg/m^3)$', 'Kd_490':'Kd490 $(m^{-1})$', 'sst':'SST (°C)', 'chl':'Chl-a $(mg/m^3)$'}
    for var in ['poc','Kd_490','sst','par']:
        fig, ax1 = plt.subplots(figsize=(16,4))
        line1 = ax1.plot(monthly_data[var], label=renamer[var], color='blue', marker='o', markersize=3.5)
        ax1.set_xlabel('Time(Year)')
        ax1.set_ylabel(yticks[var])
        plt.grid(True, axis='x')
        ax2 = ax1.twinx()
        line2 = ax2.plot(monthly_data['chl'], label='Chl-a', color='red', marker='o', markersize=3.5, linestyle = '--')
        ax2.set_ylabel(yticks['chl'])
        lines = line1 + line2
        labels= [l.get_label() for l in lines]
        plt.tight_layout()
        plt.legend(lines, labels, loc='upper right')
        plt.xticks(np.arange(0,120,12), np.arange(2012,2022))
        plt.savefig(f'{figure_dir}/timeSeries_chl({var}).png')

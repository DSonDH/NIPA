import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib
from utils.visualization import figure_basemap,basemap_namhae,make_axes_locatable
from utils.data_loader import create_dt_range
import matplotlib.dates as mdates


if __name__ == "__main__":
    year=2021
    output_save_dir=f'../output/clustering/timeseries_kmeans'

    lat=np.load(f'../output/latlon/goci_lat.npy', allow_pickle=True) 
    lon=np.load(f'../output/latlon/goci_lon.npy', allow_pickle=True) 
    chl_a=np.load(f'../output/interpolate/chl/chl_{year}.npy', allow_pickle=True) 
    mask=np.where(np.nansum(chl_a,axis=0)==0,True,False)


    #FIXME: (전처리) 앞뒤 평균 시계열 보간
    chl_mean=(chl_a[2:]+chl_a[:-2])/2
    chl_a[1:-1]=np.where(np.isnan(chl_a[1:-1]),chl_mean,chl_a[1:-1])
    print(chl_a.shape)
    del chl_mean

    # #FIXME: (전처리) 이동평균(moving average) 안하기!!!!
    # def moving_avg(data,window):
    #     df=pd.DataFrame(data)
    #     df=df.rolling(window, min_periods=4).mean()  #TODO:
    #     result=df.to_numpy().reshape(-1,) 
    #     return result
    # chl_a=moving_avg(chl_a.reshape(chl_a.shape[0],-1),window=7) #3주
    # chl_a=chl_a.reshape(-1,380,700)
    # chl_a=chl_a.astype(np.float32)
    # print(chl_a.shape)

    chl_a=chl_a.reshape(chl_a.shape[0],-1).T
    chl_a=np.where(np.isnan(chl_a),-1,chl_a)   #TODO: 결측값채우기




    # # 분석1. k-means 클러스터링
    # from sklearn.cluster import KMeans
    # from sklearn.metrics import silhouette_score
    # silhouette_scores =[]  #실루엣 분석
    # sse = []   #엘보우 방법
    # k_groups=np.arange(3,7)
    # for k in k_groups:
    #     if f'kmeans_k{k}.h5' in listdir(output_save_dir):
    #         print(f'kmeans_k{k}.h5 already exist')
    #         continue
    #     print('k:',k)
    #     kmeans = KMeans(n_clusters = k)     
    #     kmeans.fit(chl_a)
    #     silhouette_scores .append(silhouette_score(chl_a, kmeans.labels_))
    #     sse.append(kmeans.inertia_)
    #     # 모델 저장
    #     joblib.dump(kmeans, f'{output_save_dir}/kmeans_k{k}.h5') 

    # # 점수도 저장
    # np.save(f'{output_save_dir}/silhouette_scores.npy',silhouette_scores)
    # np.save(f'{output_save_dir}/elbow_scores.npy',sse)


    # ##
    # silhouette_scores=np.load(f'{output_save_dir}/silhouette_scores.npy')
    # sse=np.load(f'{output_save_dir}/elbow_scores.npy')
    # plt.figure(figsize = (10, 8))
    # plt.bar(k_groups, silhouette_scores)
    # plt.xlabel('Number of clusters')
    # plt.ylabel('silhouette score(i)')
    # plt.tight_layout()
    # plt.savefig(f'{output_save_dir}/k-means_silhouette',bbox_inches='tight')

    # plt.figure(figsize = (10, 8))
    # plt.bar(k_groups, sse)
    # plt.xlabel('Number of clusters')
    # plt.ylabel('elbow method')
    # plt.tight_layout()
    # plt.savefig(f'{output_save_dir}/k-means_elbow',bbox_inches='tight')


    #
    # 군집화 결과 확인하기
    k=4
    all_chl=np.load(f'{output_save_dir}/all_chl.npy')
    avg_chl0 = np.nanmean(all_chl, axis=0)
    kmeans = joblib.load(f'{output_save_dir}/kmeans_k{k}.h5') 
    centers = kmeans.cluster_centers_   # 각 cluster의 centroid
    cluster = kmeans.labels_   # 라벨을 1~7로 지어주기 위해 1을 더함
    # 결측 라벨 제거
    temp=cluster[0]
    cluster=np.where(cluster==cluster[0],np.nan,cluster)
    cluster=np.where(cluster==k-1,temp,cluster)
    k=k-1
    medians=[]
    for i in range(k):
        median5=np.nanpercentile(avg_chl0.reshape(365,-1)[:,cluster==i],[55])[0]
        medians.append(median5)
    print(np.round(medians,3))



    # 컬러바 만들기
    from matplotlib.colors import ListedColormap
    # color=['#2B82B9','#D6191C','#9800CB','#F0B32F','#AADCA3'][:k]  # k=6
    color=['#D6191C','#2B82B9','#AADCA3','#F0B32F','#9800CB'][:k]  # k=3
    cm = ListedColormap(color)
    from_list = matplotlib.colors.LinearSegmentedColormap.from_list
    cm = from_list(None,cm(range(0,k)), k)

    dt_range=pd.date_range(datetime(2021,1,1,0,0),datetime(2021,12,31,0,0),freq='D')
    def time_series_plot(data, iter):
        fig, ax = plt.subplots(iter, 1)
        fig.set_size_inches(15, 15)
        for i in range(iter):
            ax[i].grid(linestyle=':')
            ax[i].plot(dt_range,data[i], color=color[i % len(color)])
            ax[i].set_ylim([-2, 5])
        plt.savefig(f'{output_save_dir}/k-means_k{k}_time_series',bbox_inches='tight')
        plt.show()
    time_series_plot(centers, centers.shape[0])

    # 군집화 그룹 지도에 그리기
    def map_plot(cluster, mask):
        plt.figure(figsize = (15, 15))
        flatten= cluster
        flatten=flatten.reshape(380,700)
        flatten=np.ma.MaskedArray(flatten,mask=mask)
        font_size=24
        # 그림
        matplotlib.rcParams.update({'font.size': font_size})
        fig = plt.figure(figsize=(15,15),facecolor='white')
        m = basemap_namhae()
        x,y = m(lon, lat)
        pcm = m.pcolormesh(x,y,flatten,cmap=cm,vmin=0,vmax=k)
        ax = plt.gca()
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        plt.clim(-0.5, k-0.5)
        cb=plt.colorbar(pcm,cax=cax,ticks=np.arange(k),label='Group')
        plt.savefig(f'{output_save_dir}/kmeans_k{k}_map',bbox_inches='tight')
        plt.show()
    map_plot(cluster, mask)
    print('cluster:',np.unique(cluster))


    #FIXME: (전처리) 이동평균(moving average)
    def moving_avg(data,window):
        data=data.reshape(data.shape[0],-1)
        df=pd.DataFrame(data)
        df=df.rolling(window, min_periods=2).mean()  #TODO:
        result=df.to_numpy().reshape(-1,) 
        result=result.reshape(-1,380,700)
        return result
    all_chl=all_chl.reshape(-1,380,700)
    all_chl=moving_avg(all_chl,window=21) #3주

    # 그룹별로 시계열 그래프 그리기
    all_chl=all_chl.reshape(10,365,380,700)
    cluster=cluster.reshape(380,700)
    # 평균
    avg_chl0 = np.nanmean(all_chl, axis=0)
    avg_chl1 = np.nanmean(all_chl[:5], axis=0)
    avg_chl2 = np.nanmean(all_chl[5:], axis=0)
    std_chl0 = np.nanstd(all_chl,axis=0)

    # avg_chl0=moving_avg(avg_chl0,window=21) #3주
    # avg_chl1=moving_avg(avg_chl1,window=21) #3주
    # avg_chl2=moving_avg(avg_chl2,window=21) #3주

    font_size=15
    matplotlib.rcParams.update({'font.size': font_size})
    dt_range=create_dt_range(2021)
    for i in range(k):
        plt.figure(figsize=(8,5),facecolor='white')
        # 평균
        data0=np.nanmean(avg_chl0[:,cluster==i],axis=1)
        data1=np.nanmean(avg_chl1[:,cluster==i],axis=1)
        data2=np.nanmean(avg_chl2[:,cluster==i],axis=1)
        median5=np.nanpercentile(data0,[55])[0]
        median10=np.nanpercentile(data0,[60])[0]
        mean=np.nanmean(data0)
        title='Group {} \n (median+5%) {:.2f} / (mean) {:.2f}'.format(i,median5,mean)
        # # 표준편차
        std0=np.nanstd(avg_chl0[:,cluster==i],axis=1)
        # #신뢰구간 90% 신뢰구간
        ci = 1.64 * std0 / data0
        # plt.gca().set_facecolor(color[i])
        # plt.gca().patch.set_alpha(0.4)
        plt.title(title)
        plt.plot(dt_range,data1, ':', color='black')
        plt.plot(dt_range,data2, '--', color='black')
        plt.plot(dt_range,data0, '-', color='black',linewidth=3)
        # plt.fill_between(dt_range, (data0-ci), (data0+ci), color=color[i],alpha=0.5)
        dateFmt = mdates.DateFormatter('%b')
        plt.gca().xaxis.set_major_formatter(dateFmt)
        plt.savefig(f'{output_save_dir}/kmeans_k{k}_timeSeries_group{i}.png',bbox_inches='tight')


    # 전체구역에 대한 시계열 그래프 그리기
    data0=np.nanmean(avg_chl0,axis=(1,2))
    data1=np.nanmean(avg_chl1,axis=(1,2))
    data2=np.nanmean(avg_chl2,axis=(1,2))
    median5=np.nanpercentile(data0,[55])[0]
    mean=np.nanmean(data0)
    plt.figure(figsize=(8,5),facecolor='white')
    title='Entire study area \n (median+5%) {:.2f} / (mean) {:.2f}'.format(median5,mean)
    plt.title(title)
    plt.plot(dt_range,data1, ':', color='black')
    plt.plot(dt_range,data2, '--', color='black')
    plt.plot(dt_range,data0, '-', color='black',linewidth=3)
    # plt.fill_between(dt_range, (data0-ci), (data0+ci), color=color[i],alpha=0.5)
    dateFmt = mdates.DateFormatter('%b')
    plt.gca().xaxis.set_major_formatter(dateFmt)
    plt.savefig(f'{output_save_dir}/allArea_timeSeries.png',bbox_inches='tight')
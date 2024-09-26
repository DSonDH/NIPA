import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
import scipy.interpolate
from mpl_toolkits.axes_grid1 import make_axes_locatable


if __name__ == "__main__":
    save_figure='../figure/study_area'

    # 지도에 그려보기
    font_size=24
    matplotlib.rcParams.update({'font.size': font_size})
    # plt.rcParams["font.family"] = 'Times New Roman'
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams['axes.unicode_minus'] = False
    matplotlib.rcParams["figure.facecolor"]='white'


    df = pd.read_csv('/home/heejun/share/data/average_sea_level.txt',sep=' ')
    print(df.shape)

    df = df[(df['Lon']>=126.8)&(df['Lon']<=128.9)]
    df = df[(df['Lat']>=33.9)&(df['Lat']<=35.2)]
    df = df[df['Depth']>=0]
    print(df.shape)

    # 연구해역 그리기
    fig = plt.figure(figsize=(15,15),facecolor='white')
    # 기본 map 생성
    lat_0,lon_0,urcrnrlat,llcrnrlat,llcrnrlon,urcrnrlon=34.525, 127.831, 35.106, 33.945, 126.839, 128.822,
    m = Basemap(projection='merc',lat_0=lat_0, lon_0=lon_0, resolution = 'h', 
                urcrnrlat=urcrnrlat, llcrnrlat=llcrnrlat, llcrnrlon=llcrnrlon, urcrnrlon=urcrnrlon)
    m.drawcoastlines()  
    m.drawcountries()  

    # 위경도 표시
    meridians = np.arange(110.,150.,0.5)
    m.drawmeridians(meridians,labels=[True,False,False,True],linewidth=0.1)
    parallels = np.arange(20.,50.,0.5)
    m.drawparallels(parallels,labels=[1,0,0,0],linewidth=0.1)

    x,y = m(df['Lon'].values, df['Lat'].values)

    xn = np.unique(x).shape[0]
    yn = np.unique(y).shape[0]

    # 격자로 만들기
    xi = np.linspace(x.min(), x.max(), xn)
    yi = np.linspace(y.min(), y.max(), yn)
    zi = scipy.interpolate.griddata((x, y), df['Depth'], (xi[None,:], yi[:,None]), method='linear')
    zi = np.where(zi<0, 0, zi)

    # 깊이 등고선으로
    xi, yi = np.meshgrid(xi, yi)
    pcm = m.contourf(xi, yi, zi, cmap='Blues')

    m.fillcontinents(color='lightgray')
    m.drawmapboundary()

    # # colorbar (version1)
    # ax = plt.gca()
    # divider = make_axes_locatable(ax)
    # cax = divider.append_axes("right", size="5%", pad=0.05)
    # cb=plt.colorbar(pcm, cax=cax, label='Depth')

    # colorbar (version2)
    ax = plt.gca()
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size="5%", pad=0.7)
    cb=plt.colorbar(pcm, cax=cax, orientation='horizontal', label='Depth')

    # 저장
    plt.tight_layout()
    plt.savefig(f'{save_figure}/[study_area] depth.png',bbox_inches='tight')
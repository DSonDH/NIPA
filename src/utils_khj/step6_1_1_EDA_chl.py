import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib
from utils.visualization import (
    figure_basemap,
    figure_histogram,
    basemap_namhae,
    basemap_cmap_norm,
)
from utils.data_loader import create_dt_range


if __name__ == "__main__":
    # 지도에 그려보기
    font_size = 24
    matplotlib.rcParams.update({"font.size": font_size})
    # plt.rcParams["font.family"] = 'DejaVu Sans' #  DejaVu Sans
    # plt.rcParams['font.family'] = 'NanumGothic'
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.facecolor"] = "white"

    #
    figure_save_path = "../figure/EDA"

    target = "chl"

    def interpolate_timeseries(data):
        # FIXME: (전처리) 앞뒤 평균 시계열 보간
        data_avg = (data[2:] + data[:-2]) / 2
        data[1:-1] = np.where(np.isnan(data[1:-1]), data_avg, data[1:-1])
        return data

    all_data = []
    for year in np.arange(2012, 2022):
        print(year)
        dt_range = create_dt_range(year)
        # 데이터 읽기
        lat = np.load("../output/latlon/goci_lat.npy")
        lon = np.load("../output/latlon/goci_lon.npy")
        label = "Chl-a $(mg/m^3)$"
        vmax = 10

        data = np.load(f"../output/interpolate/{target}/{target}_{year}.npy")
        data = interpolate_timeseries(data)
        # 2월 29일 제거하기
        if len(dt_range) > 365:
            idxs = dt_range != datetime(year, 2, 29)
            data = data[idxs]
            dt_range2 = dt_range[idxs]

        all_data.append(data)
    all_data = np.array(all_data)

    # 2.29제거한 날짜 생성
    all_dt_range = pd.date_range(datetime(2012, 1, 1), datetime(2021, 12, 31), freq="D")
    all_dt_range = all_dt_range[~((all_dt_range.month == 2) & (all_dt_range.day == 29))]

    #
    shape = all_data.shape

    # 연평균 - 표준편차v1
    avg_chl = np.nanmean(all_data, axis=0)
    chl_std = np.nanstd(avg_chl.reshape(-1, shape[2], shape[3]), axis=0)
    figure_basemap(
        lat,
        lon,
        chl_std,
        vmax=1,
        title="Standard deviation",
        cmap="rainbow",
        applyNorm=False,
    )
    plt.savefig(f"{figure_save_path}/{target}_std_map_v1", bbox_inches="tight")

    # #v2
    # chl_std=np.nanstd(avg_chl.reshape(-1,380,700),axis=0)
    # figure_basemap(lat,lon,chl_std, vmax=1, title='Standard deviation', cmap='rainbow',applyNorm=False,level=True)
    # plt.savefig(f'{figure_save_path}/{target}_std_map_v2',bbox_inches='tight')

    # 변동계수(CV, Coefficient of Variation, 변동 지수)= 표준편차/평균
    chl_std = np.nanstd(avg_chl.reshape(-1, shape[2], shape[3]), axis=0)
    chl_mean = np.nanmean(avg_chl.reshape(-1, shape[2], shape[3]), axis=0)
    figure_basemap(
        lat,
        lon,
        chl_std / chl_mean,
        vmax=1,
        title="Coefficient of Variation",
        cmap="rainbow",
        applyNorm=False,
    )
    plt.savefig(f"{figure_save_path}/{target}_cv_map_v1(vmax5)", bbox_inches="tight")

    # 평균
    chl_mean = np.nanmean(avg_chl.reshape(-1, shape[2], shape[3]), axis=0)
    figure_basemap(
        lat, lon, chl_mean, vmax=10, title="Mean", cmap="jet", applyNorm=True
    )
    plt.savefig(f"{figure_save_path}/{target}_mean_map_v1", bbox_inches="tight")

    # 히스토그램 그려보기
    font_size = 18
    matplotlib.rcParams.update({"font.size": font_size})

    # (1) 전체데이터
    all_chl = all_data.reshape(-1, shape[2], shape[3])
    mask = ~np.isnan(all_chl)
    all_chl2 = all_chl[mask]
    counts, bins = np.histogram(all_chl2, bins=50, range=[0, 5])
    figure_histogram(
        bins, counts, xlabel="Chl-a $(mg/m^3)$", ylabel="rate(%)", font_size=15
    )
    plt.xlim([0, 5])
    plt.xticks(np.arange(0, 5, 1))
    plt.savefig(f"{figure_save_path}/{target}_histogram_monthAll", bbox_inches="tight")

    # (2) 1,7월 동시에 표현하기
    matplotlib.rcParams.update({"font.size": font_size})
    plt.figure(figsize=(10, 6))
    plt.grid(True, color="lightgray", zorder=1)
    # 7월
    all_chl = all_chl.reshape(-1, shape[2], shape[3])
    all_chl2 = all_chl[all_dt_range.month == 1]
    mask = ~np.isnan(all_chl2)
    all_chl2 = all_chl2[mask]
    counts, bins = np.histogram(all_chl2, bins=50, range=[0, 5])
    plt.hist(
        bins[:-1],
        bins,
        weights=counts / sum(counts) * 100,
        edgecolor="black",
        linewidth=0.8,
        zorder=2,
        color="b",
        alpha=0.5,
        label="January(winter)",
    )
    # 1월
    all_chl = all_chl.reshape(-1, shape[2], shape[3])
    all_chl2 = all_chl[all_dt_range.month == 7]
    mask = ~np.isnan(all_chl2)
    all_chl2 = all_chl2[mask]
    counts, bins = np.histogram(all_chl2, bins=50, range=[0, 5])
    plt.hist(
        bins[:-1],
        bins,
        weights=counts / sum(counts) * 100,
        edgecolor="black",
        linewidth=0.8,
        zorder=2,
        color="r",
        alpha=0.5,
        label="July(summer)",
    )
    plt.xlim([0, 5])
    plt.xticks(np.arange(0, 5, 1))
    plt.xlabel("Chl-a $(mg/m^3)$")
    plt.ylabel("rate(%)")
    plt.tight_layout()
    plt.legend(fontsize=font_size + 4)
    plt.savefig(
        f"{figure_save_path}/{target}_histogram_month(1,7)", bbox_inches="tight"
    )

    # 시계열
    # FIXME: (전처리) 이동평균(moving average)
    def moving_avg(data, window):
        data = data.reshape(data.shape[0], -1)
        df = pd.DataFrame(data)
        df = df.rolling(window, min_periods=2).mean()  # TODO:
        result = df.to_numpy().reshape(
            -1,
        )
        return result

    avg_data = moving_avg(all_data.reshape(-1, 380, 700), window=21)  # 3주
    avg_data = avg_data.reshape(10, 365, 380, 700)
    avg_data = np.nanmean(avg_data, axis=(0, 2, 3))

    plt.figure(figsize=(10, 6))
    # plt.title('The entire study area')
    plt.plot(dt_range[dt_range.year == 2021], avg_data, color="black")
    plt.grid()
    plt.xlabel("Time")
    plt.ylabel(label)
    plt.tight_layout()
    plt.savefig(f"{figure_save_path}/{target}_time_series", bbox_inches="tight")

    # 연평균 그림

    months = np.arange(1, 13)
    fig = plt.figure(figsize=(40, 20), facecolor="white", sharex=True, sharey=True)
    plt.suptitle("Allyear", fontsize=font_size + 4)
    for iter, month in enumerate(months):
        #
        idx = all_dt_range.month.isin([month])
        cnt_avg = np.nanmean(all_chl[idx, :, :], axis=0)
        #
        fig.add_subplot(3, 4, iter + 1)
        m = basemap_namhae()
        x, y = m(lon, lat)
        norm = basemap_cmap_norm(vmax=10)
        pcm = m.pcolormesh(x, y, cnt_avg, cmap="jet", norm=norm)
    plt.savefig(f"{figure_save_path}/{target}_avg_Allmonth.png", bbox_inches="tight")

    fig, axes = plt.subplots(
        3, 4, figsize=(40, 20), facecolor="white", sharex=True, sharey=True
    )
    # 각각의 서브플롯에 대해 반복
    for iter, ax in enumerate(axes.flatten(), start=1):
        month = iter
        idx = all_dt_range.month.isin([month])
        cnt_avg = np.nanmean(all_chl[idx, :, :], axis=0)
        # 그림
        m = basemap_namhae()
        x, y = m(lon, lat)
        norm = basemap_cmap_norm(vmax=10)
        pcm = m.pcolormesh(x, y, cnt_avg, cmap="jet", norm=norm)

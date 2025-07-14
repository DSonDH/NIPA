import os
import pandas as pd
import joblib
import glob
import matplotlib.pyplot as plt
import matplotlib.font_manager
from mpl_toolkits.axes_grid1 import make_axes_locatable, ImageGrid
from matplotlib.colors import LogNorm
from mpl_toolkits.basemap import Basemap

from omegaconf import OmegaConf
import numpy as np
import copy

FONT_NAME = "Time_New_Roman"
fe = matplotlib.font_manager.FontEntry(
    # fname="/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    fname="/usr/share/fonts/nanum/NanumGothic.ttf",
    name=FONT_NAME,
)
matplotlib.font_manager.fontManager.ttflist.insert(0, fe)
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = FONT_NAME


def draw_tr_val_curve(cfg: OmegaConf, record: dict) -> None:
    line_width = 5
    font_size = 20
    legend_size = 18
    tick_size = 20
    weight = "bold"
    legend_loc = "upper right"

    fig, ax = plt.subplots(figsize=(13, 7), ncols=1, nrows=2, sharex=True)

    ax[0].plot(record["loss_tr"], label="train_loss", linewidth=line_width)
    ax[0].plot(record["loss_val"], label="val_loss", linewidth=line_width)
    # ax[2].plot(record["metric_tr"],label='val_score')
    ax[1].plot(record["metric_val"], label="val_score", linewidth=line_width)

    ax[0].set_ylabel("loss", fontsize=font_size, weight=weight)
    ax[0].yaxis.label.set_color("black")
    ax[0].legend(prop={"size": legend_size, "weight": weight}, loc=legend_loc)
    ax[0].yaxis.set_tick_params(labelsize=tick_size)

    ax[1].set_xlabel("epoch", fontsize=font_size, weight=weight)
    ax[1].set_ylabel("metric", fontsize=font_size, weight=weight)
    ax[1].yaxis.label.set_color("blue")
    ax[1].legend(prop={"size": legend_size, "weight": weight}, loc=legend_loc)
    ax[1].yaxis.set_tick_params(labelsize=tick_size)
    ax[1].xaxis.set_tick_params(labelsize=tick_size)

    plt.suptitle(
        f"Trial#{cfg.trial_number} {cfg.exp_name} {cfg.site}",
        fontsize=font_size,
        weight=weight,
    )
    plt.savefig(
        f"{cfg.params_save_dir}/loss_metric_plot.jpg",
    )
    plt.close()


def draw_sample_chla_images_135each(
    cfg: OmegaConf, gt_infer_or_None: dict, sampling_rate: int = 10
) -> None:
    if gt_infer_or_None is None:
        print("gt_infer_or_None is None, skipping sample image drawing.")
        return

    if not os.path.exists(f"./results/{cfg.exp_name}"):
        os.makedirs(f"./results/{cfg.exp_name}")

    # prepare objects for drawing
    gt = gt_infer_or_None["gt"]
    infer = gt_infer_or_None["infer"]
    times = gt_infer_or_None["times"]
    assert len(gt) == len(infer), "Ground truth and inference lengths do not match."

    y_org = joblib.load(f"./data/chla_interp_finished.pkl")
    _indices_org = pd.date_range(
        start=cfg.experiment_start_date,
        end=cfg.experiment_end_date,
        freq=cfg.time_interval,
        inclusive="left",
    )

    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)
    interval = 0.0025
    lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
    lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)
    lat_grid_dup = np.tile(lat_grid, (y_org.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (y_org.shape[1], 1))

    norm = LogNorm(vmin=0.01, vmax=20.0)  # vmin must be >0 for LogNorm
    parallels = np.arange(33.7, 34.8, 0.3)
    meridians = np.arange(125.75, 127.65, 0.5)
    fs = 20  # font size

    # Draw only inference (prediction) maps for D+1, D+3, D+5 separately,
    # with gt-based masking
    for i in range(0, gt.shape[0], sampling_rate):
        time_idx = times[i]
        time_YMD = time_idx.strftime("%Y-%m-%d")

        for idx_ax, day in enumerate([1, 3, 5]):
            tmp_infer = infer[i, idx_ax, ...]
            # tmp_gt = gt[i, idx_ax, ...]
            indices_org_future = time_idx + pd.Timedelta(day, unit="days")
            idx_org_tmp = _indices_org.get_loc(indices_org_future)
            tmp_gt_org = y_org[idx_org_tmp, :, :]

            nan_mask = np.isnan(tmp_gt_org)
            tmp_infer[nan_mask] = np.nan

            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(1, 1, 1)
            map = Basemap(
                projection="merc",
                llcrnrlat=np.nanmin(lat_grid_dup),
                urcrnrlat=np.nanmax(lat_grid_dup),
                llcrnrlon=np.nanmin(lon_grid_dup),
                urcrnrlon=np.nanmax(lon_grid_dup),
                resolution="h",
                ax=ax,
            )
            x, y = map(lon_grid_dup, lat_grid_dup)
            img = ax.pcolormesh(
                x,
                y,
                tmp_infer,
                norm=norm,
                cmap="jet",
                shading="auto",
            )
            map.drawcoastlines()
            map.drawcountries()
            map.fillcontinents(color="lightgray")
            ax.set_title(f"{time_YMD} Chl-a Prediction D+{day}", fontsize=fs + 2)

            map.drawparallels(
                parallels, labels=[1, 0, 0, 0], fontsize=fs, linewidth=0.1
            )
            map.drawmeridians(
                meridians, labels=[0, 0, 0, 1], fontsize=fs, linewidth=0.1
            )

            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.1)
            cb = fig.colorbar(img, cax=cax)
            cb.set_ticks([0.01, 0.1, 1, 5, 10, 15, 20])
            cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
            cb.ax.tick_params(labelsize=fs - 4)
            cb.set_label("Chl-a $(mg/m^3)$", fontsize=fs, weight="bold")

            plt.savefig(
                f"./results/{cfg.exp_name}/{cfg.site}_{time_idx}_inferD{day}.png"
            )
            plt.close()


def draw_sample_chla_images(
    cfg: OmegaConf, gt_infer_or_None: dict, sampling_rate: int = 10
) -> None:
    if gt_infer_or_None is None:
        print("gt_infer_or_None is None, skipping sample image drawing.")
        return

    if not os.path.exists(f"./results/{cfg.exp_name}"):
        os.makedirs(f"./results/{cfg.exp_name}")

    # prepare objects for drawing
    gt = gt_infer_or_None["gt"]
    infer = gt_infer_or_None["infer"]
    times = gt_infer_or_None["times"]
    assert len(gt) == len(infer), "Ground truth and inference lengths do not match."

    y_org = joblib.load(f"./data/chla_interp_finished.pkl")
    _indices_org = pd.date_range(
        start=cfg.experiment_start_date,
        end=cfg.experiment_end_date,
        freq=cfg.time_interval,
        inclusive="left",
    )

    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)
    interval = 0.0025
    lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
    lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)
    lat_grid_dup = np.tile(lat_grid, (y_org.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (y_org.shape[1], 1))

    norm = LogNorm(vmin=0.01, vmax=20.0)  # vmin must be >0 for LogNorm
    parallels = np.arange(33.7, 34.8, 0.3)
    meridians = np.arange(125.75, 127.65, 0.5)
    fs = 24  # font size
    n_cols = 3

    for i in range(0, gt.shape[0], sampling_rate):
        time_idx = times[i]
        print(f"Now drawing {time_idx}")

        # ======================= Create figure and axes =======================
        fig = plt.figure(figsize=(30, 15))
        grid = ImageGrid(
            fig,
            111,
            nrows_ncols=(2, n_cols),
            axes_pad=0.6,
            share_all=True,
            cbar_location="right",
            cbar_mode="single",
            cbar_size="3%",
            cbar_pad=0.3,
        )

        # 첫 행: 1, 3, 5일 infer 결과
        for idx_ax in range(n_cols):
            if idx_ax == 0:
                day = 1
            elif idx_ax == 1:
                day = 3
            elif idx_ax == 2:
                day = 5

            ax = grid[idx_ax]
            ax_gt = grid[idx_ax + n_cols]

            tmp_infer = infer[i, idx_ax, ...]
            tmp_gt = gt[i, idx_ax, ...]
            indices_org_future = time_idx + pd.Timedelta(day, unit=f"days")
            idx_org_tmp = _indices_org.get_loc(indices_org_future)
            tmp_gt_org = y_org[idx_org_tmp, :, :]

            nan_mask = np.isnan(tmp_gt_org)
            tmp_gt[nan_mask] = np.nan
            # tmp_gt = tmp_gt_org  # TODO FIXME for debugging
            tmp_infer[nan_mask] = np.nan

            # ========== Draw inference ==========
            map = Basemap(
                projection="merc",
                llcrnrlat=np.nanmin(lat_grid_dup),
                urcrnrlat=np.nanmax(lat_grid_dup),
                llcrnrlon=np.nanmin(lon_grid_dup),
                urcrnrlon=np.nanmax(lon_grid_dup),
                resolution="h",
                ax=ax,
            )
            x, y = map(lon_grid_dup, lat_grid_dup)
            img = ax.pcolormesh(
                x,
                y,
                tmp_infer,
                norm=norm,
                cmap="jet",
                shading="auto",
            )
            map.drawcoastlines()
            map.drawcountries()
            map.fillcontinents(color="lightgray")
            ax.set_title(f"Chl-a Prediction for D+{day}", fontsize=fs + 2)

            # ========== Draw ground truth ==========
            map_gt = Basemap(
                projection="merc",
                llcrnrlat=np.nanmin(lat_grid_dup),
                urcrnrlat=np.nanmax(lat_grid_dup),
                llcrnrlon=np.nanmin(lon_grid_dup),
                urcrnrlon=np.nanmax(lon_grid_dup),
                resolution="h",
                ax=ax_gt,
            )
            x_gt, y_gt = map_gt(lon_grid_dup, lat_grid_dup)
            img_gt = ax_gt.pcolormesh(
                x_gt,
                y_gt,
                tmp_gt,
                norm=norm,
                cmap="jet",
                shading="auto",
            )
            map_gt.drawcoastlines()
            map_gt.drawcountries()
            map_gt.fillcontinents(color="lightgray")
            ax_gt.set_title(f"Chl-a GT for D+{day}", fontsize=fs + 2)

            # Set shared x/y ticks for selected axes
            if idx_ax == 0:
                map.drawparallels(
                    parallels, labels=[1, 0, 0, 0], fontsize=fs, linewidth=0.1
                )
                map_gt.drawparallels(
                    parallels, labels=[1, 0, 0, 0], fontsize=fs, linewidth=0.1
                )
            map_gt.drawmeridians(
                meridians, labels=[0, 0, 0, 1], fontsize=fs, linewidth=0.1
            )

        cb = ax.cax.colorbar(img_gt)
        ax.cax.toggle_label(True)
        cb.set_ticks([0.01, 0.1, 1, 5, 10, 15, 20])
        cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
        cb.ax.tick_params(labelsize=fs)
        cb.set_label("Chl-a $(mg/m^3)$", fontsize=fs, weight="bold")

        # plt.suptitle(f"Chl-a Concentration: {time_idx}", fontsize=22)
        # plt.tight_layout()
        plt.savefig(f"./results/{cfg.exp_name}/{cfg.site}_{time_idx}.png")
        plt.close()


def draw_sample_RMSE_chla_images(
    cfg: OmegaConf, gt_infer_or_None: dict, sampling_rate: int = 10
) -> None:
    if gt_infer_or_None is None:
        print("gt_infer_or_None is None, skipping sample image drawing.")
        return

    if not os.path.exists(f"./results/{cfg.exp_name}"):
        os.makedirs(f"./results/{cfg.exp_name}")

    # prepare objects for drawing
    gt = gt_infer_or_None["gt"]
    infer = gt_infer_or_None["infer"]
    times = gt_infer_or_None["times"]
    assert len(gt) == len(infer), "Ground truth and inference lengths do not match."

    y_org = joblib.load(f"./data/chla_interp_finished.pkl")
    _indices_org = pd.date_range(
        start=cfg.experiment_start_date,
        end=cfg.experiment_end_date,
        freq=cfg.time_interval,
        inclusive="left",
    )

    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)
    interval = 0.0025
    lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
    lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)
    lat_grid_dup = np.tile(lat_grid, (y_org.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (y_org.shape[1], 1))

    norm = plt.Normalize(vmin=0, vmax=3.0)  # Even interval for RMSE visualization
    parallels = np.arange(33.7, 34.8, 0.3)
    meridians = np.arange(125.75, 127.65, 0.5)
    fs = 24  # font size
    n_cols = 3

    # Prepare to collect RMSE maps for global average
    rmse_maps = []
    for i in range(0, gt.shape[0], sampling_rate):

        # if i > sampling_rate * 1:  # TODO FIXME for debugging, remove later
        #     break

        time_idx = times[i]
        print(f"Now drawing {time_idx}")

        # ======================= Create figure and axes =======================
        fig = plt.figure(figsize=(30, 10))
        grid = ImageGrid(
            fig,
            111,
            nrows_ncols=(1, n_cols),
            axes_pad=0.6,
            share_all=True,
            cbar_location="right",
            cbar_mode="single",
            cbar_size="3%",
            cbar_pad=0.3,
        )

        # 첫 행: 1, 3, 5일 infer 결과
        for idx_ax in range(n_cols):
            if idx_ax == 0:
                day = 1
            elif idx_ax == 1:
                day = 3
            elif idx_ax == 2:
                day = 5

            ax = grid[idx_ax]

            tmp_infer = infer[i, idx_ax, ...]
            tmp_gt = gt[i, idx_ax, ...]
            indices_org_future = time_idx + pd.Timedelta(day, unit=f"days")
            idx_org_tmp = _indices_org.get_loc(indices_org_future)
            tmp_gt_org = y_org[idx_org_tmp, :, :]

            nan_mask = np.isnan(tmp_gt_org)
            tmp_gt[nan_mask] = np.nan
            tmp_infer[nan_mask] = np.nan

            # Calculate RMSE
            rmse_value = np.sqrt(np.nanmean((tmp_infer - tmp_gt) ** 2))
            rmse_map = np.abs(tmp_infer - tmp_gt)
            rmse_maps.append(rmse_map)

            # ========== Draw RMSE ==========
            map_rmse = Basemap(
                projection="merc",
                llcrnrlat=np.nanmin(lat_grid_dup),
                urcrnrlat=np.nanmax(lat_grid_dup),
                llcrnrlon=np.nanmin(lon_grid_dup),
                urcrnrlon=np.nanmax(lon_grid_dup),
                resolution="h",
                ax=ax,
            )
            x_rmse, y_rmse = map_rmse(lon_grid_dup, lat_grid_dup)
            # RMSE map: pixel-wise RMSE (here, just a scalar, so plot as text)
            img_rmse = ax.pcolormesh(
                x_rmse,
                y_rmse,
                rmse_map,
                cmap="jet",
                shading="auto",
                norm=norm,
            )
            map_rmse.drawcoastlines()
            map_rmse.drawcountries()
            map_rmse.fillcontinents(color="lightgray")
            ax.set_title(
                f"Chl-a Prediction for D+{day}\n(RMSE={rmse_value:.3f})",
                fontsize=fs + 2,
            )

            # Set shared x/y ticks for selected axes
            if idx_ax == 0:
                map_rmse.drawparallels(
                    parallels, labels=[1, 0, 0, 0], fontsize=fs, linewidth=0.1
                )
            map_rmse.drawmeridians(
                meridians, labels=[0, 0, 0, 1], fontsize=fs, linewidth=0.1
            )

        cb = ax.cax.colorbar(img_rmse)
        ax.cax.toggle_label(True)
        cb.set_ticks([0, 0.6, 1.2, 1.8, 2.4, 3.0])
        cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
        cb.ax.tick_params(labelsize=fs)
        cb.set_label("RMSE $(mg/m^3)$", fontsize=fs, weight="bold")

        plt.savefig(f"./results/{cfg.exp_name}/{cfg.site}_{time_idx}_rmse.png")
        plt.close()

    # global average RMSE
    assert len(rmse_maps) % 3 == 0
    items_1h = [rmse_maps[i] for i in range(len(rmse_maps)) if i % 3 == 0]
    items_3h = [rmse_maps[i] for i in range(len(rmse_maps)) if i % 3 == 1]
    items_5h = [rmse_maps[i] for i in range(len(rmse_maps)) if i % 3 == 2]

    global_rmse_1h = np.nanmean(items_1h)
    global_rmse_3h = np.nanmean(items_3h)
    global_rmse_5h = np.nanmean(items_5h)
    global_rmse_map_1h = np.nanmean(np.array(items_1h), axis=0)
    global_rmse_map_3h = np.nanmean(np.array(items_3h), axis=0)
    global_rmse_map_5h = np.nanmean(np.array(items_5h), axis=0)

    # Draw global average RMSE maps for 1d, 3d, 5d in a single row with one colorbar on the right
    global_rmse_maps = [
        (global_rmse_map_1h, global_rmse_1h, "1d"),
        (global_rmse_map_3h, global_rmse_3h, "3d"),
        (global_rmse_map_5h, global_rmse_5h, "5d"),
    ]
    fig = plt.figure(figsize=(30, 10))
    grid = ImageGrid(
        fig,
        111,
        nrows_ncols=(1, 3),
        axes_pad=0.6,
        share_all=True,
        cbar_location="right",
        cbar_mode="single",
        cbar_size="3%",
        cbar_pad=0.3,
    )
    img_global = None
    for idx, (rmse_map, rmse_scalar, label) in enumerate(global_rmse_maps):
        ax = grid[idx]
        map_global = Basemap(
            projection="merc",
            llcrnrlat=np.nanmin(lat_grid_dup),
            urcrnrlat=np.nanmax(lat_grid_dup),
            llcrnrlon=np.nanmin(lon_grid_dup),
            urcrnrlon=np.nanmax(lon_grid_dup),
            resolution="h",
            ax=ax,
        )
        x_global, y_global = map_global(lon_grid_dup, lat_grid_dup)
        img_global = ax.pcolormesh(
            x_global,
            y_global,
            rmse_map,
            cmap="jet",
            shading="auto",
            norm=norm,
        )
        map_global.drawcoastlines()
        map_global.drawcountries()
        map_global.fillcontinents(color="lightgray")
        ax.set_title(
            f"Chl-a Prediction for (D+{label})\n(RMSE={rmse_scalar:.3f})",
            fontsize=fs + 2,
        )
        if idx == 0:
            map_global.drawparallels(
                parallels, labels=[1, 0, 0, 0], fontsize=fs, linewidth=0.1
            )
        map_global.drawmeridians(
            meridians, labels=[0, 0, 0, 1], fontsize=fs, linewidth=0.1
        )
    cb = grid.cbar_axes[0].colorbar(img_global)
    cb.set_ticks([0, 0.6, 1.2, 1.8, 2.4, 3.0])
    cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    cb.ax.tick_params(labelsize=fs)
    cb.set_label(f"RMSE $(mg/m^3)$", fontsize=fs, weight="bold")
    plt.savefig(f"./results/{cfg.exp_name}/global_average_rmse_subplot.png")
    plt.close()


def draw_sample_scatter_chla_plot(
    cfg: OmegaConf, gt_infer_or_None: dict, sampling_rate: int = 10
) -> None:
    if gt_infer_or_None is None:
        print("gt_infer_or_None is None, skipping sample image drawing.")
        return

    if not os.path.exists(f"./results/{cfg.exp_name}"):
        os.makedirs(f"./results/{cfg.exp_name}")

    # prepare objects for drawing
    gt = gt_infer_or_None["gt"]
    infer = gt_infer_or_None["infer"]
    times = gt_infer_or_None["times"]
    assert len(gt) == len(infer), "Ground truth and inference lengths do not match."

    y_org = joblib.load(f"./data/chla_interp_finished.pkl")
    _indices_org = pd.date_range(
        start=cfg.experiment_start_date,
        end=cfg.experiment_end_date,
        freq=cfg.time_interval,
        inclusive="left",
    )

    fs = 24  # font size
    n_cols = 3
    counts = 300  # Number of bins for histogram
    max_value = 15
    x_range = (0.01, max_value)
    y_range = (0.01, max_value)

    # Prepare to collect maps for global average
    global_maps = []
    for i in range(0, gt.shape[0], sampling_rate):
        time_idx = times[i]
        print(f"Now drawing {time_idx}")

        fig, axes = plt.subplots(1, n_cols, figsize=(10 * n_cols, 8))
        if n_cols == 1:
            axes = [axes]

        for idx_ax in range(n_cols):
            if idx_ax == 0:
                day = 1
            elif idx_ax == 1:
                day = 3
            elif idx_ax == 2:
                day = 5

            tmp_infer = infer[i, idx_ax, ...]
            tmp_gt = gt[i, idx_ax, ...]
            indices_org_future = time_idx + pd.Timedelta(day, unit=f"days")
            idx_org_tmp = _indices_org.get_loc(indices_org_future)
            tmp_gt_org = y_org[idx_org_tmp, :, :]

            nan_mask = np.isnan(tmp_gt_org)
            tmp_gt[nan_mask] = np.nan
            tmp_infer[nan_mask] = np.nan

            # nan값 제외하고 scatter plot을 예측시간별로 그리기
            valid_mask = ~np.isnan(tmp_gt) & ~np.isnan(tmp_infer)
            tmp_gt_valid = tmp_gt[valid_mask]
            tmp_infer_valid = tmp_infer[valid_mask]

            global_maps.append((tmp_gt_valid, tmp_infer_valid))

            # 2D histogram (density scatter) instead of scatter
            hist_bins = counts
            cbar_min = 1
            cbar_max = counts
            cbar_fraction = 0.046  # FIXME:
            cbar_pad = 0.04  # FIXME:
            font_weight = "bold"
            font_size = fs
            xlabel = "Chl-a Ground Truth $(mg/m^3)$"
            ylabel = "Chl-a Prediction $(mg/m^3)$"

            data1 = tmp_gt_valid
            data2 = tmp_infer_valid

            ax = axes[idx_ax]

            # # Set log scale for both axes
            # ax.set_xscale("log")
            # ax.set_yscale("log")

            c1 = np.histogram2d(
                data1,
                data2,
                bins=hist_bins,
                range=[x_range, y_range],
            )
            # c1[0][c1[0] == 0] = np.nan  # TODO:FIXME:
            x2, y2 = np.meshgrid(c1[2], c1[1])

            cax = ax.pcolor(
                x2, y2, c1[0].T, cmap=plt.cm.jet, vmin=cbar_min, vmax=cbar_max
            )
            cbar = fig.colorbar(cax, ax=ax, fraction=cbar_fraction, pad=cbar_pad)
            cbar.set_label("Number of data", weight=font_weight, fontsize=font_size)
            ax.plot(x_range, y_range, "r", lw=1, alpha=1.0)
            ax.set_xlim(x_range)
            ax.set_ylim(y_range)
            ax.set_xlabel(xlabel, weight=font_weight, fontsize=font_size)
            ax.set_ylabel(ylabel, weight=font_weight, fontsize=font_size)
            ax.set_aspect("equal")

            # Trend line (linear regression)
            if len(tmp_gt_valid) > 1:
                coef = np.polyfit(tmp_gt_valid, tmp_infer_valid, 1)
                poly1d_fn = np.poly1d(coef)
                sign = "+" if coef[1] >= 0 else "-"
                x_vals = np.linspace(0, max_value, 100)
                ax.plot(
                    x_vals,
                    poly1d_fn(x_vals),
                    color="green",
                    linestyle="-",
                    label=f"Trend: y={coef[0]:.2f}x{sign}{coef[1]:.2f}",
                )
                # Correlation coefficient
                corr = np.corrcoef(tmp_gt_valid, tmp_infer_valid)[0, 1]

            # y=x line
            ax.plot(
                [0, max_value],
                [0, max_value],
                color="red",
                linestyle="--",
                label="y=x",
            )
            ax.set_xlim(0, max_value)
            ax.set_ylim(0, max_value)
            ax.set_xlabel("Chl-a Ground Truth $(mg/m^3)$", fontsize=fs)
            ax.set_ylabel("Chl-a Prediction $(mg/m^3)$", fontsize=fs)
            ax.set_title(
                f"Chl-a Prediction for D+{day} Correlation: {corr:0.3f}", fontsize=fs
            )
            # ax.legend(fontsize=fs)
            ax.tick_params(labelsize=fs)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(np.arange(0, max_value + 1, 5))
            ax.set_yticks(np.arange(0, max_value + 1, 5))
            ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))

        plt.tight_layout()
        plt.savefig(f"./results/{cfg.exp_name}/{cfg.site}_{time_idx}_scatter.png")
        plt.close()

    # Global average scatter plot
    # Draw global average scatter plots for each day (1, 3, 5) in subplots
    fig, axes = plt.subplots(1, n_cols, figsize=(10 * n_cols, 10))
    for idx_ax in range(n_cols):
        if idx_ax == 0:
            day = 1
        elif idx_ax == 1:
            day = 3
        elif idx_ax == 2:
            day = 5

        # Collect all gt/infer for this day across all samples
        gt_all = []
        infer_all = []
        for m in global_maps[idx_ax::n_cols]:
            gt_all.append(m[0])
            infer_all.append(m[1])

        global_gt = np.concatenate(gt_all)
        global_infer = np.concatenate(infer_all)
        valid_mask = ~np.isnan(global_gt) & ~np.isnan(global_infer)
        global_gt_valid = global_gt[valid_mask]
        global_infer_valid = global_infer[valid_mask]

        hist_bins = counts * 3  # TODO: 2
        x_range = (0.01, max_value)
        y_range = (0.01, max_value)
        cbar_min = 1
        cbar_max = counts * 3  # TODO: 2
        cbar_fraction = 0.046
        cbar_pad = 0.04
        font_weight = "bold"
        font_size = fs
        xlabel = "Chl-a Ground Truth $(mg/m^3)$"
        ylabel = "Chl-a Prediction $(mg/m^3)$"
        data1 = global_gt_valid
        data2 = global_infer_valid

        ax = axes[idx_ax]
        c1 = np.histogram2d(
            data1,
            data2,
            bins=hist_bins,
            range=[x_range, y_range],
        )
        x2, y2 = np.meshgrid(c1[2], c1[1])

        cax = ax.pcolor(x2, y2, c1[0].T, cmap=plt.cm.jet, vmin=cbar_min, vmax=cbar_max)
        cbar = fig.colorbar(cax, ax=ax, fraction=cbar_fraction, pad=cbar_pad)
        cbar.set_label("Number of data", weight=font_weight, fontsize=font_size)
        ax.plot(x_range, y_range, "r", lw=1, alpha=1.0)
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_xlabel(xlabel, weight=font_weight, fontsize=font_size)
        ax.set_ylabel(ylabel, weight=font_weight, fontsize=font_size)
        ax.set_aspect("equal")
        # Trend line (linear regression)
        if len(global_gt_valid) > 1:
            coef = np.polyfit(global_gt_valid, global_infer_valid, 1)
            poly1d_fn = np.poly1d(coef)
            sign = "+" if coef[1] >= 0 else "-"
            x_vals = np.linspace(0, max_value, 100)
            ax.plot(
                x_vals,
                poly1d_fn(x_vals),
                color="green",
                linestyle="-",
                label=f"Trend: y={coef[0]:.2f}x{sign}{coef[1]:.2f}",
            )
            # Correlation coefficient
            corr = np.corrcoef(global_gt_valid, global_infer_valid)[0, 1]

        ax.set_xlim(0, max_value)
        ax.set_ylim(0, max_value)
        ax.set_xlabel("Chl-a Ground Truth $(mg/m^3)$", fontsize=fs)
        ax.set_ylabel("Chl-a Prediction $(mg/m^3)$", fontsize=fs)
        ax.set_title(f"D+{day} 2023 Average Corr: {corr:.3f}", fontsize=fs)
        # ax.legend(fontsize=fs)
        ax.tick_params(labelsize=fs)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(np.arange(0, max_value + 1, 5))
        if idx_ax == 0:
            ax.set_yticks(np.arange(0, max_value + 1, 5))
        ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))

    plt.tight_layout()
    plt.savefig(f"./results/{cfg.exp_name}/global_average_scatter_plot.png")
    plt.close()


# ==============================================================================
# ==============================================================================
# ==============================================================================
# ==============================================================================
# ==============================================================================


def draw_sample_NPP_images_Range8_32_8Each(
    cfg: OmegaConf, gt_infer_or_None: dict, sampling_rate: int = 10
) -> None:
    if gt_infer_or_None is None:
        print("gt_infer_or_None is None, skipping sample image drawing.")
        return

    if not os.path.exists(f"./results/{cfg.exp_name}"):
        os.makedirs(f"./results/{cfg.exp_name}")

    # prepare objects for drawing
    gt = gt_infer_or_None["gt"]
    infer = gt_infer_or_None["infer"]
    times = gt_infer_or_None["times"]
    assert len(gt) == len(infer), "Ground truth and inference lengths do not match."

    y_org = joblib.load(f"./data/chla_interp_finished.pkl")
    _indices_org = pd.date_range(
        start=cfg.experiment_start_date,
        end=cfg.experiment_end_date,
        freq=cfg.time_interval,
        inclusive="left",
    )

    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)
    interval = 0.0025
    lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
    lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)
    lat_grid_dup = np.tile(lat_grid, (y_org.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (y_org.shape[1], 1))

    norm = LogNorm(vmin=0.01, vmax=20.0)  # vmin must be >0 for LogNorm
    parallels = np.arange(33.7, 34.8, 0.3)
    meridians = np.arange(125.75, 127.65, 0.5)
    fs = 20  # font size

    # Draw only inference (prediction) maps for D+1, D+3, D+5 separately,
    # with gt-based masking
    for i in range(0, gt.shape[0], sampling_rate):
        time_idx = times[i]
        time_YMD = time_idx.strftime("%Y-%m-%d")

        for idx_ax, day in enumerate([1, 3, 5]):
            tmp_infer = infer[i, idx_ax, ...]
            # tmp_gt = gt[i, idx_ax, ...]
            indices_org_future = time_idx + pd.Timedelta(day, unit="days")
            idx_org_tmp = _indices_org.get_loc(indices_org_future)
            tmp_gt_org = y_org[idx_org_tmp, :, :]

            nan_mask = np.isnan(tmp_gt_org)
            tmp_infer[nan_mask] = np.nan

            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(1, 1, 1)
            map = Basemap(
                projection="merc",
                llcrnrlat=np.nanmin(lat_grid_dup),
                urcrnrlat=np.nanmax(lat_grid_dup),
                llcrnrlon=np.nanmin(lon_grid_dup),
                urcrnrlon=np.nanmax(lon_grid_dup),
                resolution="h",
                ax=ax,
            )
            x, y = map(lon_grid_dup, lat_grid_dup)
            img = ax.pcolormesh(
                x,
                y,
                tmp_infer,
                norm=norm,
                cmap="jet",
                shading="auto",
            )
            map.drawcoastlines()
            map.drawcountries()
            map.fillcontinents(color="lightgray")
            ax.set_title(f"{time_YMD} Chl-a Prediction D+{day}", fontsize=fs + 2)

            map.drawparallels(
                parallels, labels=[1, 0, 0, 0], fontsize=fs, linewidth=0.1
            )
            map.drawmeridians(
                meridians, labels=[0, 0, 0, 1], fontsize=fs, linewidth=0.1
            )

            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.1)
            cb = fig.colorbar(img, cax=cax)
            cb.set_ticks([0.01, 0.1, 1, 5, 10, 15, 20])
            cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
            cb.ax.tick_params(labelsize=fs - 4)
            cb.set_label("Chl-a $(mg/m^3)$", fontsize=fs, weight="bold")

            plt.savefig(
                f"./results/{cfg.exp_name}/{cfg.site}_{time_idx}_inferD{day}.png"
            )
            plt.close()


def draw_sample_NPP_images(
    cfg: OmegaConf, gt_infer_or_None: dict, sampling_rate: int = 1
) -> None:
    if gt_infer_or_None is None:
        print("gt_infer_or_None is None, skipping sample image drawing.")
        return

    if not os.path.exists(f"./results/{cfg.exp_name}"):
        os.makedirs(f"./results/{cfg.exp_name}")

    # prepare objects for drawing
    gt = gt_infer_or_None["gt"]
    infer = gt_infer_or_None["infer"]
    times = gt_infer_or_None["times"]
    assert len(gt) == len(infer), "Ground truth and inference lengths do not match."

    y_org = joblib.load(f"./data/NPP_interp_finished.pkl")

    # get times of original images
    # TODO FIXME 실제 이미지가 연말연초에서 8일간격이 깨지므로, df를 기반으로
    # 하드코딩해서 일일히 구해야함
    images = glob.glob(f"{cfg.data_path}/NPP/**/*_SpaceTimeItp.png", recursive=True)
    assert len(images) == 230, "image count mismatch with df length !"

    # Sort images by date to ensure correct temporal order
    images_sorted = sorted(
        images,
        key=lambda x: pd.to_datetime(
            os.path.basename(x).split("_")[0], format="%Y%m%d"
        ),
    )

    _indices_org = []
    for img_path in images_sorted:
        basename = os.path.basename(img_path)
        time_str = basename.split("_")[0]
        time = pd.to_datetime(time_str, format="%Y%m%d")
        _indices_org.append(time)
    _indices_org = pd.DatetimeIndex(_indices_org)

    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)
    interval = 0.0025
    lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
    lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)
    lat_grid_dup = np.tile(lat_grid, (y_org.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (y_org.shape[1], 1))

    vmin = 0.01
    vmax = 3000
    parallels = np.arange(33.7, 34.8, 0.3)
    meridians = np.arange(125.75, 127.65, 0.5)
    fs = 24  # font size
    n_cols = gt.shape[1]

    for i in range(0, gt.shape[0], sampling_rate):
        time_idx = times[i]
        assert time_idx in _indices_org
        indices_org_now = _indices_org.get_loc(time_idx)
        print(f"Now drawing {time_idx}")

        # ======================= Create figure and axes =======================
        fig = plt.figure(figsize=(40, 15))
        grid = ImageGrid(
            fig,
            111,
            nrows_ncols=(2, n_cols),
            axes_pad=0.6,
            share_all=True,
            cbar_location="right",
            cbar_mode="single",
            cbar_size="3%",
            cbar_pad=0.3,
        )

        # 첫 행: 8, 16, 24, 32일 결과
        for idx_ax in range(n_cols):
            ax = grid[idx_ax]
            ax_gt = grid[idx_ax + n_cols]

            tmp_infer = infer[i, idx_ax, ...]
            tmp_gt = gt[i, idx_ax, ...]

            # TODO FIXME 실제 8일 간격이 아닐 수 있으므로 직접 찾기
            # org는 8일 간격임. (예측시간이 내년으로 넘어가면 깨짐!!!)
            # print(time_idx, _indices_org[indices_org_now + idx_ax + 1])
            tmp_gt_org = y_org[indices_org_now + idx_ax + 1, :, :]
            day = (_indices_org[indices_org_now + idx_ax + 1] - time_idx).days

            nan_mask = np.isnan(tmp_gt_org)
            tmp_gt[nan_mask] = np.nan
            # tmp_gt = tmp_gt_org  # TODO FIXME for debugging
            tmp_infer[nan_mask] = np.nan

            # ========== Draw inference ==========
            map = Basemap(
                projection="merc",
                llcrnrlat=np.nanmin(lat_grid_dup),
                urcrnrlat=np.nanmax(lat_grid_dup),
                llcrnrlon=np.nanmin(lon_grid_dup),
                urcrnrlon=np.nanmax(lon_grid_dup),
                resolution="h",
                ax=ax,
            )
            x, y = map(lon_grid_dup, lat_grid_dup)
            img = ax.pcolormesh(
                x, y, tmp_infer, cmap="jet", shading="auto", vmin=vmin, vmax=vmax
            )
            map.drawcoastlines()
            map.drawcountries()
            map.fillcontinents(color="lightgray")
            ax.set_title(f"NPP Prediction for D+{day}", fontsize=fs + 2)

            # ========== Draw ground truth ==========
            map_gt = Basemap(
                projection="merc",
                llcrnrlat=np.nanmin(lat_grid_dup),
                urcrnrlat=np.nanmax(lat_grid_dup),
                llcrnrlon=np.nanmin(lon_grid_dup),
                urcrnrlon=np.nanmax(lon_grid_dup),
                resolution="h",
                ax=ax_gt,
            )
            x_gt, y_gt = map_gt(lon_grid_dup, lat_grid_dup)
            img_gt = ax_gt.pcolormesh(
                x_gt, y_gt, tmp_gt, cmap="jet", shading="auto", vmin=vmin, vmax=vmax
            )
            map_gt.drawcoastlines()
            map_gt.drawcountries()
            map_gt.fillcontinents(color="lightgray")
            ax_gt.set_title(f"NPP GT for D+{day}", fontsize=fs + 2)

            # Set shared x/y ticks for selected axes
            if idx_ax == 0:
                map.drawparallels(
                    parallels, labels=[1, 0, 0, 0], fontsize=fs, linewidth=0.1
                )
                map_gt.drawparallels(
                    parallels, labels=[1, 0, 0, 0], fontsize=fs, linewidth=0.1
                )
            map_gt.drawmeridians(
                meridians, labels=[0, 0, 0, 1], fontsize=fs, linewidth=0.1
            )

        cb = ax.cax.colorbar(img_gt)
        ax.cax.toggle_label(True)
        cb.set_ticks(
            np.linspace(vmin, vmax, 6),
        )
        cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
        cb.ax.tick_params(labelsize=fs)
        cb.set_label("NPP $(mgC/m^2/day)$", fontsize=fs, weight="bold")

        # plt.suptitle(f"NPP Concentration: {time_idx}", fontsize=22)
        # plt.tight_layout()
        plt.savefig(f"./results/{cfg.exp_name}/{cfg.site}_{time_idx}.png")
        plt.close()


def draw_sample_RMSE_NPP_images(
    cfg: OmegaConf, gt_infer_or_None: dict, sampling_rate: int = 10
) -> None:
    if gt_infer_or_None is None:
        print("gt_infer_or_None is None, skipping sample image drawing.")
        return

    if not os.path.exists(f"./results/{cfg.exp_name}"):
        os.makedirs(f"./results/{cfg.exp_name}")

    # prepare objects for drawing
    gt = gt_infer_or_None["gt"]
    infer = gt_infer_or_None["infer"]
    times = gt_infer_or_None["times"]
    assert len(gt) == len(infer), "Ground truth and inference lengths do not match."

    y_org = joblib.load(f"./data/chla_interp_finished.pkl")
    _indices_org = pd.date_range(
        start=cfg.experiment_start_date,
        end=cfg.experiment_end_date,
        freq=cfg.time_interval,
        inclusive="left",
    )

    lat_range = (33.8, 34.8)
    lon_range = (125.5, 127.5)
    interval = 0.0025
    lat_grid = np.arange(lat_range[0], lat_range[1] + interval, interval)
    lon_grid = np.arange(lon_range[0], lon_range[1] + interval, interval)
    lat_grid_dup = np.tile(lat_grid, (y_org.shape[2], 1)).T[::-1, :]
    lon_grid_dup = np.tile(lon_grid, (y_org.shape[1], 1))

    norm = plt.Normalize(vmin=0, vmax=3.0)  # Even interval for RMSE visualization
    parallels = np.arange(33.7, 34.8, 0.3)
    meridians = np.arange(125.75, 127.65, 0.5)
    fs = 24  # font size
    n_cols = 3

    # Prepare to collect RMSE maps for global average
    rmse_maps = []
    for i in range(0, gt.shape[0], sampling_rate):

        # if i > sampling_rate * 1:  # TODO FIXME for debugging, remove later
        #     break

        time_idx = times[i]
        print(f"Now drawing {time_idx}")

        # ======================= Create figure and axes =======================
        fig = plt.figure(figsize=(30, 10))
        grid = ImageGrid(
            fig,
            111,
            nrows_ncols=(1, n_cols),
            axes_pad=0.6,
            share_all=True,
            cbar_location="right",
            cbar_mode="single",
            cbar_size="3%",
            cbar_pad=0.3,
        )

        # 첫 행: 1, 3, 5일 infer 결과
        for idx_ax in range(n_cols):
            if idx_ax == 0:
                day = 1
            elif idx_ax == 1:
                day = 3
            elif idx_ax == 2:
                day = 5

            ax = grid[idx_ax]

            tmp_infer = infer[i, idx_ax, ...]
            tmp_gt = gt[i, idx_ax, ...]
            indices_org_future = time_idx + pd.Timedelta(day, unit=f"days")
            idx_org_tmp = _indices_org.get_loc(indices_org_future)
            tmp_gt_org = y_org[idx_org_tmp, :, :]

            nan_mask = np.isnan(tmp_gt_org)
            tmp_gt[nan_mask] = np.nan
            tmp_infer[nan_mask] = np.nan

            # Calculate RMSE
            rmse_value = np.sqrt(np.nanmean((tmp_infer - tmp_gt) ** 2))
            rmse_map = np.abs(tmp_infer - tmp_gt)
            rmse_maps.append(rmse_map)

            # ========== Draw RMSE ==========
            map_rmse = Basemap(
                projection="merc",
                llcrnrlat=np.nanmin(lat_grid_dup),
                urcrnrlat=np.nanmax(lat_grid_dup),
                llcrnrlon=np.nanmin(lon_grid_dup),
                urcrnrlon=np.nanmax(lon_grid_dup),
                resolution="h",
                ax=ax,
            )
            x_rmse, y_rmse = map_rmse(lon_grid_dup, lat_grid_dup)
            # RMSE map: pixel-wise RMSE (here, just a scalar, so plot as text)
            img_rmse = ax.pcolormesh(
                x_rmse,
                y_rmse,
                rmse_map,
                cmap="jet",
                shading="auto",
                norm=norm,
            )
            map_rmse.drawcoastlines()
            map_rmse.drawcountries()
            map_rmse.fillcontinents(color="lightgray")
            ax.set_title(
                f"NPP Prediction for D+{day}\n(RMSE={rmse_value:.3f})",
                fontsize=fs + 2,
            )

            # Set shared x/y ticks for selected axes
            if idx_ax == 0:
                map_rmse.drawparallels(
                    parallels, labels=[1, 0, 0, 0], fontsize=fs, linewidth=0.1
                )
            map_rmse.drawmeridians(
                meridians, labels=[0, 0, 0, 1], fontsize=fs, linewidth=0.1
            )

        cb = ax.cax.colorbar(img_rmse)
        ax.cax.toggle_label(True)
        cb.set_ticks([0, 0.6, 1.2, 1.8, 2.4, 3.0])
        cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
        cb.ax.tick_params(labelsize=fs)
        cb.set_label("RMSE $(mgC/m^2/day)$", fontsize=fs, weight="bold")

        plt.savefig(f"./results/{cfg.exp_name}/{cfg.site}_{time_idx}_rmse.png")
        plt.close()

    # global average RMSE
    assert len(rmse_maps) % 3 == 0
    items_1h = [rmse_maps[i] for i in range(len(rmse_maps)) if i % 3 == 0]
    items_3h = [rmse_maps[i] for i in range(len(rmse_maps)) if i % 3 == 1]
    items_5h = [rmse_maps[i] for i in range(len(rmse_maps)) if i % 3 == 2]

    global_rmse_1h = np.nanmean(items_1h)
    global_rmse_3h = np.nanmean(items_3h)
    global_rmse_5h = np.nanmean(items_5h)
    global_rmse_map_1h = np.nanmean(np.array(items_1h), axis=0)
    global_rmse_map_3h = np.nanmean(np.array(items_3h), axis=0)
    global_rmse_map_5h = np.nanmean(np.array(items_5h), axis=0)

    # Draw global average RMSE maps for 1d, 3d, 5d in a single row with one colorbar on the right
    global_rmse_maps = [
        (global_rmse_map_1h, global_rmse_1h, "1d"),
        (global_rmse_map_3h, global_rmse_3h, "3d"),
        (global_rmse_map_5h, global_rmse_5h, "5d"),
    ]
    fig = plt.figure(figsize=(30, 10))
    grid = ImageGrid(
        fig,
        111,
        nrows_ncols=(1, 3),
        axes_pad=0.6,
        share_all=True,
        cbar_location="right",
        cbar_mode="single",
        cbar_size="3%",
        cbar_pad=0.3,
    )
    img_global = None
    for idx, (rmse_map, rmse_scalar, label) in enumerate(global_rmse_maps):
        ax = grid[idx]
        map_global = Basemap(
            projection="merc",
            llcrnrlat=np.nanmin(lat_grid_dup),
            urcrnrlat=np.nanmax(lat_grid_dup),
            llcrnrlon=np.nanmin(lon_grid_dup),
            urcrnrlon=np.nanmax(lon_grid_dup),
            resolution="h",
            ax=ax,
        )
        x_global, y_global = map_global(lon_grid_dup, lat_grid_dup)
        img_global = ax.pcolormesh(
            x_global,
            y_global,
            rmse_map,
            cmap="jet",
            shading="auto",
            norm=norm,
        )
        map_global.drawcoastlines()
        map_global.drawcountries()
        map_global.fillcontinents(color="lightgray")
        ax.set_title(
            f"Chl-a Prediction for (D+{label})\n(RMSE={rmse_scalar:.3f})",
            fontsize=fs + 2,
        )
        if idx == 0:
            map_global.drawparallels(
                parallels, labels=[1, 0, 0, 0], fontsize=fs, linewidth=0.1
            )
        map_global.drawmeridians(
            meridians, labels=[0, 0, 0, 1], fontsize=fs, linewidth=0.1
        )
    cb = grid.cbar_axes[0].colorbar(img_global)
    cb.set_ticks([0, 0.6, 1.2, 1.8, 2.4, 3.0])
    cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    cb.ax.tick_params(labelsize=fs)
    cb.set_label(f"RMSE $(mgC/m^2/day)$", fontsize=fs, weight="bold")
    plt.savefig(f"./results/{cfg.exp_name}/global_average_rmse_subplot.png")
    plt.close()


def draw_sample_scatter_NPP_plot(
    cfg: OmegaConf, gt_infer_or_None: dict, sampling_rate: int = 10
) -> None:
    if gt_infer_or_None is None:
        print("gt_infer_or_None is None, skipping sample image drawing.")
        return

    if not os.path.exists(f"./results/{cfg.exp_name}"):
        os.makedirs(f"./results/{cfg.exp_name}")

    # prepare objects for drawing
    gt = gt_infer_or_None["gt"]
    infer = gt_infer_or_None["infer"]
    times = gt_infer_or_None["times"]
    assert len(gt) == len(infer), "Ground truth and inference lengths do not match."

    y_org = joblib.load(f"./data/chla_interp_finished.pkl")
    _indices_org = pd.date_range(
        start=cfg.experiment_start_date,
        end=cfg.experiment_end_date,
        freq=cfg.time_interval,
        inclusive="left",
    )

    fs = 24  # font size
    n_cols = 3
    counts = 300  # Number of bins for histogram
    max_value = 15
    x_range = (0.01, max_value)
    y_range = (0.01, max_value)

    # Prepare to collect maps for global average
    global_maps = []
    for i in range(0, gt.shape[0], sampling_rate):
        time_idx = times[i]
        print(f"Now drawing {time_idx}")

        fig, axes = plt.subplots(1, n_cols, figsize=(10 * n_cols, 8))
        if n_cols == 1:
            axes = [axes]

        for idx_ax in range(n_cols):
            if idx_ax == 0:
                day = 1
            elif idx_ax == 1:
                day = 3
            elif idx_ax == 2:
                day = 5

            tmp_infer = infer[i, idx_ax, ...]
            tmp_gt = gt[i, idx_ax, ...]
            indices_org_future = time_idx + pd.Timedelta(day, unit=f"days")
            idx_org_tmp = _indices_org.get_loc(indices_org_future)
            tmp_gt_org = y_org[idx_org_tmp, :, :]

            nan_mask = np.isnan(tmp_gt_org)
            tmp_gt[nan_mask] = np.nan
            tmp_infer[nan_mask] = np.nan

            # nan값 제외하고 scatter plot을 예측시간별로 그리기
            valid_mask = ~np.isnan(tmp_gt) & ~np.isnan(tmp_infer)
            tmp_gt_valid = tmp_gt[valid_mask]
            tmp_infer_valid = tmp_infer[valid_mask]

            global_maps.append((tmp_gt_valid, tmp_infer_valid))

            # 2D histogram (density scatter) instead of scatter
            hist_bins = counts
            cbar_min = 1
            cbar_max = counts
            cbar_fraction = 0.046  # FIXME:
            cbar_pad = 0.04  # FIXME:
            font_weight = "bold"
            font_size = fs
            xlabel = "NPP Ground Truth $(mgC/m^2/day)$"
            ylabel = "NPP Prediction $(mgC/m^2/day)$"

            data1 = tmp_gt_valid
            data2 = tmp_infer_valid

            ax = axes[idx_ax]

            # # Set log scale for both axes
            # ax.set_xscale("log")
            # ax.set_yscale("log")

            c1 = np.histogram2d(
                data1,
                data2,
                bins=hist_bins,
                range=[x_range, y_range],
            )
            # c1[0][c1[0] == 0] = np.nan  # TODO:FIXME:
            x2, y2 = np.meshgrid(c1[2], c1[1])

            cax = ax.pcolor(
                x2, y2, c1[0].T, cmap=plt.cm.jet, vmin=cbar_min, vmax=cbar_max
            )
            cbar = fig.colorbar(cax, ax=ax, fraction=cbar_fraction, pad=cbar_pad)
            cbar.set_label("Number of data", weight=font_weight, fontsize=font_size)
            ax.plot(x_range, y_range, "r", lw=1, alpha=1.0)
            ax.set_xlim(x_range)
            ax.set_ylim(y_range)
            ax.set_xlabel(xlabel, weight=font_weight, fontsize=font_size)
            ax.set_ylabel(ylabel, weight=font_weight, fontsize=font_size)
            ax.set_aspect("equal")

            # Trend line (linear regression)
            if len(tmp_gt_valid) > 1:
                coef = np.polyfit(tmp_gt_valid, tmp_infer_valid, 1)
                poly1d_fn = np.poly1d(coef)
                sign = "+" if coef[1] >= 0 else "-"
                x_vals = np.linspace(0, max_value, 100)
                ax.plot(
                    x_vals,
                    poly1d_fn(x_vals),
                    color="green",
                    linestyle="-",
                    label=f"Trend: y={coef[0]:.2f}x{sign}{coef[1]:.2f}",
                )
                # Correlation coefficient
                corr = np.corrcoef(tmp_gt_valid, tmp_infer_valid)[0, 1]

            # y=x line
            ax.plot(
                [0, max_value],
                [0, max_value],
                color="red",
                linestyle="--",
                label="y=x",
            )
            ax.set_xlim(0, max_value)
            ax.set_ylim(0, max_value)
            ax.set_xlabel("NPP Ground Truth $(mgC/m^2/day)$", fontsize=fs)
            ax.set_ylabel("NPP Prediction $(mgC/m^2/day)$", fontsize=fs)
            ax.set_title(
                f"NPP Prediction for D+{day} Correlation: {corr:0.3f}", fontsize=fs
            )
            # ax.legend(fontsize=fs)
            ax.tick_params(labelsize=fs)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(np.arange(0, max_value + 1, 5))
            ax.set_yticks(np.arange(0, max_value + 1, 5))
            ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))

        plt.tight_layout()
        plt.savefig(f"./results/{cfg.exp_name}/{cfg.site}_{time_idx}_scatter.png")
        plt.close()

    # Global average scatter plot
    # Draw global average scatter plots for each day (1, 3, 5) in subplots
    fig, axes = plt.subplots(1, n_cols, figsize=(10 * n_cols, 10))
    for idx_ax in range(n_cols):
        if idx_ax == 0:
            day = 1
        elif idx_ax == 1:
            day = 3
        elif idx_ax == 2:
            day = 5

        # Collect all gt/infer for this day across all samples
        gt_all = []
        infer_all = []
        for m in global_maps[idx_ax::n_cols]:
            gt_all.append(m[0])
            infer_all.append(m[1])

        global_gt = np.concatenate(gt_all)
        global_infer = np.concatenate(infer_all)
        valid_mask = ~np.isnan(global_gt) & ~np.isnan(global_infer)
        global_gt_valid = global_gt[valid_mask]
        global_infer_valid = global_infer[valid_mask]

        hist_bins = counts * 3  # TODO: 2
        x_range = (0.01, max_value)
        y_range = (0.01, max_value)
        cbar_min = 1
        cbar_max = counts * 3  # TODO: 2
        cbar_fraction = 0.046
        cbar_pad = 0.04
        font_weight = "bold"
        font_size = fs
        xlabel = "NPP Ground Truth $(mgC/m^2/day)$"
        ylabel = "NPP Prediction $(mgC/m^2/day)$"
        data1 = global_gt_valid
        data2 = global_infer_valid

        ax = axes[idx_ax]
        c1 = np.histogram2d(
            data1,
            data2,
            bins=hist_bins,
            range=[x_range, y_range],
        )
        x2, y2 = np.meshgrid(c1[2], c1[1])

        cax = ax.pcolor(x2, y2, c1[0].T, cmap=plt.cm.jet, vmin=cbar_min, vmax=cbar_max)
        cbar = fig.colorbar(cax, ax=ax, fraction=cbar_fraction, pad=cbar_pad)
        cbar.set_label("Number of data", weight=font_weight, fontsize=font_size)
        ax.plot(x_range, y_range, "r", lw=1, alpha=1.0)
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_xlabel(xlabel, weight=font_weight, fontsize=font_size)
        ax.set_ylabel(ylabel, weight=font_weight, fontsize=font_size)
        ax.set_aspect("equal")
        # Trend line (linear regression)
        if len(global_gt_valid) > 1:
            coef = np.polyfit(global_gt_valid, global_infer_valid, 1)
            poly1d_fn = np.poly1d(coef)
            sign = "+" if coef[1] >= 0 else "-"
            x_vals = np.linspace(0, max_value, 100)
            ax.plot(
                x_vals,
                poly1d_fn(x_vals),
                color="green",
                linestyle="-",
                label=f"Trend: y={coef[0]:.2f}x{sign}{coef[1]:.2f}",
            )
            # Correlation coefficient
            corr = np.corrcoef(global_gt_valid, global_infer_valid)[0, 1]

        ax.set_xlim(0, max_value)
        ax.set_ylim(0, max_value)
        ax.set_xlabel("NPP Ground Truth $(mgC/m^2/day)$", fontsize=fs)
        ax.set_ylabel("NPP Prediction $(mgC/m^2/day)$", fontsize=fs)
        ax.set_title(f"D+{day} 2023 Average Corr: {corr:.3f}", fontsize=fs)
        # ax.legend(fontsize=fs)
        ax.tick_params(labelsize=fs)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(np.arange(0, max_value + 1, 5))
        if idx_ax == 0:
            ax.set_yticks(np.arange(0, max_value + 1, 5))
        ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))

    plt.tight_layout()
    plt.savefig(f"./results/{cfg.exp_name}/global_average_scatter_plot.png")
    plt.close()


# ==============================================================================
# ==============================================================================
# ==============================================================================
# ==============================================================================
# ==============================================================================


def draw_sample_DO_images(cfg, gt_infer_or_None): ...


def draw_sample_RMSE_DO_images(cfg, gt_infer_or_None): ...


def draw_sample_scatter_DO_plot(cfg, gt_infer_or_None): ...

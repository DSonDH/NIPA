import os
import pandas as pd
import joblib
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


def draw_sample_images(cfg: OmegaConf, gt_infer_or_None: dict) -> None:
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

    for i in range(0, gt.shape[0], 10):
        time_idx = times[i]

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

        # TODO:FIXME: scatter plot추가

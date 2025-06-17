import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LogNorm
from mpl_toolkits.basemap import Basemap

from omegaconf import OmegaConf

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

    gt = gt_infer_or_None["gt"]
    infer = gt_infer_or_None["infer"]
    times = gt_infer_or_None["times"]

    assert len(gt) == len(infer), "Ground truth and inference lengths do not match."

    if not os.path.exists(f"./results/{cfg.exp_name}"):
        os.makedirs(f"./results/{cfg.exp_name}")
    
    norm = LogNorm(vmin=0.1, vmax=15.0)  # vmin must be >0 for LogNorm
    ticks = [0.01, 0.1, 1, 5, 10, 15]

    for i in range(0, gt.shape[0], 10):
        time_idx = times[i]
        fig, ax = plt.subplots(figsize=(18, 7), ncols=3, nrows=2)

        # 첫 행: 1, 3, 5시간 infer 결과
        for j, hour in enumerate([1, 3, 5]):
            tmp_infer = infer[i, j, ...]
            tmp_gt = gt[i, j, ...]

            # FIXME: model output은 nan아닌 값으로 채워져서 적용안됨...
            # # tmp_gt가 nan인 구역 tmp_infer도 nan으로 설정
            # tmp_infer[np.isnan(tmp_gt)] = np.nan

            # Draw inference
            img = ax[0, j].imshow(
                tmp_infer, label=f"Infer {hour}H", norm=norm, cmap="jet"
            )
            divider = make_axes_locatable(ax[0, j])
            cax = divider.append_axes("right", size="5%", pad=0.05)
            cbar = plt.colorbar(img, cax=cax, ticks=ticks)
            ax[0, j].set_title(f"Inference {hour}H", fontsize=18)

            # Draw ground truth
            img2 = ax[1, j].imshow(tmp_gt, label=f"GT {hour}H", norm=norm, cmap="jet")
            divider2 = make_axes_locatable(ax[1, j])
            cax2 = divider2.append_axes("right", size="5%", pad=0.05)
            cbar2 = plt.colorbar(img2, cax=cax2, ticks=ticks)
            ax[1, j].set_title(f"Ground Truth {hour}H", fontsize=18)

        plt.suptitle(f"Chlorophyll- Concentration: {time_idx}", fontsize=24)
        plt.tight_layout()
        plt.savefig(f"./results/{cfg.exp_name}/{cfg.site}_{time_idx}.png")
        plt.close()

        # TODO: warning message: Font 'default' does not have a glyph for 
        # '\u2212' [U+2212], substituting with a dummy symbol.

        # TODO: 한국 지도 추가하기?
        # def draw_img(lat, lon, chla, title: str = "", fname: str = "img.png") -> None:
        #     """png 이미지 저장"""
        #     plt.ioff()
        #     plt.figure(figsize=(10, 8))
        #     plt.title(title)
        #     map = Basemap(
        #         projection="merc",
        #         llcrnrlat=np.nanmin(lat),
        #         urcrnrlat=np.nanmax(lat),
        #         llcrnrlon=np.nanmin(lon),
        #         urcrnrlon=np.nanmax(lon),
        #         resolution="h",
        #     )
        #     map.drawcoastlines()
        #     map.drawcountries()
        #     map.fillcontinents(color="lightgray")

        #     # 위경도 표시
        #     parallels = np.arange(-80.0, 80.0, 5)
        #     map.drawparallels(parallels, labels=[1, 0, 0, 0], linewidth=0.1)
        #     meridians = np.arange(-180.0, 180.0, 5)
        #     map.drawmeridians(meridians, labels=[True, False, False, True], linewidth=0.1)

        #     x, y = map(lon, lat)

        #     # norm = basemap_cmap_norm(vmax=20)
        #     # pcm = map.pcolormesh(x, y, chla, cmap="jet", norm=norm)
        #     # basemap_colorbar(pcm, applyNorm=True, label="Chl-a $(mg/m^3)$")

        #     norm = LogNorm(vmin=0.01, vmax=20.1)
        #     pcm = map.pcolormesh(x, y, chla, cmap="jet", norm=norm)
        #     ax = plt.gca()
        #     divider = make_axes_locatable(ax)
        #     cax = divider.append_axes("right", size="5%", pad=0.05)
        #     cb = plt.colorbar(
        #         pcm,
        #         cax=cax,
        #         label="Chl-a $(mg/m^3)$",
        #         ticks=[0.01, 0.1, 1, 5, 10, 15, 20],
        #         format="%.1f",
        #     )

        #     plt.tight_layout()
        #     plt.savefig(fname)
        #     plt.close()
        #     del map

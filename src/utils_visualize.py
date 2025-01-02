import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager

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
        f"Trial#{cfg.trial_number} {cfg.exp_name} {cfg.station}",
        fontsize=font_size,
        weight=weight,
    )
    plt.savefig(
        f"{cfg.params_save_dir}/loss_metric_plot.jpg",
    )
    plt.close()


def draw_time_series_data_and_save(
    data1: pd.DataFrame,
    data2: pd.DataFrame,
    data_other1: pd.DataFrame = None,
    data_other2: pd.DataFrame = None,
    data_other3: pd.DataFrame = None,
    x: np.ndarray = None,
    title: str = "",
    is_twin_x: bool = False,
    x_label_name: str = None,
    y_label_name: str = None,
    label_name1: str = None,
    label_name2: str = None,
    label_other_name1: str = None,
    label_other_name2: str = None,
    label_other_name3: str = None,
    figsize: tuple = (10, 3),
    draw_legend: bool = True,
    legend_bbox_to_anchor: tuple = (0.5, 0.9),  # 가로 세로
    legend_ncols: int = 2,
    legend_mode: str = None,
    legend_loc: str = "center",
    legend_fontsize: int = 15,
    x_ticks: list = None,
    xticklabels: list = None,
    dpi: int = 100,
    dot_size: float = 10,
    line_alpha: float = 1.0,
    line_width: float = 1.5,
    zorder_plot: int = 0,
    zorder_scatter: int = 0,
    y_range: list = None,
    suptitle: str = "",
    suptitle_size: int = 10,
    plot_marker: str = "--^",
    groundTruth_color: str = "r",
    line_color: str = "black",
    scatter_color1: str = "b",
    scatter_color2: str = "grean",
    scatter_color3: str = "peru",
    scatter_marker1: str = "d",
    scatter_marker2: str = "X",
    scatter_marker3: str = "o",
    scatter_marker4: str = "*",
    save_path: str = "./default_image_name.jpg",
) -> None:
    fig, axs = plt.subplots(nrows=1, figsize=figsize)  # , sharex=True

    # axs.set_title(title)
    axs.set_xlabel(x_label_name)
    axs.set_ylabel(y_label_name)

    axs.scatter(
        x,
        data1,
        label=f"{label_name1}",
        c=groundTruth_color,
        s=dot_size * 2,
        marker=scatter_marker1,
        zorder=zorder_scatter,
    )

    if data2 is not None:
        axs.plot(
            x,
            data2,
            plot_marker,
            label=f"{label_name2}",
            color=line_color,
            alpha=line_alpha,
            linewidth=line_width,
            zorder=zorder_plot,
        )

    if data_other1 is not None:
        axs.scatter(
            x,
            data_other1,
            label=f"{label_other_name1}",
            c=scatter_color1,
            s=dot_size * 2,
            marker=scatter_marker2,
            zorder=zorder_scatter,
        )

    if data_other2 is not None:
        axs.scatter(
            x,
            data_other2,
            label=f"{label_other_name2}",
            c=scatter_color2,
            s=dot_size,
            marker=scatter_marker3,
            zorder=zorder_scatter,
        )

    if data_other3 is not None:
        axs.scatter(
            x,
            data_other3,
            label=f"{label_other_name3}",
            c=scatter_color3,
            s=dot_size,
            marker=scatter_marker4,
            zorder=zorder_scatter,
        )

    if y_range is not None:
        axs.set_ylim(y_range)
    if x_ticks is not None:
        axs.set_xticks(x_ticks)
    if xticklabels is not None:
        axs.set_xticklabels(xticklabels)  # fontsize=12

    if draw_legend:
        axs.legend(
            bbox_to_anchor=legend_bbox_to_anchor,
            loc=legend_loc,
            ncol=legend_ncols,
            mode=legend_mode,
            fontsize=legend_fontsize,
        ).set_zorder(20)
    axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()

    plt.suptitle(suptitle, fontsize=suptitle_size)
    plt.title(title, fontsize=suptitle_size)
    plt.tight_layout()

    # TODO save도 따로 함수로 만들까 .. 저장할 개체, 저장 경로, dpi등 조절할게 나름 있는데
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def draw_sample_images():
    ...
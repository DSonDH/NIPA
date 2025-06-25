import os
import sys

import torch
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import sklearn

from pathlib import Path
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
from utils_train import get_evaluation_results_with_y, load_model
from model.load_model import get_estimator


def visualize(
    df_infer: pd.DataFrame,
    df_gt: pd.DataFrame,
    input_x: np.ndarray,
    target_feature_idx: int,
    exp_name: str,
    site: str,
    trValTe: str,
    target_dict: dict,
    save_path: str = None,
) -> None:
    print(f"Visualizing {site} {trValTe}...")

    for i, time in enumerate(df_infer.index):
        if time in target_dict["TYPHOON"]:
            category = "TYPHOON"
        elif time in target_dict["METEO"]:
            category = "METEO"
        elif time in target_dict["TOHT"]:
            category = "TOHT"
        else:
            category = "Normal"

        residual_x = input_x[i, :, target_feature_idx]
        infer = df_infer.loc[time]
        gt = df_gt.loc[time]

        residual_x_pad = np.append(residual_x, [np.nan] * 48)
        infer_pad = np.append([np.nan] * 49, infer)
        gt_pad = np.append([np.nan] * 49, gt)
        x = np.arange(len(residual_x_pad))
        x_ticks = np.arange(0, len(x), 8)
        x_tick_labels = np.arange(-48, 49, 1)[x_ticks]

        fig, axs = plt.subplots(nrows=1, figsize=(9, 3))  # , sharex=True

        axs.plot(x, residual_x_pad, label=f"input residual", c="k")
        axs.plot(x, infer_pad, label=f"AImodel", c="b")
        axs.plot(x, gt_pad, label=f"ground truth", c="r")

        axs.set_ylabel("Residual", fontdict={"fontsize": 15})

        axs.set_title(f"{site} {category} {time}", fontdict={"fontsize": 15})

        axs.set_xticks(x_ticks)
        axs.set_xticklabels(x_tick_labels, fontsize=15)
        axs.legend(loc="upper left")
        axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
        axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        axs.minorticks_on()

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(f"{save_path}/{time}_{trValTe}_{category}.jpg")
        else:
            plt.savefig(
                f"results/AllYearPlot/{exp_name}/{site}/{category}/{time}_{trValTe}_{category}.jpg"
            )
        plt.close()


def visualize_RMSE(
    gt: pd.DataFrame,
    infer: pd.DataFrame,
    df: pd.DataFrame,
    save_path: str = None,
) -> None:
    """
    time step :  1, 3, 5
    gt: N x [1, 3, 5] x H x W
    infer: N x [1, 3, 5] x H x W
    df: DataFrame with index as time and columns as features

    draw RMSE plot for each time step
    """

    for i, time in enumerate(df.index):
        gt_tmp = gt[i, ...]
        infer_tmp = infer[i, ...]

        rmse = np.sqrt(np.nanmean((gt_tmp - infer_tmp) ** 2, axis=(1, 2)))

        plt.tight_layout()
        plt.savefig(f"{save_path}/RMSEplot_{time}.jpg")
        plt.close()


if __name__ == "__main__":

    station = "Jeonnam"
    exp_name = "MogaNet_chla"

    if not os.path.exists(f"results/{exp_name}/RMSE_Corr"):
        os.makedirs(f"results/{exp_name}/RMSE_Corr")

    _log_path = f"outputs/log_{exp_name}/{station}/"
    files = [config_file for config_file in Path(_log_path).glob("**/used_params.yaml")]
    assert len(files) == 1, f"Multiple or no files found"

    log_path = files[0].parent
    cfg = OmegaConf.load(f"{log_path}/used_params.yaml")

    item = joblib.load(f"{log_path}/yTe_inferTe_dfTe.pkl")

    y_te = item["y_te"]
    infer_te = item["infer_te"]
    indices_te = item["indices_te"]
    df_te = item["df_test"].iloc[indices_te]

    assert len(y_te) == len(infer_te) == len(df_te), "Length mismatch in test data"

    data_providers = joblib.load(f"{log_path}/data_providers_cv1.h5")
    dataset_te = data_providers["dataset_te"]

    # 원본의 mask가 필요하지 zoom되고나서 mask는 왜곡된 값임.
    # nan_mask_te = dataset_te.nan_mask[indices_te]
    # y_te[nan_mask_te] = np.nan
    # infer_te = infer_te[nan_mask_te]

    y_org = joblib.load(f"./data/chla_interp_finished.pkl")
    time_index = pd.date_range(
        start=cfg.experiment_start_date,
        end=cfg.experiment_end_date,
        freq=cfg.time_interval,
        inclusive="left",
    )

    time_index_te = time_index[
        (time_index >= cfg.cv_periods[0][0]) & (time_index <= cfg.cv_periods[0][1])
    ]
    te_indices_in_time_index = [time_index.get_loc(t) for t in time_index_te]
    y_org = y_org[te_indices_in_time_index, ...]
    y_org_te = y_org[indices_te, ...]

    y_org_te.shape
    y_te.shape

    y_te[0, 0, :]
    y_org_te[0, :]


    # TODO:FIXME: y_org에서 추출한 nan 365일치를 넘겨서, future 1, 3, 5에 맞는 
    # offset으로 365일중에 nan mask골라서 사용하도록 구현하기
    visualize_RMSE(
        y_te,
        infer_te,
        df_te,
        save_path=f"results/{exp_name}/RMSE_Corr",
    )

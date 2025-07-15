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
from utils_visualize import (
    draw_sample_NPP_images,
    draw_sample_NPP_images_Range8_32_8Each,
    draw_sample_RMSE_NPP_images,
    draw_sample_scatter_NPP_plot,
)


if __name__ == "__main__":

    station = "Jeonnam"
    exp_name = "PredFormer_NPP"

    if not os.path.exists(f"results/{exp_name}"):
        os.makedirs(f"results/{exp_name}")

    _log_path = f"outputs/log_{exp_name}/{station}/"
    files = [config_file for config_file in Path(_log_path).glob("**/used_params.yaml")]
    assert len(files) == 1, f"Multiple or no files found"

    log_path = files[0].parent
    cfg = OmegaConf.load(f"{log_path}/used_params.yaml")

    yTe_inferTe_dfTe_path = [
        item for item in os.listdir(log_path) if item.startswith("yTe_inferTe")
    ][-1]
    yTe_inferTe_dfTe = joblib.load(f"{log_path}/{yTe_inferTe_dfTe_path}")

    y_te = yTe_inferTe_dfTe["gt"]
    infer_te = yTe_inferTe_dfTe["infer"]
    times = yTe_inferTe_dfTe["times"]

    assert len(y_te) == len(infer_te) == len(times), "Length mismatch in test data"

    # data_providers = joblib.load(f"{log_path}/data_providers_cv1.h5")
    # dataset_te = data_providers["dataset_te"]

    # draw_sample_NPP_images_Range8_32_8Each(
    #     cfg,
    #     gt_infer_or_None={
    #         "gt": y_te,
    #         "infer": infer_te,
    #         "times": times,
    #     },
    # )

    # draw_sample_NPP_images(
    #     cfg,
    #     gt_infer_or_None={
    #         "gt": y_te,
    #         "infer": infer_te,
    #         "times": times,
    #     },
    # )

    # draw_sample_RMSE_NPP_images(
    #     cfg,
    #     gt_infer_or_None={
    #         "gt": y_te,
    #         "infer": infer_te,
    #         "times": times,
    #     },
    # )

    draw_sample_scatter_NPP_plot(
        cfg,
        gt_infer_or_None={
            "gt": y_te,
            "infer": infer_te,
            "times": times,
        },
    )

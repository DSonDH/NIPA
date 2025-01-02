import os
import argparse
import itertools
import random
import numpy as np
import torch

from datetime import datetime
from omegaconf import OmegaConf
from utils import DotDict, convert_infer_hourStr
from utils_train import manage_folders, run_and_save_result


"""NIPA training code using Optuna.
1. read / select config to use
    The config file contains all parameters needed for an experiments.
    Additionally read another config for each model.
2. This code is mainly coupled with the Optuna framework.
3. using values in the config, the training / validation / test behavior changes.
"""
parser = argparse.ArgumentParser(description="HTY tuning code")
parser.add_argument(
    "--config_name",
    type=str,
    default=f"config_DL.yaml",
    help="config for an experiment",
)
args = parser.parse_args()

cfg_base = OmegaConf.load(f"./conf/{args.config_name}")

fix_seed = cfg_base.random_seed
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

# caching model configures
model_cfgs_to_run = []
for model_name in cfg_base.models:
    assert (
        model_name in cfg_base.model_ai_type["DL"]
    ), "model name should be in the DL list!"

    _cfg_model = OmegaConf.load(f"./conf/model/{model_name}.yaml")
    model_cfgs_to_run.append(_cfg_model)

# TODO multigpu쓰는 정확한 방법 공부해서 써야함
# if cfg_base.use_gpu and cfg_base.use_multi_gpu:
#     cfg_base.dvices = cfg_base.devices.replace(" ", "")
#     device_ids = cfg_base.devices.split(",")
#     cfg_base.device_ids = [int(id_) for id_ in device_ids]
#     cfg_base.gpu = cfg_base.device_ids[0]

# os.system(f'export CUDA_VISIBLE_DEVICES="{cfg_base.gpu_index}"')
os.environ["CUDA_VISIBLE_DEVICES"] = f"{cfg_base.gpu_index}"

roc = "rgrs" if cfg_base.is_regressor else "clsf"
cfg_base.roc = roc  # regression or classification
cfg_base.best_criteria = cfg_base.best_criteria[roc]
cfg_base.is_lagging_used = True if cfg_base.seq_len > 0 else False
cfg_base.is_deeplearning = True

assert cfg_base.best_criteria in cfg_base.metrics[roc]

if cfg_base.best_criteria in ["mae", "mse", "rmse", "rmse_24h"]:
    cfg_base.direction = "minimize"
else:
    cfg_base.direction = "maximize"

if cfg_base.on_debug:
    cfg_base.n_trials = cfg_base.debug_N_trial

var_names = [item[:-1] for item in cfg_base.for_loop_items]

iteration_items = [cfg_base[item] for item in cfg_base.for_loop_items]
for item in itertools.product(*iteration_items):
    # iteration variable setting
    i_var = DotDict(dict(zip(var_names, item)))

    run_mode = "singlerun" if cfg_base.n_trials == 1 else "multirun"
    if cfg_base.on_debug:
        run_mode += "_debug"

    model_idx = cfg_base.models.index(i_var.model)
    cfg_model = model_cfgs_to_run[model_idx]

    cfg = OmegaConf.merge(cfg_base, cfg_model)
    cfg.infer_feature = i_var.infer_feature
    cfg.model_name = i_var.model
    cfg.infer_hour = i_var.infer_hour
    cfg.infer_hour_decoded = convert_infer_hourStr(cfg.infer_hour)
    cfg.pred_len = len(cfg.infer_hour_decoded)
    cfg.run_mode = run_mode

    # =================
    for site in cfg.sites:
        cfg.site = site

        print(f"\n\n{'=' * 20} now experimenting {'=' * 20}")
        print(f"exp_name : {cfg.exp_name}")
        print(f"site : {cfg.site}")
        for k, v in i_var.items():
            print(f"{k} : {v}")
        print(f"site : {site}")
        print(f"{'=' * 60}")

        cfg.site = site

        # log path도 추가로 파고 그 아래에 저장하도록 설계해야함 !!
        log_prefix = f"./outputs/log_{cfg.exp_name}/{cfg.site}/" + f"{cfg.infer_hour}"

        # 학습의 시간 흐름을 보기 위해서 for loop 안에서 시간 측정 !
        criteria_time = datetime.today()
        str_YMD = criteria_time.strftime("%Y-%m-%d")
        str_HMS = criteria_time.strftime("%H-%M-%S")

        yaml_path = (
            f"{log_prefix}/{cfg.infer_feature}/{cfg.model_name}_{cfg.roc}/"
            + f"{cfg.run_mode}/{str_YMD}/{str_HMS}"
        )
        cfg.log_path = yaml_path

        study_save_path = (
            f"./outputs/log_{cfg_base.exp_name}/"
            f"study_{cfg_base.exp_name}_{cfg.run_mode}.db"
        )

        check = manage_folders(cfg, log_prefix, study_save_path)
        if check == "skip_loop":
            continue

        # run core function
        run_and_save_result(cfg, study_save_path)

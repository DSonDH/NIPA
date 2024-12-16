from typing import Union, List
import os
import numpy as np
import pandas as pd
import joblib
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
import shutil
import time

from copy import deepcopy
from omegaconf import OmegaConf
from utils import (
    logging_callback,
    edit_params_to_optuna_style,
    get_index_of_matching_substring,
)
from utils_preprocess import (
    get_meteo_using_code,
    Custom_kfold_CV,
    data_provider,
    preprocess_pipeline_HTY_and_save,
)
from model.load_model import get_estimator
from utils_metrics import (
    calculate_metrics_regression,
    calculate_metrics_classification,
    record_obs_infer_allCV,
    merge_scores_allCV,
    is_improved_score,
)
from utils_visualize import draw_tr_val_curve, draw_timeseries_plots
from scipy.fft import fft, fftfreq


def pipeline_clsfPretrain(
    cfg: OmegaConf,
    _hparams: dict,
    data_df: pd.DataFrame,
    train_idx: list,
    valid_idx: list,
) -> object:
    """
    설계노트: 이 함수, pipeline_turning_headOnly함수
    pipeline_DL_kfoldCV 안에서 아래 training관련 object를 생성하고
    이 함수로 넘겨주는 방식은, 각 object / 의미단위별로 소스코드가 분리가 되지 않아서
    지저분해보이고 실수하기 쉬운 코드임. OOP개념의 encapsulation과 위배됨.
    내장을 외부에서 함부로 들고다니다가 다시 집어넣는 거지.

    DL tuning logic처럼, 중간에 validation score나 test score가 나쁘면
    early return하지는 않음
    """
    time_now = time.time()
    cfg = deepcopy(cfg)
    cfg.clsfPretrain_gen_dataloader = True

    dataset_tr, dataloader_tr = data_provider(cfg, data_df, train_idx, "train")
    dataset_val, dataloader_val = data_provider(
        cfg, data_df, valid_idx, "val", scaler_from_tr=dataset_tr.scaler
    )

    # get class weight by specified informations
    class_weights = dataloader_tr.dataset.get_class_weight()
    class_weights_clsf = []
    for i in range(len(np.unique(dataset_tr.class_label))):
        mask = dataset_tr.class_label == i
        val = class_weights[mask].mean()
        class_weights_clsf.append(val)
    # normal, moon, typhoon, meteo, toht, (river)

    # each sample weight가 아니라 class wise weight를 줘야함

    # set loss function
    cfg.loss_fn = "cross_entropy"
    loss_fn = select_DL_loss(cfg, class_weights_clsf)

    hparams = deepcopy(_hparams)  # mutable이므로
    hparams["is_clsfPretrain"] = True
    hparams["num_class"] = len(np.unique(dataset_tr.class_label))

    # load model
    model = get_estimator(cfg, hparams)
    model = model.cuda()

    # automatic mixed precision training
    if cfg.use_amp:
        amp_scaler = torch.cuda.amp.GradScaler()

    earlyStopChecker_by_loss = EarlyStopping(
        patience=cfg.early_stop_rounds, checkLoss=True, verbose=cfg.earlyStopVerbose
    )

    optimizer = select_DL_optimizer(
        cfg.optimizer, model, hparams["lr"], weight_decay=cfg.weight_decay
    )

    record = {
        "loss_tr": [],
        "loss_val": [],
        "metric_val": [],
    }
    print("~~~ Train Classification-PreTraining First! ~~~")
    for epoch in range(cfg.train_epochs):
        if cfg.on_debug and epoch >= cfg.debug_N_epoch:
            break

        train_losses = []
        model.train()
        epoch_time = time.time()
        for iter_idx, (batch_x, batch_y, accessories, indices_minibatch) in enumerate(
            dataloader_tr
        ):
            indices_minibatch = indices_minibatch.detach().cpu().numpy()

            if cfg.on_debug and iter_idx > cfg.debug_N_iter:
                break

            infer_train = feedforward_one_batch(model, batch_x)
            loss = calculate_loss(cfg, loss_fn, infer_train, batch_y.long())

            assert loss.isnan() == False, "This model returns nan :( What a waste !"
            train_losses.append(loss.item())

            # print train status periodically
            if (
                cfg.print_per_iter is not None
                and (iter_idx + 1) % cfg.print_per_iter == 0
            ):
                speed = (time.time() - time_now) / cfg.print_per_iter
                print(
                    f"ClsfPreTr)iters: {iter_idx + 1}, epoch: {epoch + 1} | loss: "
                    f"{loss.item():.7f} | speed: {speed:.4f}s/iter"
                )
                time_now = time.time()

            # weight update
            if cfg.use_amp:  # automatic mixed precision training
                amp_scaler.scale(loss).backward()
                amp_scaler.step(optimizer)
                amp_scaler.update()
            else:
                loss.backward()
                optimizer.step()
            optimizer.zero_grad()

        # when finished one epoch
        train_loss = np.average(train_losses)

        # do validation
        print("ClsfPreTr)... validating")
        infer_val, y_val, accessories_val, indices_val = get_evaluation_results_with_y(
            cfg, model, dataloader_val, flag="val"
        )

        # calc validation loss
        assert (
            infer_train.ndim == 2 and infer_val.ndim == 2
        ), "Strange output shape of ClsfPreTr!"

        val_loss = calculate_loss(cfg, loss_fn, infer_val, y_val.long())

        print(f"ClsfPreTr)Epoch: {epoch + 1} time: {time.time() - epoch_time:.1f}sec")
        print(
            f"ClsfPreTr)Epoch: {epoch + 1}, Whole iteration: {len(dataloader_tr)} | "
            f"Train Loss: {train_loss:.7f} valid Loss: {val_loss:.7f} | "
        )

        # earlyStop : val loss 기준
        earlyStopChecker_by_loss(val_loss)
        if earlyStopChecker_by_loss.counter == 0:  # improved !
            best_model = model
            save_model(
                epoch,
                hparams["lr"],
                model,
                f"{cfg.params_save_dir}/best_clsfPreTr_model.pt",
            )
        elif earlyStopChecker_by_loss.early_stop:
            print("\n\nClsfPreTr)!!! Early stopping \n\n")
            break

        # if cfg.model_name != "patchtst":
        custom_learning_rate(optimizer, epoch + 1, cfg.lrAdjOpt, hparams)

        metrics_val = calculate_metrics_classification(
            obs=y_val.detach().cpu().numpy(),
            infer=infer_val.argmax(dim=1).detach().cpu().numpy(),
            num_class=hparams["num_class"],
        )

        # record loss, metrics of validation. (train metrics는 연산량 감소를 위해 생략함)
        record["loss_tr"] += [train_loss]
        record["loss_val"] += [float(val_loss.detach().cpu().numpy())]
        record["metric_val"] += [metrics_val["F1_macro"]]

    record_df = pd.DataFrame(record)
    record_df.to_csv(
        f"{cfg.params_save_dir}/validation_record_clsfPreTr.csv", index=False
    )
    torch.cuda.empty_cache()

    return best_model


def pipeline_self_supervised_learning(
    cfg: OmegaConf,
    _hparams: dict,
    dataloader_tr: callable,
    dataloader_val: callable,
) -> object:
    """
    설계노트: 이 함수, pipeline_turning_headOnly함수
    pipeline_DL_kfoldCV 안에서 아래 training관련 object를 생성하고
    이 함수로 넘겨주는 방식은, 각 object / 의미단위별로 소스코드가 분리가 되지 않아서
    지저분해보이고 실수하기 쉬운 코드임. OOP개념의 encapsulation과 위배됨.
    내장을 외부에서 함부로 들고다니다가 다시 집어넣는 거지.

    DL tuning logic처럼, 중간에 validation score나 test score가 나쁘면
    early return하지는 않음
    """
    time_now = time.time()

    # get class weight by specified informations
    class_weights = dataloader_tr.dataset.get_class_weight()

    # set loss function
    loss_fn = select_DL_loss(cfg, class_weights)

    hparams = deepcopy(_hparams)  # mutable이므로
    hparams["is_selfsupervised"] = True

    # load model
    model = get_estimator(cfg, hparams)
    model = model.cuda()

    # automatic mixed precision training
    if cfg.use_amp:
        amp_scaler = torch.cuda.amp.GradScaler()

    earlyStopChecker_by_loss = EarlyStopping(
        patience=cfg.early_stop_rounds, checkLoss=True, verbose=cfg.earlyStopVerbose
    )

    optimizer = select_DL_optimizer(
        cfg.optimizer, model, hparams["lr"], weight_decay=cfg.weight_decay
    )

    record = {
        "loss_tr": [],
        "loss_val": [],
        "metric_tr": [],
        "metric_val": [],
    }
    print("~~~ Train Self-Supervised Learning First! ~~~")
    for epoch in range(cfg.train_epochs):
        if cfg.on_debug and epoch >= cfg.debug_N_epoch:
            break

        train_losses = []
        model.train()
        epoch_time = time.time()
        for iter_idx, (batch_x, batch_y, accessories, indices_minibatch) in enumerate(
            dataloader_tr
        ):
            indices_minibatch = indices_minibatch.detach().cpu().numpy()

            if cfg.on_debug and iter_idx > cfg.debug_N_iter:
                break

            infer_train = feedforward_one_batch(model, batch_x)

            # 꼼수: model forward과정에서 label y가 바뀌어야함
            batch_y = model.y_ssl_oneBatch

            loss = calculate_loss(cfg, loss_fn, infer_train, batch_y)
            assert loss.isnan() == False, "This model returns nan :( What a waste !"
            train_losses.append(loss.item())

            # print train status periodically
            if (
                cfg.print_per_iter is not None
                and (iter_idx + 1) % cfg.print_per_iter == 0
            ):
                speed = (time.time() - time_now) / cfg.print_per_iter
                print(
                    f"SSL)iters: {iter_idx + 1}, epoch: {epoch + 1} | loss: "
                    f"{loss.item():.7f} | speed: {speed:.4f}s/iter"
                )
                time_now = time.time()

            # weight update
            if cfg.use_amp:  # automatic mixed precision training
                amp_scaler.scale(loss).backward()
                amp_scaler.step(optimizer)
                amp_scaler.update()
            else:
                loss.backward()
                optimizer.step()
            optimizer.zero_grad()

        # when finished one epoch
        train_loss = np.average(train_losses)

        # do validation
        print("SSL)... validating")
        infer_val, y_val, accessories_val, indices_val = get_evaluation_results_with_y(
            cfg, model, dataloader_val, flag="val"
        )

        # calc validation loss
        assert (
            infer_train.ndim == 4 and infer_val.ndim == 4
        ), "Strange output shape of SSL!"

        val_loss = calculate_loss(cfg, loss_fn, infer_val, y_val)

        print(f"SSL)Epoch: {epoch + 1} time: {time.time() - epoch_time:.1f}sec")
        print(
            f"SSL)Epoch: {epoch + 1}, Whole iteration: {len(dataloader_tr)} | "
            f"Train Loss: {train_loss:.7f} valid Loss: {val_loss:.7f} | "
        )

        # earlyStop : val loss 기준
        earlyStopChecker_by_loss(val_loss)
        if earlyStopChecker_by_loss.counter == 0:  # improved !
            best_model = model
            save_model(
                epoch,
                hparams["lr"],
                model,
                f"{cfg.params_save_dir}/best_selfsupervised_model.pt",
            )
        elif earlyStopChecker_by_loss.early_stop:
            print("\n\nSSL)!!! Early stopping \n\n")
            break

        # if cfg.model_name != "patchtst":
        custom_learning_rate(optimizer, epoch + 1, cfg.lrAdjOpt, hparams)

        metrics_val = calculate_metrics_regression(
            gt=y_val.detach().cpu().numpy(),
            infer=infer_val.detach().cpu().numpy(),
            is_selfsupervised=True,
        )

        # record loss, metrics of validation. (train metrics는 연산량 감소를 위해 생략함)
        record["loss_tr"] += [train_loss]
        record["loss_val"] += [float(val_loss.detach().cpu().numpy())]
        record["metric_val"] += [metrics_val[cfg.best_criteria]]

    torch.cuda.empty_cache()

    return best_model


def transfer_weights(model_preTrain, model, exclude_head=True, device="cpu"):
    new_state_dict = model_preTrain.state_dict()

    matched_layers = 0
    unmatched_layers = []
    for name, param in model.state_dict().items():
        if exclude_head and "head" in name:
            continue

        if name in new_state_dict and new_state_dict[name].shape == param.shape:
            matched_layers += 1
            param.copy_(new_state_dict[name])
        else:
            unmatched_layers.append(name)
            # these are weights that weren't in the original model, such as a new head

    if matched_layers == 0:
        raise Exception("No shared weight names were found between the models")

    if len(unmatched_layers) > 0:
        print(f"check unmatched_layers: {unmatched_layers}")

    print(f"weights successfully transferred!\n")

    model = model.to(device)
    return model


def freeze(model: object, freeze_where: str = "head"):
    if hasattr(model.model, freeze_where):
        # print('model head is available')
        for param in model.model.parameters():
            param.requires_grad = False
        for param in model.model.head.parameters():
            param.requires_grad = True
        # print('model is frozen except the head')


def unfreeze(model: object):
    for param in model.model.parameters():
        param.requires_grad = True


def pipeline_turning_headOnly(
    cfg: OmegaConf,
    model: object,
    _hparams: dict,
    dataloader_tr: callable,
    dataloader_val: callable,
    record: dict,
) -> object:
    time_now = time.time()

    # get class weight by specified informations
    class_weights = dataloader_tr.dataset.get_class_weight()

    # set loss function
    loss_fn = select_DL_loss(cfg, class_weights)

    hparams = deepcopy(_hparams)  # mutable이므로

    # automatic mixed precision training
    if cfg.use_amp:
        amp_scaler = torch.cuda.amp.GradScaler()

    earlyStopChecker_by_loss = EarlyStopping(
        patience=cfg.early_stop_rounds, checkLoss=True, verbose=cfg.earlyStopVerbose
    )

    optimizer = select_DL_optimizer(
        cfg.optimizer, model, hparams["lr"], weight_decay=cfg.weight_decay
    )

    # dummy index for scaling work
    idx_col_output = get_index_of_matching_substring(
        keywords=cfg.infer_features, pool=dataloader_tr.dataset.cols_3d
    )
    idx_for_scaler = get_index_of_matching_substring(
        keywords=cfg.infer_features, pool=dataloader_tr.dataset.df.columns
    )

    assert len(idx_col_output) < 2, "many to many 실질적 구현은 아직 안됨"
    if isinstance(idx_col_output, list):
        idx_col_output = idx_col_output[0]

    if isinstance(idx_for_scaler, list):
        idx_for_scaler = idx_for_scaler[0]

    print("----- After Self-Supervised Learning, Turning Head Only -----")
    for epoch in range(cfg.freeze_epochs):
        train_losses = []
        model.train()
        epoch_time = time.time()
        for iter_idx, (batch_x, batch_y, accessories, indices_minibatch) in enumerate(
            dataloader_tr
        ):
            indices_minibatch = indices_minibatch.detach().cpu().numpy()

            infer_train = feedforward_one_batch(model, batch_x)

            loss = calculate_loss(cfg, loss_fn, infer_train, batch_y)

            assert loss.isnan() == False, "This model returns nan :( What a waste !"
            train_losses.append(loss.item())

            # print train status periodically
            if (
                cfg.print_per_iter is not None
                and (iter_idx + 1) % cfg.print_per_iter == 0
            ):
                speed = (time.time() - time_now) / cfg.print_per_iter
                print(
                    f"HeadTuning)iters: {iter_idx + 1}, epoch: {epoch + 1} | loss: "
                    f"{loss.item():.7f} | speed: {speed:.4f}s/iter"
                )
                time_now = time.time()

            if cfg.use_amp:  # automatic mixed precision training
                amp_scaler.scale(loss).backward()
                amp_scaler.step(optimizer)
                amp_scaler.update()
            else:
                loss.backward()
                optimizer.step()

            optimizer.zero_grad()

        # when finished one epoch
        train_loss = np.average(train_losses)

        # do validation
        print("HeadTuning)... validating")
        infer_val, y_val, accessories_val, indices_val = get_evaluation_results_with_y(
            cfg, model, dataloader_val, flag="val"
        )

        # calc validation loss
        if infer_val.ndim == 3 and infer_val.shape[2] > 1:  # many-to-many
            infer_val = infer_val[..., idx_col_output]
        else:
            infer_val = infer_val[..., -1]

        val_loss = calculate_loss(cfg, loss_fn, infer_val, y_val)

        print(f"HeadTuning)Epoch: {epoch + 1} time: {time.time() - epoch_time:.1f}sec")
        print(
            f"HeadTuning)Epoch: {epoch + 1}, Whole iteration: {len(dataloader_tr)} | "
            f"Train Loss: {train_loss:.7f} valid Loss: {val_loss:.7f} | "
        )

        # 기존 earlyStop : loss 기준
        earlyStopChecker_by_loss(val_loss)
        if earlyStopChecker_by_loss.counter == 0:  # improved !
            best_model = model
            save_model(
                epoch,
                hparams["lr"],
                model,
                f"{cfg.params_save_dir}/best_selfsupervised_model.pt",
            )
        elif earlyStopChecker_by_loss.early_stop:
            print("\n\nHeadTuning)!!! Early stopping \n\n")
            break

        # if cfg.model_name != "patchtst":
        custom_learning_rate(optimizer, epoch + 1, cfg.lrAdjOpt, hparams)
        # edited_params.lr는 안바뀜. 현재 학습도는 optimizer의 값만 바뀜.

        # selec feature of interest
        # FIXME dataloader_te.dataset.df.shape[1] 를 써야할수도 있음
        y_val_dummy = torch.zeros((len(y_val), cfg.pred_len, cfg.fixed_params.enc_in))
        y_val_dummy[..., idx_for_scaler] = y_val
        y_val = dataloader_val.dataset.inverse_transform(y_val_dummy)[
            ..., idx_for_scaler
        ]

        if infer_val.ndim == 3 and infer_val.shape[2] > 1:
            infer_val = dataloader_tr.dataset.inverse_transform(infer_val)[
                ..., idx_col_output
            ]
        else:
            infer_val_dummy = torch.zeros(
                (len(y_val), cfg.pred_len, cfg.fixed_params.enc_in)
                # FIXME dataloader_te.dataset.df.shape[1] 를 써야할수도 있음
            )
            infer_val_dummy[..., idx_for_scaler] = infer_val
            infer_val = dataloader_tr.dataset.inverse_transform(infer_val_dummy)[
                ..., idx_for_scaler
            ]

        metrics_val = calculate_metrics_regression(gt=y_val, infer=infer_val)

        # record loss, metrics of validation. (train metrics는 연산량 감소를 위해 생략함)
        record["loss_tr"] += [train_loss]
        record["loss_val"] += [float(val_loss.detach().cpu().numpy())]
        record["metric_val"] += [metrics_val[cfg.best_criteria]]

    torch.cuda.empty_cache()

    return best_model, record


def pipeline_DL_kfoldCV(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    data_df: pd.DataFrame,
    # df_debug: pd.DataFrame,
) -> tuple:
    """
    NIPA 사업을 위한 image based or multimodal 시공간 예측 학습 코드
    """
    if data_df is not None:
        assert data_df.dtypes.value_counts().size > 0, "No any feature is remained !"
    print("dl additional data processing start")

    # deep learning model loading preparation
    hparams = {}
    if cfg.n_trials == 1:
        hparams = dict(cfg.default_params)
    else:
        # new suggested hparams는 cv밖에서 만들어서 cv별 동일하게 적용
        hparams = edit_params_to_optuna_style(trial, deepcopy(cfg.tuning_params))
    hparams.update(cfg.fixed_params)
    hparams["device"] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.class_weight_regulator = hparams["class_weight_regulator"]

    """⭐ kfold cv evaluation start"""
    # iterate through cv k-split: test기간이 1년으로 잡히면 for loop 한번만 돈다.
    cv_idx = 0
    scores_cv_list = []
    obs_infer_allCV = pd.DataFrame()
    cv = Custom_kfold_CV(cfg)
    for train_idx, valid_idx, test_idx in cv.split_kfold(indices=data_df.index):
        cv_idx += 1
        cfg.cv_idx = cv_idx

        dataset_tr, dataloader_tr = data_provider(cfg, data_df, train_idx, "train")
        dataset_val, dataloader_val = data_provider(
            cfg, data_df, valid_idx, "val", scaler_from_tr=dataset_tr.scaler
        )
        dataset_te, dataloader_te = data_provider(
            cfg, data_df, test_idx, "test", scaler_from_tr=dataset_tr.scaler
        )

        data_providers = {
            "dataset_tr": dataset_tr,
            "dataset_val": dataset_val,
            "dataset_te": dataset_te,
            "dataloader_tr": dataloader_tr,
            "dataloader_val": dataloader_val,
            "dataloader_te": dataloader_te,
        }
        joblib.dump(
            data_providers,
            f"{cfg.log_path}/data_providers_cv{cv_idx}.h5",
        )

        # input feature 있고 없고에 따라서 달라지므로 여기서 확인하기로 함
        cfg.enc_in = dataset_tr.x.shape[-1]
        cfg.dec_in = dataset_tr.x.shape[-1]
        hparams["enc_in"] = cfg.enc_in
        hparams["dec_in"] = cfg.dec_in

        obs_infer_allCV.index = dataloader_te.dataset.time_indices_final[
            : len(dataloader_te) * cfg.batch_size
        ]
        if cfg.on_debug:
            obs_infer_allCV = obs_infer_allCV[
                : cfg.debug_N_trial * dataloader_te.batch_size
            ]

        # get class weight by specified informations
        class_weights = dataset_tr.get_class_weight()

        # load model
        model = get_estimator(cfg, hparams)
        model = model.cuda()

        earlyStopChecker_by_loss = EarlyStopping(
            patience=cfg.early_stop_rounds, checkLoss=True, verbose=cfg.earlyStopVerbose
        )

        optimizer = select_DL_optimizer(
            cfg.optimizer, model, hparams["lr"], weight_decay=cfg.weight_decay
        )

        loss_fn = select_DL_loss(cfg, class_weights)

        # automatic mixed precision training
        if cfg.use_amp:
            amp_scaler = torch.cuda.amp.GradScaler()

        if cfg.model_name == "patchtst":
            assert (
                cfg.pct_start is not None
            ), "pct_start should be specified; default 0.3"
            # scheduler = lr_scheduler.OneCycleLR(
            #     optimizer=optimizer,
            #     steps_per_epoch=len(dataloader_tr),
            #     pct_start=cfg.pct_start,
            #     epochs=cfg.train_epochs,
            #     max_lr=hparams["lr"],
            # )

        record = {
            "loss_tr": [],
            "loss_val": [],
            "metric_tr": [],
            "metric_val": [],
        }

        # ⭐ self-supervised learning pipeline
        if cfg.is_selfsupervised or cfg.is_clsfPretrain:
            print(f"{cfg.exp_name}, {cfg.station} ongoing...")

            if cfg.is_selfsupervised:
                # do SSL first, then do fine-tuning
                model_meta = pipeline_self_supervised_learning(
                    cfg, hparams, dataloader_tr, dataloader_val
                )
            elif cfg.is_clsfPretrain:
                # 얘는 regressor classification 이런식으로 task가 다르므로
                # dataloader도 달라져야함 ...
                model_meta = pipeline_clsfPretrain(
                    cfg, hparams, data_df, train_idx, valid_idx
                )

            # 기존 모델에 SSL weight 적용
            transfer_weights(
                model_meta, model, exclude_head=True, device=hparams["device"]
            )

            # fintune the pretrained model.
            # First, the entire model is freezed, only head is trained
            # up to a freeze_epochs number.
            # Then the model is unfreezed and the entire model is trained

            # print("Finetune only the head")
            # freeze(model, freeze_where="head")
            # model, record = pipeline_turning_headOnly(
            #     cfg, model, hparams, dataloader_tr, dataloader_val, record
            # )
            # unfreeze(model)

        time_now = time.time()

        # 기존 가정: many-to-many라면, input feature에 infer_feature가 포함되야함
        # 새로운 가정: 그걸 깨면 scaler는 input feature, output feature 모두 가지곤 있어야함
        # col_input_idx, col_output_idx로 나눔
        idx_col_input = get_index_of_matching_substring(
            keywords=dataset_tr.cols_3d, pool=dataset_tr.cols_3d
        )
        idx_col_output = get_index_of_matching_substring(
            keywords=cfg.infer_features, pool=dataset_tr.cols_3d
        )
        idx_for_scaler = get_index_of_matching_substring(
            keywords=cfg.infer_features, pool=dataset_tr.df.columns
        )

        assert len(idx_col_output) < 2, "many to many 실질적 구현은 아직 안됨"
        if isinstance(idx_col_output, list):
            idx_col_output = idx_col_output[0]

        if isinstance(idx_for_scaler, list):
            idx_for_scaler = idx_for_scaler[0]

        # weighted loss setting
        if cfg.loss_fn == "mse_weighted":
            weight_threshold = (
                cfg.mse_weight_criteria - dataset_tr.scaler.mean_[idx_for_scaler]
            ) / dataset_tr.scaler.var_[idx_for_scaler]
            loss_fn.weight_threshold = weight_threshold

        for epoch in range(cfg.train_epochs):
            if cfg.on_debug and epoch >= cfg.debug_N_epoch:
                break

            train_losses = []
            model.train()
            epoch_time = time.time()
            print(f"********** start training an epoch of cv {cv_idx} **********")
            for iter_idx, (
                batch_x,
                batch_y,
                accessories,
                indices_minibatch,
            ) in enumerate(dataloader_tr):
                if cfg.on_debug and iter_idx > cfg.debug_N_iter:
                    break

                if cfg.fill_missing_modal:
                    infer_train = feedforward_one_batch(
                        model, batch_x, fill_missing_modal=True, accessory=accessories
                    )
                else:
                    infer_train = feedforward_one_batch(model, batch_x)

                # if many-to-many, selec feature of interest
                if infer_train.ndim == 3 and infer_train.shape[2] > 1:
                    infer_train = infer_train[..., idx_col_output]
                else:
                    infer_train = infer_train[..., -1]

                # training과정에서는 ML과 마찬가지로
                # inverseTransformer를 적용하지 않은채 loss 계산함: 그러면 모델 학습이 이상하게 되려나 ?
                # MSE수식 상 diff는 전혀 차이가 없고, inverse standard scaling는 sigma^2 값의 차이만 존재함.
                indices_minibatch = indices_minibatch.detach().cpu().numpy()
                loss = calculate_loss(cfg, loss_fn, infer_train, batch_y)
                # loss.isnan()이면 return trash results and skip tuning trial
                if loss.isnan():
                    print("This model returns nan :( What a waste !\n\n")
                    trashScore_dict = {
                        f"{cfg.best_criteria}": 9999.0 if cfg.is_regressor else 0.0,
                        "this_score_is_dummy_trash": -9999.0,
                    }
                    return trashScore_dict, obs_infer_allCV, model

                train_losses.append(loss.item())

                # print train status periodically
                if (
                    cfg.print_per_iter is not None
                    and (iter_idx + 1) % cfg.print_per_iter == 0
                ):
                    speed = (time.time() - time_now) / cfg.print_per_iter
                    print(
                        f"iters: {iter_idx + 1}, epoch: {epoch + 1} | loss: "
                        f"{loss.item():.7f} | speed: {speed:.4f}s/iter"
                    )
                    time_now = time.time()

                if cfg.use_amp:  # automatic mixed precision training
                    amp_scaler.scale(loss).backward()
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                optimizer.zero_grad()

            # when finished one epoch
            train_loss = np.average(train_losses)

            # do validation
            print("... validating")
            infer_val, y_val, accessories_val, indices_val = (
                get_evaluation_results_with_y(cfg, model, dataloader_val, flag="val")
            )

            if infer_val.isnan().any():
                """모델이 nan 뱉자마자 cv1~3 종료, tuning trial 종료
                1. 모델이 nan 반환하는 현상을 7가지 정도 방법들로 없앨 수 있음.
                    따라서 모델 혹은 데이터를 디버깅하는게 우선임.
                2. 그럼에도 안되면... 추후 다시 모델이 정상화 될 가능성 없고,
                    성능평가도 무의미하므로 조기 반환! 이 trial 무시.
                """
                print("This model returns nan :( What a waste !\n\n")
                trashScore_dict = {
                    f"{cfg.best_criteria}": 9999.0 if cfg.is_regressor else 0.0,
                    "this_score_is_dummy_trash": -9999.0,
                }
                return trashScore_dict, obs_infer_allCV, model

            # select feature of interest
            if infer_val.ndim == 3 and infer_val.shape[2] > 1:  # many-to-many
                infer_val = infer_val[..., idx_col_output]
            else:
                infer_val = infer_val[..., -1]

            val_loss = calculate_loss(cfg, loss_fn, infer_val, y_val)

            print(f"Epoch: {epoch + 1} time: {time.time() - epoch_time:.1f}sec")
            print(
                f"Epoch: {epoch + 1}, Whole iteration: {len(dataloader_tr)} | "
                f"Train Loss: {train_loss:.7f} valid Loss: {val_loss:.7f} | "
            )

            # 기존 earlyStop : loss 기준
            earlyStopChecker_by_loss(val_loss)
            if earlyStopChecker_by_loss.counter == 0:  # improved !
                best_model = model
                save_model(
                    epoch,
                    hparams["lr"],
                    model,
                    f"{cfg.params_save_dir}/best_model.pt",
                )
            elif earlyStopChecker_by_loss.early_stop:
                print("\n\n!!! Early stopping \n\n")
                break

            custom_learning_rate(optimizer, epoch + 1, cfg.lrAdjOpt, hparams)

            """ 신규 추가 earlyStop : metric 기준
            early stop round 1회는 돌도록 보장 하되, 그 이후 성능 엉망이면 
            얄짤없이 모든 cv split 모두 종료하고 다음 tiral로 넘어감 (return함)
            """
            # selec feature of interest
            y_val_dummy = torch.zeros(
                (len(y_val), cfg.pred_len, dataset_tr.df.shape[1])
            )
            y_val_dummy[..., idx_for_scaler] = y_val  # N x time x n_features
            y_val = dataset_val.inverse_transform(y_val_dummy)[..., idx_for_scaler]

            infer_val_dummy = torch.zeros(
                (len(y_val), cfg.pred_len, dataset_tr.df.shape[1])
            )
            infer_val_dummy[..., idx_for_scaler] = infer_val
            infer_val = dataset_tr.inverse_transform(infer_val_dummy)[
                ..., idx_for_scaler
            ]

            metrics_val = calculate_metrics_regression(
                gt=y_val, infer=infer_val, calc_for_each24h=True
            )

            # record loss, metrics of validation. (train metrics는 연산량 감소를 위해 생략함)
            record["loss_tr"] += [train_loss]
            record["loss_val"] += [float(val_loss.detach().cpu().numpy())]
            record["metric_val"] += [metrics_val[cfg.best_criteria]]

            # early stop
            if (
                cfg.valid_score_early_break_N_epoch <= epoch
                and is_early_stoppable_by_metrics(cfg, metrics_val)
            ):  # 한 cv의 validation이 안좋더라도 전체가 안좋을거라는
                # 빠른(극단적인) 판단으로 시간낭비 줄이고자 함
                print("validation performance not good ! do DL early stop !")
                trashScore_dict = {
                    f"{cfg.best_criteria}": 9999.0 if cfg.is_regressor else 0.0,
                    "this_score_is_dummy_trash": -9999.0,
                }
                return trashScore_dict, obs_infer_allCV, model

        if cfg.save_tr_val_curve:
            draw_tr_val_curve(cfg, record)

        # get k fold cv test_score
        print(f"\n--------start evaluation of cv {cv_idx}--------")
        model = best_model  # best모델로 평가해야지, 마지막 모델로 하면 엉터리 결과임 !!
        infer_te, y_te, accessories_te, indices_te = get_evaluation_results_with_y(
            cfg, model, dataloader_te, flag="test"
        )

        if infer_te.ndim == 3 and infer_te.shape[2] > 1:
            infer_te = infer_te[..., idx_col_output]
        else:
            infer_te = infer_te[..., -1]

        infer_te_dummy = torch.zeros(
            (len(y_te), cfg.pred_len, dataloader_te.dataset.df.shape[1])
        )
        infer_te_dummy[..., idx_for_scaler] = infer_te
        infer_te = dataset_tr.inverse_transform(infer_te_dummy)[..., idx_for_scaler]

        # selec feature of interest
        y_te_dummy = torch.zeros(
            (len(y_te), cfg.pred_len, dataloader_te.dataset.df.shape[1])
        )
        y_te_dummy[..., idx_for_scaler] = y_te
        y_te = dataset_tr.inverse_transform(y_te_dummy)[..., idx_for_scaler]

        # TODO target 시기별로 성능 계산하기?
        metrics_test = calculate_metrics_regression(
            gt=y_te, infer=infer_te, calc_for_each24h=True
        )
        y_te = pd.DataFrame(
            y_te,
            columns=[f"{cfg.infer_feature}_future{i}" for i in cfg.infer_hour_decoded],
        )

        # merge each CV metrics and outputs
        scores_cv_list.append(metrics_test)

        assert len(obs_infer_allCV) == len(infer_te), "test set length mismatch!"

        obs_infer_allCV = record_obs_infer_allCV(
            cfg, y_te, infer_te, obs_infer_allCV, cv_idx
        )

        # 한 cv 끝나면 early stop ml처럼 early stop check
        if is_early_stoppable_by_metrics(cfg, metrics_test):
            print("test performance not good !! do DL early stop !!")
            scores_dict = merge_scores_allCV(
                cfg, list(metrics_test.keys()), scores_cv_list
            )
            return scores_dict, obs_infer_allCV, best_model

    # k fold evaluation done. merge cross validation results.
    # CV들만 평균내고 시간에 따른 리스트를 스칼라로 뭉개면 안됨.
    scores_dict = merge_scores_allCV(cfg, list(metrics_test.keys()), scores_cv_list)
    print(cfg.exp_name)
    print(scores_dict, "\n")

    torch.cuda.empty_cache()

    return scores_dict, obs_infer_allCV, best_model


def feedforward_one_batch(
    model: callable,
    batch_x: torch.tensor,
    fill_missing_modal: bool = False,
    accessory: dict = None,
) -> List[torch.tensor]:
    """get result of each batch
    체크할 것 : model 입력자료로 x만 들어가는지 / x, y 둘 다 들어가는지
    """
    batch_x = batch_x.cuda()
    if fill_missing_modal:
        # 모든 모델 class에서 이런 인터페이스가 구현안되있을 수 있으므로
        # 여기서 분기하는게 맞는 설계인듯
        infer = model(batch_x, accessory)
    else:
        infer = model(batch_x)

    return infer  # pred.detach().cpu().numpy()


def get_evaluation_results_with_y(
    cfg: OmegaConf, model: callable, dataLoader: callable, flag: str = None
) -> torch.tensor:
    """설계노트:
    iteration 마다 detach(), cpu()호출하는게 병목이니깐 pre-allocation으로 한번에 가져오자!
    output크기가 크면 메모리 부족해서 다른 방안 마련해야 함.
    """
    assert flag == "val" or flag == "test", "flag should be val or test !"

    # number of total instances
    if cfg.on_debug:
        output_num_instances = cfg.debug_N_trial * dataLoader.batch_size
    else:
        if flag == "val":
            output_num_instances = len(dataLoader) * dataLoader.batch_size
        else:
            if dataLoader.drop_last:
                output_num_instances = len(dataLoader) * dataLoader.batch_size
            else:
                output_num_instances = len(dataLoader.dataset)

    output_concat = None
    y_concat = None
    accessories_concat = {}
    indices_concat = []

    model.eval()
    with torch.no_grad():
        idx = 0
        for batch_x_obs, batch_y, accessories, indices in dataLoader:
            accessories_concat.update(accessories)
            indices_concat.extend(indices.detach().cpu().numpy())

            if cfg.on_debug and idx == cfg.debug_N_trial:
                break

            if hasattr(cfg, "fill_missing_modal") and cfg.fill_missing_modal:
                pred = feedforward_one_batch(
                    model, batch_x_obs, fill_missing_modal=True, accessory=accessories
                )
            else:
                pred = feedforward_one_batch(model, batch_x_obs)

            if pred.ndim == 4:  # [bs x n_vars x num_patch x patch_len]
                if output_concat is None:
                    output_cat_size = [output_num_instances, *list(pred.size()[1:])]
                    output_concat = torch.empty(  # B x T x 1
                        output_cat_size, dtype=pred.dtype, device=pred.device
                    )
                    # detach: computation graph를 끊어서 gradient가 흘러들어가지 않게 함
                    # clone: 새로운 메모리 덩어리를 만듦 detach안하면 gradient계산에 영향 줄수도 있음
                    # detach().clone()이 clone().detach()보다 빠르다고 함
                    # https://hongl.tistory.com/363
                    y_concat = output_concat.detach().clone()

                output_concat[idx * pred.shape[0] : (idx + 1) * pred.shape[0], :] = pred
                y_concat[idx * pred.shape[0] : (idx + 1) * pred.shape[0], :] = (
                    model.y_ssl_oneBatch
                )

            elif pred.ndim == 3:  # B x T x C
                if output_concat is None:
                    output_cat_size = [
                        output_num_instances,
                        *list(pred.size()[1:]),
                    ]
                    output_concat = torch.empty(  # B x T x 1
                        output_cat_size, dtype=pred.dtype, device=pred.device
                    )

                    # FIXME output feature가 하나라는 가정
                    y_concat = torch.empty(  # B x T x 1
                        output_cat_size[:-1], dtype=pred.dtype, device=pred.device
                    )
                # pred_results.extend(pred.detach().cpu().numpy())
                # cpu로 변환하는게 병목임. 이를 수정하면 1/10로 시간 단축 가능!
                output_concat[idx * pred.shape[0] : (idx + 1) * pred.shape[0], :] = pred
                y_concat[idx * pred.shape[0] : (idx + 1) * pred.shape[0], :] = (
                    torch.Tensor(batch_y)
                )
            else:
                if cfg.is_clsfPretrain:
                    if output_concat is None:
                        output_cat_size = [output_num_instances, pred.size()[1]]
                        output_concat = torch.empty(  # B x C
                            output_cat_size, dtype=pred.dtype, device=pred.device
                        )
                        y_concat = torch.empty(  # B (label들이 1d로 쭉...)
                            output_cat_size[0], dtype=pred.dtype, device=pred.device
                        )
                    output_concat[
                        idx * pred.shape[0] : (idx + 1) * pred.shape[0], :
                    ] = pred
                    y_concat[idx * pred.shape[0] : (idx + 1) * pred.shape[0]] = (
                        torch.Tensor(batch_y)
                    )
                else:
                    raise ValueError("output shape is not valid !")

            idx += 1

    assert output_concat is not None, "no output extracted !"
    assert y_concat is not None, "no y extracted !"

    return output_concat, y_concat, accessories_concat, indices_concat


def manage_folders(
    cfg: OmegaConf,
    log_prefix: str,
    study_name: str,
) -> str:
    # log folder 관리
    if cfg.n_trials == 1:
        os.makedirs(cfg.log_path)
        return "it's singlerun"

    # multirun: 시간 빼고 폴더 존재 확인함.
    if not os.path.exists(
        f"{log_prefix}/{cfg.infer_feature}/{cfg.model_name}_{cfg.roc}/{cfg.run_mode}"
    ):
        os.makedirs(cfg.log_path)
        return "directory_generated"

    # if folder exist already
    if not cfg.on_debug:
        print(
            f"\n{log_prefix}/{cfg.infer_feature}/"
            + f"/{cfg.model_name}_{cfg.roc} multirun already done !"
        )
        return "skip_loop"

    # 디버깅중이면 코드 자주 반복해서 돌릴거니깐...
    os.makedirs(cfg.log_path)
    if os.path.exists(study_name):
        # 디버깅 모드에서 폴더만 지우고 db안지우면 다음 디버깅에 0아니라 1부터 trial 폴더 생김
        os.remove(study_name)
    return "directory_generated"


def run_and_save_result(
    cfg: OmegaConf,
    study_save_path: str,
) -> None:
    study = optuna.create_study(
        study_name=(
            f"{cfg.station}_{cfg.site}_{cfg.infer_hour}_{cfg.infer_feature}_"
            + f"{cfg.model_name}_{cfg.roc}_{cfg.run_mode}"
        ),
        direction=cfg.direction,
        storage=f"sqlite:///{study_save_path}",
        load_if_exists=True,
    )

    # save current running config.
    OmegaConf.save(cfg, f"{cfg.log_path}/config_params(barelyUsed).yaml")

    if cfg.n_trials == 1:
        main_for_optuna(0, cfg)
        return

    # suppress message printed after each trial finished.
    optuna.logging.set_verbosity(optuna.logging.WARN)

    study.optimize(
        lambda trial: main_for_optuna(trial, cfg),
        n_trials=cfg.n_trials,
        n_jobs=1,
        gc_after_trial=True,
        timeout=cfg.timeout,
        callbacks=[logging_callback],
    )
    # optuna 는 objective function을 넘겨줘야하는데,
    # 사용자가 추가로 arg넘겨주려면 (나는 cfg 넘겨주고픔)
    # 공식문서에 따르면, 이상한 짓을 해야함.
    # 클래스로 만들던, lambda를 쓰던 해야함. 난 람다함수 씀.

    # save best params and best metrics
    # 실제 실험 당시 configure 저장
    OmegaConf.save(cfg, f"{cfg.log_path}/used_params.yaml")
    OmegaConf.save(
        study.best_params,
        f"{cfg.log_path}/best_params_{cfg.site}.yaml",
    )
    shutil.copy(
        f"{cfg.log_path}/{study.best_trial.number}/metrics_{cfg.site}.yaml",
        f"{cfg.log_path}/best_metrics_{cfg.site}_bestNumber({study.best_trial.number}).yaml",
    )

    # deep learning best model 저장
    if cfg.is_deeplearning and os.path.exists(
        f"{cfg.log_path}/{study.best_trial.number}/best_model.pt"
    ):
        shutil.copy(
            f"{cfg.log_path}/{study.best_trial.number}/best_model.pt",
            f"{cfg.log_path}/best_model_{cfg.site}.pt",
        )
        if cfg.is_selfsupervised:
            shutil.copy(
                f"{cfg.log_path}/{study.best_trial.number}/best_selfsupervised_model.pt",
                f"{cfg.log_path}/best_selfsupervised_model.pt",
            )


def record_feature_importance(
    cfg: OmegaConf, X_obs: pd.DataFrame, model: object, typhoon_cols: list
):
    """
    with X_obs and a given model, get feature importance and save it as csv file
    """
    # fi_dict = {k: v for k, v in zip(X_obs.columns, model.feature_importances_)}
    df_fi = pd.DataFrame.from_dict(
        {
            "feature_name": X_obs.columns,
            "importance": model.feature_importances_,
        },
    )
    df_fi.importance = df_fi.importance / df_fi.importance.sum() * 100
    df_fi.sort_values(by="importance", ascending=False, inplace=True)
    df_fi.to_csv(
        f"results/feature_importance/feature_importance_{cfg.station}_{cfg.exp_name}.csv"
    )

    dict_sum = {}
    _sum = 0
    items = []
    cols = list(X_obs.filter(like="01").columns)
    cols.extend(typhoon_cols)
    for col_name in cols:
        if "lag" in col_name.split("_")[-1]:
            col = col_name.split("_")[0]
        elif "lag" in col_name.split("_")[0]:
            col = col_name.split("_")[2]
        else:
            col = col_name

        indices = [i for i, name in enumerate(df_fi.feature_name) if col in name]
        dict_sum.update({col: df_fi.iloc[indices].importance.sum()})
        items.extend(df_fi.iloc[indices].feature_name.values)
        _sum += df_fi.iloc[indices].importance.sum()

    df_fi_sum = pd.DataFrame.from_dict(
        {
            "feature_name": dict_sum.keys(),
            "importance": dict_sum.values(),
        },
    )
    df_fi_sum.sort_values(by="importance", ascending=False, inplace=True)

    if df_fi_sum.importance.sum() < 100:
        print(set(X_obs.columns) - set(items))

    df_fi_sum.to_csv(
        f"results/feature_importance/feature_importance_sum_{cfg.station}_{cfg.exp_name}.csv"
    )


def save_model(epoch: int, lr: float, model: object, save_path: str) -> None:
    torch.save({"epoch": epoch, "lr": lr, "model": model.state_dict()}, save_path)
    print("saved model in ", save_path)


def load_model(model, file_name):
    if not os.path.exists(file_name):
        print(f"{file_name} do not exist!!! We cannot load that model\n\n")
        return

    with open(file_name, "rb") as f:
        checkpoint = torch.load(f, map_location=lambda storage, loc: storage)
        print("This model was trained for {} epochs".format(checkpoint["epoch"]))
        model.load_state_dict(checkpoint["model"])
        epoch = checkpoint["epoch"]
        lr = checkpoint["lr"]
        print("loaded the model...", file_name, "now lr:", lr, "now epoch:", epoch)
    return model, lr, epoch


def is_early_stoppable_by_metrics(cfg: OmegaConf, scores: dict):
    """Early-stop judgement. Used in both ml and dl code."""

    # one clsf / rgrs
    # simple rgrs, time-seires multi-output 인 경우
    #    output names 가 없으면 best metric 모든 아이템들의 평균을 기준으로 판단함.
    if cfg.is_regressor:
        return scores[f"{cfg.best_criteria}"] >= cfg.regression_earlystop_score

    return scores[f"{cfg.best_criteria}"] <= (1 / cfg.num_class)


class EarlyStopping:
    def __init__(
        self,
        patience: int = 7,
        delta: float = 0.0,
        checkLoss: bool = True,
        verbose: bool = True,
    ):
        self.patience = patience
        self.delta = delta
        self.checkLoss = checkLoss  # is it loss to watch? acc or loss
        self.verbose = verbose
        self.counter = 0
        self.early_stop = False
        self.best_score = np.inf if checkLoss else 0.0

    def __call__(self, score: float) -> None:
        """inspect early stopping criteria"""

        if self.checkLoss:
            is_improved = (score - self.best_score) < -self.delta
        else:
            #  regression인 경우, score가 낮을수록 좋고
            # classification인 경우, score가 높을수록 좋음
            assert False, "Write your elegant code here !"
            is_improved = (score - self.best_score) > self.delta

        if is_improved:  # good epoch
            if self.verbose:
                print(
                    f"Validation improved!! "
                    f"({self.best_score:.6f} --> {score:.6f})."
                )
            self.best_score = score
            self.counter = 0

        else:  # bad epoch
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")

            if self.counter >= self.patience:
                self.early_stop = True


def select_optimizer(optimizer_name: str, model: callable, lr: float):
    """set deep learing optimizer"""
    if optimizer_name == "AdamW":
        model_optim = optim.AdamW(model.parameters(), lr=lr)
    elif optimizer_name == "Adam":
        model_optim = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "SGD":
        model_optim = optim.SGD(model.parameters(), lr=lr)
    else:
        raise ValueError

    return model_optim


def custom_learning_rate(
    optimizer: object,
    epoch: int,
    lrAdjOpt: int,
    model_params: dict,
    scheduler: object = None,
) -> None:
    if lrAdjOpt == 1:
        lr_adjust = {epoch: model_params["lr"] * (0.95 ** (epoch // 1))}

    elif lrAdjOpt == 2:  # 수동 lr 조정방법
        lr_adjust = {
            0: 0.0001,
            5: 0.0005,
            10: 0.001,
            20: 0.0001,
            30: 0.00005,
            40: 0.00001,
            70: 0.000001,
        }
    elif lrAdjOpt == "patchtst":
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}

    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr  # 참조형이라 실제 optimizer안에 값이 바뀜.
        # print("Updating learning rate to {}".format(lr))
    else:
        for param_group in optimizer.param_groups:
            lr = param_group["lr"]


def main_for_optuna(trial: optuna.trial._trial.Trial, cfg: OmegaConf) -> float:
    """tuning pipeline specificatoin"""

    if cfg.on_debug:  # trial number는 0아니라 1부터 시작함.
        print("\n\n###### running on debug mode ! ###### \n\n")

    if cfg.n_trials == 1:
        trial_number = trial
    else:
        trial_number = trial.number
    cfg.trial_number = trial_number

    if not os.path.exists(f"{cfg.log_path}/{trial_number}"):
        os.makedirs(f"{cfg.log_path}/{trial_number}")

    # load preprocessed(step1) data
    print(f"[trial #{trial_number}] \nstep1 data loading start")

    if not os.path.exists(cfg.processed_obs_Xy_path):
        print("Merged dataset do not exist. Preprocess first!")
        preprocess_pipeline_HTY_and_save(cfg)

    # result save 저장 위치 설정
    if cfg.n_trials == 1:
        metrics_save_path = f"{cfg.log_path}/metrics{suffix}.yaml"
        cfg.params_save_dir = f"{cfg.log_path}/params{suffix}.yaml"
    else:  # multirun mode
        metrics_save_path = f"{cfg.log_path}/{trial_number}/metrics{suffix}.yaml"
        params_save_dir = f"{cfg.log_path}/{trial_number}/params{suffix}.yaml"
        cfg.params_save_dir = f"{cfg.log_path}/{trial_number}"

    # ======== run kfold training, evaluation code ========
    print("custom cv start")
    if cfg.is_deeplearning:
        scores_dict, obs_infer_allCV, best_model = pipeline_DL_kfoldCV(
            cfg, trial, df_merged
        )
    # else:
    #     scores_dict, obs_infer_allCV, best_model = pipeline_ML_kfoldCV(
    #         cfg, trial, df_merged
    #     )

    # =====================================================
    # save results (metrics and updated params)
    if not cfg.n_trials == 1:
        OmegaConf.save(trial.params, params_save_dir)
    OmegaConf.save(OmegaConf.create(scores_dict), metrics_save_path)

    # trial 0이거나,
    # trial중 best보다 scores_dict[cfg.best_criteria] 가 더 높으면
    # 기존꺼 삭제하고 내꺼 저장하고
    if cfg.save_obs_infer:
        if trial_number == 0:
            obs_infer_allCV.to_csv(f"{cfg.log_path}/obs_infer_allCV_best{suffix}.csv")

        elif is_improved_score(
            direction=cfg.direction,
            before=trial.study.best_value,
            after=scores_dict[cfg.best_criteria],
        ):
            os.remove(f"{cfg.log_path}/obs_infer_allCV_best{suffix}.csv")
            obs_infer_allCV.to_csv(f"{cfg.log_path}/obs_infer_allCV_best{suffix}.csv")

    # save trVal curve png
    if cfg.is_deeplearning:
        if trial_number == 0:
            shutil.copy(
                f"{cfg.log_path}/{trial_number}/loss_metric_plot.jpg",
                f"{cfg.log_path}/loss_metric_plot_best.jpg",
            )
        elif is_improved_score(
            direction=cfg.direction,
            before=trial.study.best_value,
            after=scores_dict[cfg.best_criteria],
        ):
            os.remove(f"{cfg.log_path}/loss_metric_plot_best.jpg")
            shutil.copy(
                f"{cfg.log_path}/{trial_number}/loss_metric_plot.jpg",
                f"{cfg.log_path}/loss_metric_plot_best.jpg",
            )

    # do visualize some time series results
    if cfg.draw_timeseries_plots:
        print("drawing timeseries plots start")
        draw_timeseries_plots(cfg, obs_infer_allCV)
        print("drawing timeseries plots done")

    return scores_dict[cfg.best_criteria]


def select_DL_optimizer(
    optimizer_name: str, model: callable, lr: float, weight_decay: float = 0.0
):
    """set deep learning optimizer"""
    if optimizer_name == "AdamW":
        model_optim = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "Adam":
        model_optim = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "SGD":
        model_optim = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError

    return model_optim


def calculate_loss(
    cfg: OmegaConf,
    loss_fn: callable,
    infer_train: torch.tensor,
    batch_y: torch.tensor,
):
    """calculate loss in various cases"""
    if hasattr(cfg, "clsfPretrain_gen_dataloader") and cfg.clsfPretrain_gen_dataloader:
        return loss_fn(infer_train, batch_y.cuda())

    if len(cfg.infer_hour_decoded) > 1:
        # if cfg.loss_fn == "mse_custom":
        #     timeIndices_minibatch = dataloader.dataset.time_indices_final[indices]
        #     return loss_fn(infer_train, batch_y, timeIndices_minibatch)
        # else:
        return loss_fn(infer_train.reshape(-1), batch_y.reshape(-1).cuda())

        # return loss_fn(infer_train.view(-1), batch_y.view(-1).cuda())
        # return loss_fn(infer_train.flatten(end_dim=1), batch_y.view(-1).cuda())

    return loss_fn(infer_train, batch_y.cuda())


class CustomMSELoss(nn.Module):
    def __init__(self, target_indices: list):
        super(CustomMSELoss, self).__init__()
        self.target_indices = target_indices

    def forward(
        self, y_pred: torch.Tensor, y_true: torch.Tensor, indices: list
    ) -> torch.Tensor:
        """
        Custom MSE loss that calculates values from only selected index.
        Args:
            y_pred (torch.Tensor): Predicted values.
            y_true (torch.Tensor): True values.
        Returns:
            torch.Tensor: Calculated MSE loss.
        """
        # TODO select걸리면 target_indices에서 제외하면 찾을 범위가 계속 줄어들어서
        # 최적화 가능해짐 다만, epoch마다 계속 리셋해줘야함.
        # 이거 속도가 2배정도 느려졌었나?
        selects = [i for i, item in enumerate(indices) if item in self.target_indices]
        if len(selects) == 0:
            return torch.mean((y_pred.view(-1) - y_true.view(-1).cuda()) ** 2)

        y_pred_reshape = y_pred[selects].view(-1)
        y_true_reshape = y_true[selects].view(-1).cuda()
        return torch.mean((y_pred_reshape - y_true_reshape) ** 2)


class CustomWeightedMSELoss(nn.Module):
    """
    CustomWeightedMSELoss class that gives more weight to the instances
    that is over a threshold value
    """

    def __init__(self, weight: float):
        super(CustomWeightedMSELoss, self).__init__()

        self.weight_threshold = 2  # it can be controlled before epoch for loop
        self.weight = weight

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        y_pred_flatten = y_pred.view(-1)
        y_true_flatten = y_true.view(-1).cuda()

        diff = y_pred_flatten - y_true_flatten

        mask = torch.abs(diff) > self.weight_threshold
        # note 240906: weight threshold 40으로 했는데 꽤 많은 batch에서 적용됨.
        diff[mask] *= self.weight
        return torch.mean(diff**2)


def select_DL_loss(cfg: OmegaConf, class_weight: list):
    """set deep learning loss functions"""
    class_weight = torch.Tensor(class_weight).cuda()

    if cfg.loss_fn == "cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weight)

    elif cfg.loss_fn == "nll_loss":
        return nn.NLLLoss(weight=class_weight)

    elif cfg.loss_fn == "mae":
        return nn.L1Loss()

    elif cfg.loss_fn == "mse":
        return nn.MSELoss()

    # elif cfg.loss_fn == "mse_custom":
    #     assert dataloader is not None, "dataloader_tr should not be None!"

    #     target_indices = dataloader.dataset.time_indices_final[
    #         dataloader.dataset.is_targetTime
    #     ]
    #     return CustomMSELoss(target_indices)

    elif cfg.loss_fn == "mse_weighted":
        return CustomWeightedMSELoss(weight=cfg.mse_weight)

    else:
        raise ValueError


def pipeline_ML_kfoldCV(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    X_obs: pd.DataFrame,
    y_obs: pd.DataFrame,
    meta: dict,
    cv: Custom_kfold_CV,
    df_debug: pd.DataFrame,
    trained_model: object = None,
) -> tuple:
    """
    Kfold cross validation을 수행하는 함수
    * Supervised learning으로, train set, validation set, test set 모두
    * X와 y가 있다는 가정하에 구현한 코드임

    외부에서 불러온 X_obs, y_obs, cv를 이용해 kfold cross validation을 수행하고,
    성능을 평가하여 kfold cv를 수행하는 함수
    ML모델은 2차원 입력자료를 받는 것으로 가정함
    DL모델은 2차원 또는 3차원인데, HTY에서는 3차원을 가정함
    """
    assert (
        X_obs is not None and y_obs is not None and cv is not None
    ), "data X, y and cv object should not be None!"

    assert X_obs.dtypes.value_counts().size > 0, "No any feature is remained !"
    try:
        assert ~np.isnan(X_obs).any(), "nan wasn't removed in X_obs!"
        assert ~np.isnan(y_obs).any(), "nan wasn't removed in y_obs!"
    except:
        assert pd.isnull(X_obs).any().sum() == 0, "nan wasn't removed in X_obs!"
        assert pd.isnull(y_obs).any().sum() == 0, "nan wasn't removed in y_obs!"

    # # filter X_obs
    # column_select = []
    # for col in X_obs.columns:
    #     for item in cfg.input_features:
    #         if item in col:
    #             column_select.append(col)
    #             break
    # X_obs = X_obs[column_select]

    # if trained_model is None:
    #     if cfg.n_trials == 1:
    #         edited_params = cfg.default_params
    #     else:
    #         # new suggested hparams는 cv밖에서 만들어서 cv별 동일하게 적용
    #         edited_params = edit_params_to_optuna_style(trial, cfg.tuning_params.copy())

    #     edited_params.update(cfg.fixed_params)
    #     edited_params["num_outputs"] = cfg.num_outputs
    #     edited_params["is_regressor"] = cfg.is_regressor

    # class_weight = get_class_weight(cfg, y_obs)

    # fit_params = {}
    # obs_infer_allCV = pd.DataFrame()
    # scores_cv_list = []
    # # iterate over split
    # cv_idx = 0
    # for train_idx, valid_idx, test_idx in cv.split_using_Xy(X_obs, y_obs):
    #     cv_idx += 1

    #     if cfg.is_regressor or ("xgb" in cfg.model_name):
    #         X_tr = X_obs.iloc[train_idx].values
    #         y_tr = y_obs.iloc[train_idx].values
    #         X_val = X_obs.iloc[valid_idx].values
    #         y_val = y_obs.iloc[valid_idx].values
    #         X_te = X_obs.iloc[test_idx].values
    #         y_te = y_obs.iloc[test_idx].values
    #     else:
    #         X_tr = X_obs.iloc[train_idx]
    #         y_tr = y_obs.iloc[train_idx]
    #         X_val = X_obs.iloc[valid_idx]
    #         y_val = y_obs.iloc[valid_idx]
    #         X_te = X_obs.iloc[test_idx]
    #         y_te = y_obs.iloc[test_idx]

    #     # extra original test label with timestamp, label name informations
    #     y_te_dummy = y_obs.iloc[test_idx]
    #     y_tr_dummy = y_obs.iloc[train_idx]

    #     # distribution conversion
    #     # transform도 cv evaluation loop 안에서 진행해야 독립적으로 생성됨.
    #     assert X_tr.ndim == 2, "only 2d obs data is considered for ml"

    #     transformer_stack = []  # scaler, distribution transformer
    #     if cfg.scaler_type is not None:
    #         scaler_path = f"{cfg.log_path}/scaler_X_cv{cv_idx}.h5"
    #         is_scaler_exist = os.path.exists(scaler_path)

    #         if is_scaler_exist:
    #             fn_scale = joblib.load(scaler_path)

    #         columns_X = list(X_obs.columns)
    #         columns_y = list(y_obs.columns)
    #         (fn_scale, X_tr, y_tr) = apply_Scaler_timeSeries_2D(
    #             cfg,
    #             X_tr,
    #             columns_X,
    #             y_tr,
    #             columns_y,
    #             given_scaler=fn_scale if is_scaler_exist else None,
    #         )
    #         (fn_scale, X_val, y_val) = apply_Scaler_timeSeries_2D(
    #             cfg, X_val, columns_X, y_val, columns_y, given_scaler=fn_scale
    #         )
    #         (fn_scale, X_te, y_te) = apply_Scaler_timeSeries_2D(
    #             cfg, X_te, columns_X, y_te, columns_y, given_scaler=fn_scale
    #         )
    #         transformer_stack.append(fn_scale)
    #         if not is_scaler_exist:
    #             joblib.dump(fn_scale, scaler_path)

    #     # 전 step과의 차이를 입력/출력값으로 설정
    #     if cfg.do_diff_input:
    #         assert "reproduce" not in cfg.exp_name, "Non sensical experiment setting!"
    #         idx = [
    #             i
    #             for i, item in enumerate(X_obs.filter(like="lag00").columns)
    #             if cfg.infer_feature in item
    #         ][0]

    #         base_tr = np.expand_dims(X_tr[:, idx], axis=1)
    #         base_val = np.expand_dims(X_val[:, idx], axis=1)
    #         base_te = np.expand_dims(X_te[:, idx], axis=1)

    #         # y_tr_pad = np.pad(y_tr, ((0, 0), (1, 0)), constant_values=0)  # 위, 아래, 좌, 우
    #         y_tr_pad = np.concatenate([base_tr, y_tr], axis=1)
    #         y_tr = np.diff(y_tr_pad, axis=1)

    #         y_val_pad = np.concatenate([base_val, y_val], axis=1)
    #         y_val = np.diff(y_val_pad, axis=1)

    #         """ TODO 나중에 프로젝트 구현할 때 필요한 정보
    #         time series forecasting :
    #             X_tr, y_tr, X_val, y_val, X_te, y_te 모두 diff 계산.
    #         multi-output regression :
    #             lagging 변수만 diff 계산
    #         """
    #     else:
    #         y_tr = y_tr.squeeze()
    #         y_val = y_val.squeeze()

    #     # typhoon 정보 나중에 합침. 시계열 처리 편할려고 빼놨으니
    #     # 이 정보는 scaler적용이 안되야 하므로 scaler 작업 이후에 여기서 추가함.
    #     typhoon_cols = [item for item in meta.keys() if "typhoon" in item]
    #     for typhoon_col in typhoon_cols:
    #         X_tr = np.append(
    #             X_tr,
    #             np.expand_dims(meta[typhoon_col].iloc[train_idx].values, axis=1),
    #             axis=1,
    #         )
    #         X_val = np.append(
    #             X_val,
    #             np.expand_dims(meta[typhoon_col].iloc[valid_idx].values, axis=1),
    #             axis=1,
    #         )
    #         X_te = np.append(
    #             X_te,
    #             np.expand_dims(meta[typhoon_col].iloc[test_idx].values, axis=1),
    #             axis=1,
    #         )

    #         typhoon_info = pd.Series(
    #             index=X_obs.index,
    #             data=meta[typhoon_col].copy().values,
    #             name=typhoon_col,
    #         )  # returning-a-view-versus-a-copy warining없애려고 이짓 함...
    #         X_obs = pd.concat([X_obs, typhoon_info], axis=1)

    #     # fit 과정에 사용할 값들 적용
    #     fit_params["sample_weight"] = class_weight[train_idx]
    #     fit_params["eval_set"] = [(X_val, y_val)]
    #     if not cfg.watch_validation_log_ml:
    #         if cfg.model_name == "lgb":
    #             fit_params["callbacks"] = [log_evaluation(-1)]
    #         elif cfg.model_name == "xgb":
    #             fit_params[f"verbose"] = False

    #     # load model and try training from scratch!
    #     if cfg.head_mechanism == "iterative":
    #         model = load_iterative_ML(cfg.model_name, edited_params)

    #     elif cfg.head_mechanism == "chain":
    #         model = load_chain_ML(cfg.model_name, edited_params)

    #     elif (
    #         cfg.num_outputs > 1 or isinstance(cfg.infer_hour, str)
    #     ) and cfg.head_mechanism == "once":
    #         model = load_multioutput_ML(cfg.model_name, edited_params)

    #     else:
    #         model = get_estimator(cfg.model_name, edited_params)
    #         # model = load_pipe(cfg.model_name, edited_params)

    #     # multi-output은 단순히 output별로 모델 만들어 한번에 가지고 있다가 병렬처리하는 개념임
    #     try:
    #         model.fit(X_tr, y_tr, **fit_params)
    #     except:
    #         # error message
    #         # File "/home/sdh/miniconda3/envs/hty/lib/python3.9/site-packages/lightgbm/basic.py", line 237, in _safe_call
    #         # raise LightGBMError(_LIB.LGBM_GetLastError().decode('utf-8'))
    #         # lightgbm.basic.LightGBMError: Check failed: (best_split_info.left_count) > (0) at /__w/1/s/lightgbm-python/src/treelearner/serial_tree_learner.cpp, line 845 .
    #         print("ML learning got error! skip this case")
    #         return df_debug, {cfg.best_criteria: np.inf}, obs_infer_allCV, model

    #     if cfg.check_feature_importance:
    #         record_feature_importance(cfg, X_obs, model, typhoon_cols)

    #     if cfg.analyze_trainSet:
    #         # training이라도 제대로 됬는지 확인하기위해
    #         infer_te = model.predict(np.concatenate([X_tr, X_val], axis=0))
    #         y_te = np.concatenate([y_tr, y_val], axis=0)
    #         y_te_dummy = y_obs.iloc[np.concatenate([train_idx, valid_idx])]
    #         # !! 이거 train, valid 합치면서 instance의 시간순서는 꼬이게 됨.
    #         # 그래서 나중에 시간 순서 조심해야함
    #         if cfg.do_diff_input:
    #             base_te = np.concatenate([base_tr, base_val], axis=0)
    #     else:
    #         infer_te = model.predict(X_te)

    #     # test result sanity check
    #     if cfg.is_timeseries_forecast:
    #         assert (
    #             infer_te.ndim == 3 if cfg.num_outputs > 1 else 2
    #         ), "Invalid test result shape!"
    #     else:
    #         assert (
    #             infer_te.ndim == 2 if cfg.num_outputs > 1 else 1
    #         ), "Invalid test result shape!"

    #     if cfg.do_diff_input:
    #         infer_te_dummy = infer_te
    #         infer_te_cumsum = np.cumsum(infer_te_dummy, axis=1)
    #         infer_te = infer_te_cumsum + base_te

    #     # inverse transform scaler 먼저, dist_transform 나중에 하도록 구현하기
    #     for _ in range(len(transformer_stack)):
    #         # y 가 single feature이고, X안에 있는 특징이라는 가정.
    #         # FIXME y_obs라는 dataFrame을 가지고 있어서 망정이지,
    #         # 원래는 y_te를 inverse_scaling해서 써야함.
    #         # 그리고, 현재 y_te는 스케일링된 상태임. 다시 돌려놔야함
    #         infer_te = apply_inverse_transform_each_feature(
    #             transformer_stack.pop(-1), infer_te, y_obs.columns
    #         )

    #     obs = y_te_dummy.values
    #     # calculate metrics of one CV
    #     # 학습과정에서는 GT가 있는 학습이라는 가정하에 돌아감!
    #     scores = calculate_metrics_regression(gt=obs, infer=infer_te)
    #     scores_cv_list.append(scores)

    #     # update df_debug of one CV
    #     for_debug_record = {"name": f"{cfg.station}_{cfg.infer_hour}H_cv{cv_idx}"}
    #     for_debug_record.update(scores)
    #     df_debug = pd.concat(
    #         [df_debug, pd.DataFrame([for_debug_record])], ignore_index=True
    #     )

    #     obs_infer_allCV = record_obs_infer_allCV(
    #         cfg, y_te_dummy, infer_te, obs_infer_allCV, cv_idx
    #     )

    #     # kfold를 더 이상 돌지 않음. 1fold 돌기로 되어있으면 달라지는건 없음.
    #     if scores["mae"] >= 100.0:
    #         print("performance not good !! do ML early stop !!")
    #         break

    # # k fold evaluation done. merge cross validation results.
    # scores_allCV_dict = merge_scores_allCV(list(scores.keys()), scores_cv_list, cfg)

    # # 조금 지저분하긴한데, 이렇게 쓰는게 함수 재활용 측면에서 좋음
    # return df_debug, scores_allCV_dict, obs_infer_allCV, model

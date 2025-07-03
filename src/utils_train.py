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
)
from utils_preprocess import (
    Custom_kfold_CV,
    data_provider,
    get_images,
)
from model.load_model import get_estimator
from utils_metrics import (
    calculate_metrics_regression,
    record_obs_infer_allCV,
    merge_scores_allCV,
    is_improved_score,
)
from utils_visualize import (
    draw_tr_val_curve,
    draw_sample_chla_images,
    draw_sample_NPP_images,
    draw_sample_DO_images,
)


def pipeline_DL_kfoldCV(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    data_df: pd.DataFrame,
    # df_debug: pd.DataFrame,
) -> tuple:
    """
    NIPA 사업을 위한 image based or multimodal 시공간 예측 학습 코드
    """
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

    # images full 읽어서 tr, val, te set만들때 활용
    img_dim = cfg.options_dataloader_img.resize_len
    if not os.path.exists(
        f"./data/{cfg.site}_Target_{cfg.infer_feature}_images_full_{img_dim}x{img_dim}.pkl"
    ):
        from scipy.ndimage import zoom

        images_full = np.ndarray((len(data_df), len(data_df.columns), img_dim, img_dim))
        # Calculate memory usage of images_full in bytes, MB, and GB

        for col in data_df.columns:
            data = joblib.load(f"./data/{col}_interp_finished.pkl")
            # data: (1826, 401, 801) -> resize to (1826, img_dim, img_dim) for each time step

            if col == "NPP":
                idx = 0
                for i in range(len(data_df)):
                    if not isinstance(data_df.iloc[i]["NPP"], str):
                        continue

                    zoom_factors = (img_dim / data.shape[1], img_dim / data.shape[2])
                    resized = zoom(
                        data[idx], zoom_factors, order=1
                    )  # bilinear interpolation
                    images_full[i, data_df.columns.get_loc(col), :, :] = resized
                    idx += 1
            else:
                assert len(data_df) == len(data)
                for i in range(data.shape[0]):
                    # zoom factors for (401, 801) -> (img_dim, img_dim)
                    zoom_factors = (img_dim / data.shape[1], img_dim / data.shape[2])
                    resized = zoom(
                        data[i], zoom_factors, order=1
                    )  # bilinear interpolation
                    images_full[i, data_df.columns.get_loc(col), :, :] = resized

            print(f"Dataset images_full gathering: {col} done!")
            # print(data.shape)  # 1826, 401, 801
            # data 하나당 4.37 GB
            # img_dim x img_dim으로 줄여서 5개 합치면 메모리에 약 4.37 GB 잡힐거임
            # 그러면 딥러닝 모델도 로드해서 학습 가능

        joblib.dump(
            images_full,
            f"./data/{cfg.site}_Target_{cfg.infer_feature}_images_full_{img_dim}x{img_dim}.pkl",
            compress=3,
        )  # 1.2 GB
    else:
        images_full = joblib.load(
            f"./data/{cfg.site}_Target_{cfg.infer_feature}_images_full_{img_dim}x{img_dim}.pkl"
        )
        print(f"Dataset images_full loaded! Shape: {images_full.shape}")

    """⭐ kfold cv evaluation start"""
    # iterate through cv k-split: test기간이 1년으로 잡히면 for loop 한번만 돈다.
    cv_idx = 0
    scores_cv_list = []
    cv = Custom_kfold_CV(cfg)
    for train_idx, valid_idx, test_idx in cv.split_kfold(indices=data_df.index):
        cv_idx += 1
        cfg.cv_idx = cv_idx

        dataset_tr, dataloader_tr = data_provider(
            cfg, data_df, train_idx, "train", images_full=images_full
        )
        dataset_val, dataloader_val = data_provider(
            cfg,
            data_df,
            valid_idx,
            "val",
            scaler_from_tr=dataset_tr.scaler,
            images_full=images_full,
        )
        dataset_te, dataloader_te = data_provider(
            cfg,
            data_df,
            test_idx,
            "test",
            scaler_from_tr=dataset_tr.scaler,
            images_full=images_full,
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

        # get class weight by specified informations
        class_weights = dataset_tr.get_class_weight()

        # load model
        model = get_estimator(cfg, hparams, dataset_tr=dataset_tr)
        model = model.cuda()

        idx_col_output = dataset_tr.target_idx

        earlyStopChecker_by_loss = EarlyStopping(
            patience=cfg.early_stop_rounds, checkLoss=True, verbose=cfg.earlyStopVerbose
        )

        optimizer = select_DL_optimizer(
            cfg.optimizer, model, hparams["lr"], weight_decay=cfg.weight_decay
        )

        loss_fn = select_DL_loss(cfg, class_weights)

        # automatic mixed precision training
        if cfg.use_amp:
            amp_scaler = torch.amp.GradScaler()

        record = {
            "loss_tr": [],
            "loss_val": [],
            "metric_tr": [],
            "metric_val": [],
        }

        # 기본적으로 many to one으로 구현
        time_now = time.time()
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

                infer_train = feedforward_one_batch(
                    model, batch_x, idx_T=cfg.idx_T, idx_C=idx_col_output
                )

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
                    return trashScore_dict, model, None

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
                return trashScore_dict, model, None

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
            y_val = dataset_val.inverse_transform(
                y_val, idx_instance=indices_val, idx_scaler=idx_col_output
            )

            infer_val = dataset_tr.inverse_transform(
                infer_val, idx_instance=indices_val, idx_scaler=idx_col_output
            )

            y_val = dataset_val.re_zoom(y_val)
            infer_val = dataset_val.re_zoom(infer_val)

            metrics_val = calculate_metrics_regression(
                gt=y_val, infer=infer_val, cfg=cfg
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
                return trashScore_dict, model, None

        if cfg.save_tr_val_curve:
            draw_tr_val_curve(cfg, record)

        # TODO load best model
        # best_model, lr2, epoch2 = load_model(
        #     model,
        #     "outputs/log_MogaNet_chla/Jeonnam/[1, 3, 5]/chla/MogaNet_rgrs/multirun/2025-06-17/14-04-03/best_model_Jeonnam.pt",
        # )

        # get k fold cv test_score
        print(f"\n--------start evaluation of cv {cv_idx}--------")
        model = best_model  # best모델로 평가해야지, 마지막 모델로 하면 엉터리 결과임 !!
        infer_te, y_te, accessories_te, indices_te = get_evaluation_results_with_y(
            cfg, model, dataloader_te, flag="test"
        )

        infer_te = dataset_tr.inverse_transform(
            infer_te, idx_instance=indices_te, idx_scaler=idx_col_output
        )

        y_te = dataset_tr.inverse_transform(
            y_te, idx_instance=indices_te, idx_scaler=idx_col_output
        )

        y_te = dataset_te.re_zoom(y_te)
        infer_te = dataset_te.re_zoom(infer_te)

        # # Save output y_te, infer_te, df_test together
        # output_dict = {
        #     "y_te": y_te,
        #     "infer_te": infer_te,
        #     "df_test": dataset_te.df,
        #     "indices_te": indices_te,
        # }
        # joblib.dump(output_dict, f"{cfg.log_path}/yTe_inferTe_dfTe.pkl")

        # TODO target 시기별로 성능 계산하기?
        metrics_test = calculate_metrics_regression(gt=y_te, infer=infer_te, cfg=cfg)

        # merge each CV metrics and outputs
        scores_cv_list.append(metrics_test)

        # 한 cv 끝나면 early stop ml처럼 early stop check
        if is_early_stoppable_by_metrics(cfg, metrics_test):
            print("test performance not good !! do DL early stop !!")
            scores_dict = merge_scores_allCV(
                cfg, list(metrics_test.keys()), scores_cv_list
            )
            return (
                scores_dict,
                best_model,
                {
                    "gt": y_te,
                    "infer": infer_te,
                    "times": dataset_te.df.index[
                        np.array(indices_te) + cfg.seq_len - 1
                    ],
                    # dataloader에서 instance 뽑는 indexing 방식에 의해 보정이 필수임
                },
            )

    # k fold evaluation done. merge cross validation results.
    # CV들만 평균내고 시간에 따른 리스트를 스칼라로 뭉개면 안됨.
    scores_dict = merge_scores_allCV(cfg, list(metrics_test.keys()), scores_cv_list)
    print(cfg.exp_name)
    print(scores_dict, "\n")

    torch.cuda.empty_cache()

    return (
        scores_dict,
        best_model,
        {
            "gt": y_te,
            "infer": infer_te,
            "times": dataset_te.df.index[np.array(indices_te) + cfg.seq_len - 1],
            # dataloader에서 instance 뽑는 indexing 방식에 의해 보정이 필수임
        },
    )


def feedforward_one_batch(
    model: callable,
    batch_x: torch.tensor,
    idx_T: Union[int, List[int]] = None,
    idx_C: Union[int, List[int]] = None,
    accessory: dict = None,
) -> List[torch.tensor]:
    """get result of each batch
    체크할 것 : model 입력자료로 x만 들어가는지 / x, y 둘 다 들어가는지
    """
    batch_x = batch_x.cuda()

    infer = model(batch_x, idx_T, idx_C)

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

    idx_T = cfg.idx_T
    idx_C = dataLoader.dataset.target_idx

    model.eval()
    with torch.no_grad():
        idx = 0
        for batch_x_obs, batch_y, accessories, indices in dataLoader:

            if cfg.on_debug and idx == cfg.debug_N_trial:
                break

            accessories_concat.update(accessories)
            indices_concat.extend(indices.detach().cpu().numpy())

            pred = feedforward_one_batch(model, batch_x_obs, idx_T=idx_T, idx_C=idx_C)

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
                    torch.Tensor(batch_y)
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
            f"{cfg.site}_{cfg.infer_time}_{cfg.infer_feature}_"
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
        f"results/feature_importance/feature_importance_{cfg.site}_{cfg.exp_name}.csv"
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
        f"results/feature_importance/feature_importance_sum_{cfg.site}_{cfg.exp_name}.csv"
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

    suffix = f"_{cfg.site}"
    # result save 저장 위치 설정
    if cfg.n_trials == 1:
        metrics_save_path = f"{cfg.log_path}/metrics{suffix}.yaml"
        cfg.params_save_dir = f"{cfg.log_path}/params{suffix}.yaml"
    else:  # multirun mode
        metrics_save_path = f"{cfg.log_path}/{trial_number}/metrics{suffix}.yaml"
        params_save_dir = f"{cfg.log_path}/{trial_number}/params{suffix}.yaml"
        cfg.params_save_dir = f"{cfg.log_path}/{trial_number}"

    # load data
    df_merged = get_images(cfg)

    # ======== run kfold training, evaluation code ========
    print("custom cv start")
    if cfg.is_deeplearning:
        scores_dict, best_model, gt_infer_or_None = pipeline_DL_kfoldCV(
            cfg, trial, df_merged
        )
    # else:
    #     scores_dict, best_model = pipeline_ML_kfoldCV(
    #         cfg, trial, df_merged
    #     )

    # =====================================================
    # save results (metrics and updated params)
    if not cfg.n_trials == 1:
        OmegaConf.save(trial.params, params_save_dir)
    OmegaConf.save(OmegaConf.create(scores_dict), metrics_save_path)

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
            joblib.dump(
                gt_infer_or_None,
                f"{cfg.log_path}/yTe_inferTe_dfTe_{trial_number}.pkl",
            )

    # visualize some results
    if cfg.infer_feature == "chla":
        draw_sample_chla_images(cfg, gt_infer_or_None)
    elif cfg.infer_feature == "NPP":
        draw_sample_NPP_images(cfg, gt_infer_or_None)
    elif cfg.infer_feature == "DO":
        draw_sample_DO_images(cfg, gt_infer_or_None)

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

    if len(cfg.infer_time_decoded) > 1:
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

import omegaconf
import optuna
import numpy as np
import pandas as pd
import torchvision.transforms as transforms
import warnings

from typing import List, Union, Tuple
from PIL import Image
from omegaconf import OmegaConf, DictConfig
from pathlib import Path
from tqdm.contrib.concurrent import process_map
from sklearn.preprocessing import (
    PowerTransformer,
    QuantileTransformer,
    StandardScaler,
    MinMaxScaler,
)

# miscellaneous util files


def get_index_of_matching_substring(keywords: List[str], pool: List[str]) -> List[int]:
    """Find the index of the matching substring in the pool list"""
    indices = []
    for name in keywords:
        for i, name_pool in enumerate(pool):
            if name in name_pool:
                indices.append(i)
    return indices


def function_for_transferring_data(
    X_tr: np.ndarray,
    X_val: np.ndarray,
    y_obs: np.ndarray,
    train_idx: list,
    valid_idx: list,
    cfg: omegaconf,
    typhoon_cols: list,
    X_obs: pd.DataFrame,
    y_te_dummy: pd.DataFrame,
    X_te: np.ndarray,
) -> None:
    """다른사람에게 모델돌아가기 직전의 데이터를 넘겨줘야할 때 사용하는 함수"""
    import joblib

    X_trVal = np.concatenate([X_tr, X_val], axis=0)
    y_trVal = y_obs.iloc[np.concatenate([train_idx, valid_idx])]

    for tc in typhoon_cols:
        cols = X_obs.columns[:-1].append(pd.Index([tc]))

    df_XtrVal = pd.DataFrame(index=y_trVal.index, columns=cols)
    df_XtrVal[:] = X_trVal
    mode = "predict" if "predict" in cfg.exp_name else "reproduce"
    joblib.dump(
        {
            "x": df_XtrVal,
            "y": y_trVal,
        },
        f"data/processed/step2_meta/{mode}_{cfg.station}_{cfg.site}_XYTrainVal.pkl",
    )

    df_Xte = pd.DataFrame(index=y_te_dummy.index, columns=cols)
    df_Xte[:] = X_te

    joblib.dump(
        {
            "x": df_Xte,
            "y": y_te_dummy,
        },
        f"data/processed/step2_meta/{mode}_{cfg.station}_{cfg.site}_XYTest.pkl",
    )
    return


def get_best_model_results(
    cfg: OmegaConf, target_prefix: str = None, target_suffix: str = None
):
    """search all yaml speicified in target_path and return best results"""
    assert target_prefix is not None, "specify metrics.yaml path!"
    assert target_suffix is not None, "specify metrics.yaml path!"
    assert cfg.site is not None, "specify site in config!"

    best_value = np.inf if cfg.is_regressor else -np.inf
    best_model_name = None
    best_metrics = None

    for model in cfg.models:
        target = f"{target_prefix}/{model}{target_suffix}"
        all_metric_yamls = list((Path(target)).glob(f"**/metrics_{cfg.site}.yaml"))

        # TODO best model, best param 존재하면 그거 읽고 넘기기.

        value_all_trials = []
        for metric_file in all_metric_yamls:
            value = OmegaConf.load(metric_file)[cfg.best_criteria]
            value_all_trials.append(value)

        assert len(value_all_trials) > 0, "no output metrics found!"

        if cfg.is_regressor and np.min(value_all_trials) < best_value:
            best_model_name = model
            best_trial = np.argmin(value_all_trials)
            best_value = np.min(value_all_trials)
            best_metrics = OmegaConf.load(all_metric_yamls[best_trial])
            study_path_to_date = str(all_metric_yamls[best_trial].parent.parent)
        elif not cfg.is_regressor and np.max(value_all_trials) > best_value:
            best_model_name = model
            best_trial = np.argmax(value_all_trials)
            best_value = np.max(value_all_trials)
            best_metrics = OmegaConf.load(all_metric_yamls[best_trial])
            study_path_to_date = str(all_metric_yamls[best_trial].parent.parent)

    return best_model_name, best_trial, best_value, best_metrics, study_path_to_date


def get_intersection_fill_nan(df: pd.DataFrame, toi: pd.DatetimeIndex) -> pd.DataFrame:
    """df에서 toi와 intersect하는 부분을 선택하고,
    나머지 부분은 nan으로 채워서 df와 동일한 크기의 df를 반환한다.
    """
    new_df = df.copy()
    new_df[:] = np.nan

    itsct = df.index.intersection(toi)
    new_df.loc[itsct] = df.loc[itsct]

    return new_df


def get_ordinary_time_indices(
    time_from: str, time_to: str, exclude_events: list
) -> pd.DatetimeIndex:
    ordinary = pd.date_range(time_from, time_to, freq="60T")

    for event in exclude_events:
        for i, (t1, t2) in enumerate(event):
            indices_to_remove = pd.date_range(t1, t2, freq="60T")
            ordinary = ordinary.difference(indices_to_remove)

    return ordinary


def convert_infer_hourStr(items: str) -> List[str]:
    """convert string to infer_hour (ndarray)"""
    if isinstance(items, list):
        items = items[0]
    elif isinstance(items, omegaconf.listconfig.ListConfig):
        items = items[0]

    if "range" in items:
        values_edit = items[6:-1]
        from_ = int(values_edit.split("_")[0])
        to_ = int(values_edit.split("_")[1])
        interval_ = int(values_edit.split("_")[2])
        infer_hours = np.arange(from_, to_ + 1, interval_)
        return [str(item) for item in infer_hours]

    elif "category" in items:
        values_edit = items[9:-1]
        splits = values_edit.split("_")
        return [item for item in splits]

    raise ValueError


def convert_infer_hoursList(
    infer_hours_cfg: List[Union[str, int]]
) -> Union[int, np.ndarray]:
    """range나 category로 여러 시간대 표기한 것 시간 정보 뽑아내기.
    그냥 숫자 표기했으면 그 숫자 반환

    test case 1
        infer_hour_cfg = ["category(1_2_4_8)", 1, 3, 6, "range(0_24_1)"]

    test case 2
        infer_hour_cfg = ["category(0_1_3_6)", "category(1_3_6)", 1, 3, 6, "range(1_24_1)"]
    """
    all_times = []
    for value in infer_hours_cfg:
        if isinstance(value, str):
            infer_hours = convert_infer_hourStr(value)

        elif isinstance(value, int):
            infer_hours = [value]

        if isinstance(infer_hours, np.ndarray):
            infer_hours = [int(item) for item in infer_hours]

        all_times.append(infer_hours)

    return all_times


class DotDict(dict):
    """dot.notation access to dictionary attributes
    it also work in nested dictionary"""

    def __getattr__(*args):
        val = dict.get(*args)
        return DotDict(val) if type(val) is dict else val

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


# class dotdict(dict):
#     """dot.notation access to dictionary attributes
#     it do not work in nested dictionary """
#     __getattr__ = dict.get
#     __setattr__ = dict.__setitem__
#     __delattr__ = dict.__delitem__


def edit_params_to_optuna_style(
    trial: optuna.trial._trial.Trial, tuning_params: DictConfig
) -> dict:
    """convert hyperparameter information written in model-config file to
    optuna fashion"""

    assert len(tuning_params) != 0, "model tuning parameters are missing !"

    _tuning_params = tuning_params.copy()
    new_param = {}
    for key in _tuning_params:
        _dict = tuning_params.pop(key)
        method_str = list(_dict.keys())[0]

        # trial object의 이름이 바뀌지 않는다 가정.
        trial_method = getattr(trial, method_str)

        selected_param = None
        args = list(_dict.values())[0]

        if method_str == "suggest_categorical":
            assert len(args) > 0, "You should give candidates in the config file !"
            assert isinstance(
                args, omegaconf.listconfig.ListConfig
            ), "suggest_categorical type should be a list!"

            _type = type(args[0])
            for item in args:
                assert isinstance(
                    item, _type
                ), "all items of suggest_categorical must have same dtype!"

            selected_param = trial_method(key, args)

        elif method_str == "suggest_float":
            assert (
                "low" in args and "high" in args
            ), "suggest_float argument nonsensical !"

            low = args["low"]
            high = args["high"]
            step = args["step"] if "step" in args else None
            log = args["log"] if "log" in args else False

            selected_param = trial_method(key, low, high, step=step, log=log)

        elif method_str == "suggest_int":
            assert (
                "low" in args and "high" in args
            ), "suggest_int argument nonsensical !"

            low = args["low"]
            high = args["high"]
            step = args["step"] if "step" in args else 1
            log = args["log"] if "log" in args else False

            selected_param = trial_method(key, low, high, step=step, log=log)

        elif method_str == "suggest_discrete_uniform":
            assert (
                "low" in args and "high" and "q" in args
            ), "suggest_discrete_uniform argument nonsensical !"

            low = args["low"]
            high = args["high"]
            q = args["q"]

            selected_param = trial_method(key, low, high, q)

        elif method_str == "suggest_loguniform":
            assert (
                "low" in args and "high" in args
            ), "suggest_loguniform argument nonsensical !"

            low = args["low"]
            high = args["high"]

            selected_param = trial_method(key, low, high)

        elif method_str == "suggest_uniform":
            assert (
                "low" in args and "high" in args
            ), "suggest_uniform argument nonsensical !"

            low = args["low"]
            high = args["high"]

            selected_param = trial_method(key, low, high)

        else:
            assert (
                False
            ), "Only parameter suggesting function must be in model-config file!"

        # item = {key: eval(f'trial.{method_str}("{key}", {string})')}
        # eval 함수 사용은 어딜가서든 욕먹으므로, getattr로 바꿈.
        assert selected_param is not None, "No parameter was selected !"

        new_param.update({key: selected_param})

    return new_param


def logging_callback(
    study: optuna.study.study.Study, frozen_trial: optuna.trial._trial.Trial
) -> None:
    previous_best_value = study.user_attrs.get("previous_best_value", None)
    if previous_best_value != study.best_value:
        study.set_user_attr("previous_best_value", study.best_value)
        print(
            "Trial {} finished with best value: {}. \n".format(
                frozen_trial.number,
                frozen_trial.value,
            )
        )


def get_mean_std(path):
    x = Image.open(path).convert("RGB")
    x = np.array(x)
    toTensor = transforms.ToTensor()  # 0 ~ 1 scale
    x2 = np.array(toTensor(x))  # revert to ndarray

    # dataset의 axis=1, 2에 대한 평균 산출
    # dataset의 axis=1, 2에 대한 평균 산출
    return np.mean(x2, axis=(1, 2)), np.std(x2, axis=(1, 2))


def calculate_img_dataset_mean_std(dataset: list) -> tuple:
    """모든 이미지 불러와서 mean, std 계산하고 평균치 반환"""

    means_stds = process_map(get_mean_std, dataset, max_workers=10, chunksize=1)

    mean_std = np.array(means_stds)
    # r, g, b 채널에 대한 각각의 평균 산출
    mean_r = mean_std[:, 0, 0].mean()
    mean_g = mean_std[:, 0, 1].mean()
    mean_b = mean_std[:, 0, 2].mean()

    # r, g, b 채널에 대한 각각의 표준편차 산출
    std_r = mean_std[:, 1, 0].mean()
    std_g = mean_std[:, 1, 1].mean()
    std_b = mean_std[:, 1, 2].mean()

    return (mean_r, mean_g, mean_b), (std_r, std_g, std_b)


def get_scaler_transformer(fn_name: str) -> object:
    """return Scaler or distribution transformer according to the given function name"""

    # distribution converter
    if fn_name == "box-cox":
        return PowerTransformer(method="box-cox")

    elif fn_name == "yeo-johnson":
        return PowerTransformer(method="yeo-johnson")

    elif fn_name == "quantile":
        return QuantileTransformer(n_quantiles=1000, output_distribution="normal")

    # scaler
    elif fn_name == "standard":
        return StandardScaler()

    elif fn_name == "minmax":
        return MinMaxScaler()
    raise NameError


# def apply_inverse_transform_each_feature(
#     transformers: dict,
#     data: np.ndarray,
#     y_featureNames: list,
# ) -> tuple:
#     """Apply inverse transform for each feature only for test y set
#     # TODO 세번째 인자로 들어가는 값이 참조형으로 들어가서 원본까지 변경된다
#     scaling 대상의 어떤 인덱스가 어떤 특징인지 모르니까
#     그걸 알기위해 y_feature를 함께 활용함
#     y_features ['ap-buoyKMA1-future01', ..., 'ap-buoyKMA1-future24']
#     """
#     y_features_unique = set([item.split("_")[0] for item in y_featureNames])

#     for feat_name in y_features_unique:
#         transformer_tmp = transformers[feat_name]

#         if data.ndim == 1:
#             data = transformer_tmp.inverse_transform(np.expand_dims(data, axis=1))
#         else:
#             idxes_y = [i for i, item in enumerate(y_featureNames) if feat_name in item]
#             for tmp_idx in idxes_y:
#                 data[:, tmp_idx] = transformer_tmp.inverse_transform(
#                     np.expand_dims(data[:, tmp_idx], axis=1)
#                 ).squeeze()

#     return data


# def _scale_one_feature_each_timePoint(
#     fn: object,
#     df: np.ndarray,
# ) -> tuple:
#     """Apply distribution transformer for each feature"""
#     for i in range(df.shape[1]):
#         df[:, i] = fn.transform(np.expand_dims(df[:, i], axis=1)).squeeze()
#     return df


# def apply_Scaler_timeSeries_2D(
#     cfg: OmegaConf,
#     X: np.ndarray = None,
#     columns_X: List[str] = None,
#     y_or_None: np.ndarray = None,
#     columns_y_or_None: List[str] = None,
#     given_scaler: dict = None,
# ) -> tuple:
#     """Apply scaler
#     # 가장 과거의 특징(lag6)으로 현재, 미래를 스케일링 함.
#     2D에 여러 lagging정보가 펼쳐져 있고, 이 중에서 같은 feature들을 column이름을
#     바탕으로 index추려서 scaling하는 로직임.
#     3D는 인덱싱이 다르게 들어가므로 함수 따로 만듦.
#         나중에 2D, 3D 합칠려면 합치기 (복잡해질듯)
#     Usage Case:
#         classifier : X 만 변형, y는 라벨이니까 안건드림
#         regressor : X, y 둘 다 바꾸는데, y를 X의 transformer로 바꿈.
#             time lagging이 있다면, lag가장 과거자료로 모든 lag time point를 변형함.
#             - 가장 과거의 특징(lag6)으로 현재, 미래를 스케일링 함.
#             - 현재 시간 (lag0)을 기준으로 해도 되지만,
#             - 이 hty과제의 reproduce의 residual입력은 lag00를 안쓰므로 ..
#             만약 X에 없는 y에만 있는 특징이 있다면,
#             그 자료의 가장 과거 자료로 전체 시간대 스케일링
#             y 특징이 X에 없는 특수한 경우라면 y 학습자료로 자체 scaling
#     """
#     assert X is not None and columns_X is not None, "Invalid X for scaling!"
#     assert X.ndim == 2, "X should be 2D array!"

#     if y_or_None is not None:
#         assert y_or_None.ndim <= 2, "y should be 1D or 2D array!"
#         assert (
#             columns_y_or_None is not None
#         ), "column information should be exist for proper indexing!"
#         if isinstance(y_or_None, pd.DataFrame):
#             assert (
#                 columns_y_or_None == y_or_None.columns
#             ).all(), "y column information is not matched!!"
#             y_or_None = y_or_None.values

#     # HTY사업 전용 선조건 검사
#     assert (
#         "reproduce" in cfg.exp_name or "predict" in cfg.exp_name
#     ), "Invalid experiment name!"
#     filter_x = "01" if "reproduce" in cfg.exp_name else "00"
#     filter_y = "00" if "reproduce" in cfg.exp_name else "01"

#     # reproduce : 각 특징별 lag00로 scaling, residual은 lag01로 scaling
#     X_features_unique = set(
#         [item.split("_")[0] for item in columns_X if filter_x in item]
#     )

#     if columns_y_or_None is not None:
#         y_features_unique = set(
#             [item.split("_")[0] for item in columns_y_or_None if filter_y in item]
#         )

#     all_scalers = {}
#     processed_y_feat_names = []
#     for feat_x in X_features_unique:
#         idices_column = [i for i, item in enumerate(columns_X) if feat_x in item]

#         if given_scaler is not None and feat_x in given_scaler.keys():
#             scaler_tmp = given_scaler[feat_x]
#         else:
#             # 가장 과거의 특징(lag6)으로 현재, 미래를 스케일링 함.
#             # 현재 시간 (lag0)을 기준으로하는게 제일 일반적인거 같지만,
#             # 이 hty과제의 reproduce의 residual입력은 lag00를 안쓰므로
#             scaler_tmp = get_transformer(cfg.scaler_type)
#             scaler_tmp.fit(
#                 np.expand_dims(X[:, idices_column[0]], axis=1)
#             )  # inplace하게 바뀜

#         all_scalers.update({feat_x: scaler_tmp})

#         # scale X
#         scaler_out_Xtr = _scale_one_feature_each_timePoint(
#             scaler_tmp, X[:, idices_column]
#         )
#         X[:, idices_column] = scaler_out_Xtr

#         # scale y if it is regression task
#         if cfg.is_regressor and columns_y_or_None is not None:
#             # multi-output y 면 output 종류별로 시간별로 transform 적용
#             # 모든 lagging 다 가져와서 같이 처리
#             idices_y = [i for i, item in enumerate(columns_y_or_None) if feat_x in item]
#             if len(idices_y) > 0:
#                 scaler_out_ytr = _scale_one_feature_each_timePoint(
#                     scaler_tmp, y_or_None[:, idices_y]
#                 )
#                 y_or_None[:, idices_y] = scaler_out_ytr
#                 processed_y_feat_names.append(feat_x)

#     # transform 안된 y feature들 나중에 모아서 처리.
#     if cfg.is_regressor and columns_y_or_None is not None:
#         unprocessed_y_feat_names = y_features_unique - set(processed_y_feat_names)
#         for idx, feat_y in enumerate(unprocessed_y_feat_names):
#             idices_y = [i for i, item in enumerate(columns_y_or_None) if feat_y in item]

#             if given_scaler is not None and feat_y in given_scaler.keys():
#                 transformer_tmp_y = given_scaler[feat_y]
#             else:
#                 transformer_tmp_y = get_transformer(cfg.scaler_type)
#                 transformer_tmp_y.fit(np.expand_dims(y_or_None[:, idices_y[0]], axis=1))

#             all_scalers.update({feat_y: transformer_tmp_y})

#             scaler_out_ytr = _scale_one_feature_each_timePoint(
#                 scaler_tmp, y_or_None[:, idices_y]
#             )
#             y_or_None[:, idices_y] = scaler_out_ytr

#     # classifier면 y는 변형 안되고 그대로 반환.
#     return all_scalers, X, y_or_None


# def apply_Scaler_timeSeries_3D(
#     cfg: OmegaConf,
#     X: np.ndarray = None,
#     columns_X: List[str] = None,
#     y_or_None: np.ndarray = None,
#     columns_y_or_None: List[str] = None,
#     given_scaler: dict = None,
# ) -> tuple:
#     """Apply scaler
#     # deprecated라고 한 이유: 일반적인 DL에서 전혀 이렇게 처리하지 않음.
#     # 일반적인 DL과제에서는 이렇게 전처리 복잡하게 안함.
#     # 왜냐하면 Batch items들을 미리 뽑아서 3차원으로 만들어놓질 않거든.
#     # 그냥 dataloader로 2D에서 즉석으로 뽑아서 사용하는게 일반적임
#     # 나는 2D ML방식을 응용하느라 복잡하게 하고있는데, 애초에 ML방식을 많이 수용할 필요가 없음.
#     # 그러면 아래와 같은 조금은 어색한 방식 (lag6으로 현재, 미래를 scaling 한다는 ..)
#         을 피할 수 있음.
#     # 다만, 모든 y가 X안에 포함된 feature라는 것은 같이 가져가서 복잡도를 줄이기로 함.
#     # 애초에 같은 design matrix에서 X랑 y랑 인덱스만 다르게 해서 뽑은거니깐,
#     # y에 다른 feature가 끼어들어갈 수 없음.
#     # 시간정보 같은경우는 positional encoding, 위경도를 encoding해서 넣는
#     # transformer 응용연구사례들으 참고해서 넣는게 딥러닝스러운 방법인 것 같다.
#     """
#     assert X is not None and columns_X is not None, "Invalid X for scaling!"
#     assert X.ndim == 3, "X should be 3D array!"
#     if y_or_None is not None:
#         assert y_or_None.ndim >= 2, "y should be 2D or 3D array!"
#         assert (
#             columns_y_or_None is not None
#         ), "column information should be exist for proper indexing!"
#         if isinstance(y_or_None, pd.DataFrame):
#             y_or_None = y_or_None.values

#     # HTY사업 전용 선조건 검사
#     assert (
#         "reproduce" in cfg.exp_name or "predict" in cfg.exp_name
#     ), "Invalid experiment name!"
#     filter_x = "01" if "reproduce" in cfg.exp_name else "00"
#     filter_y = "00" if "reproduce" in cfg.exp_name else "01"

#     # reproduce : 각 특징별 lag00로 scaling, residual은 lag01로 scaling
#     X_features_unique = set(
#         [item.split("_")[0] for item in columns_X if filter_x in item]
#     )

#     if columns_y_or_None is not None:
#         y_features_unique = set(
#             [item.split("_")[0] for item in columns_y_or_None if filter_y in item]
#         )

#     all_scalers = {}
#     processed_y_feat_names = []
#     for feat_x in X_features_unique:
#         idices_column = [i for i, item in enumerate(columns_X) if feat_x in item]

#         if given_scaler is not None and feat_x in given_scaler.keys():
#             scaler_tmp = given_scaler[feat_x]
#         else:
#             # 가장 과거의 특징(lag6)으로 현재, 미래를 스케일링 함.
#             # 현재 시간 (lag0)을 기준으로하는게 제일 일반적인거 같지만,
#             # 이 hty과제의 reproduce의 residual입력은 lag00를 안쓰므로
#             scaler_tmp = get_transformer(cfg.scaler_type)
#             scaler_tmp.fit(
#                 np.expand_dims(X[:, idices_column[0]], axis=1)
#             )  # inplace하게 바뀜

#         all_scalers.update({feat_x: scaler_tmp})

#         # scale X
#         scaler_out_Xtr = _scale_one_feature_each_timePoint(
#             scaler_tmp, X[:, idices_column]
#         )
#         X[:, idices_column] = scaler_out_Xtr

#         # scale y if it is regression task
#         if cfg.is_regressor and columns_y_or_None is not None:
#             # multi-output y 면 output 종류별로 시간별로 transform 적용
#             # 모든 lagging 다 가져와서 같이 처리
#             idices_y = [i for i, item in enumerate(columns_y_or_None) if feat_x in item]
#             if len(idices_y) > 0:
#                 scaler_out_ytr = _scale_one_feature_each_timePoint(
#                     scaler_tmp, y_or_None[:, idices_y]
#                 )
#                 y_or_None[:, idices_y] = scaler_out_ytr
#                 processed_y_feat_names.append(feat_x)

#     # transform 안된 y feature들 나중에 모아서 처리.
#     if cfg.is_regressor and columns_y_or_None is not None:
#         unprocessed_y_feat_names = y_features_unique - set(processed_y_feat_names)
#         for idx, feat_y in enumerate(unprocessed_y_feat_names):
#             idices_y = [i for i, item in enumerate(columns_y_or_None) if feat_y in item]

#             if given_scaler is not None and feat_y in given_scaler.keys():
#                 transformer_tmp_y = given_scaler[feat_y]
#             else:
#                 transformer_tmp_y = get_transformer(cfg.scaler_type)
#                 transformer_tmp_y.fit(np.expand_dims(y_or_None[:, idices_y[0]], axis=1))

#             all_scalers.update({feat_y: transformer_tmp_y})

#             scaler_out_ytr = _scale_one_feature_each_timePoint(
#                 scaler_tmp, y_or_None[:, idices_y]
#             )
#             y_or_None[:, idices_y] = scaler_out_ytr

#     # classifier면 y는 변형 안되고 그대로 반환.
#     return all_scalers, X, y_or_None


def is_df_column_sorted_in_timeOrder(
    cfg: OmegaConf,
    data: Union[pd.DataFrame, pd.Series],
    is_future: bool = False,
) -> bool:
    """given pd.DataFrame data (column has lagging informations),
    if the given data column is ordered from past to present,
    return True. Else: return False, sorted strangely: raise ValueError

    {obsOrPred}_{lagNumber}_{featureName} 이 문법
    또는 {feature}_lag{lagNumber}로 작성함
    """

    if isinstance(data, pd.DataFrame):
        target = data.columns
    elif isinstance(data, pd.Series):
        target = data.index
    else:
        raise ValueError("data should be pd.DataFrame or pd.Series !")

    # drop lagging-unrelated informations
    # warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)

    # warning에 맞춰서 sorting하는 순간, 시간순서가 의미없이 바뀔 수 있음
    # 시간순서 관계없는 meta 제거
    for item in cfg.meta_types:
        if item in target:
            target = target.drop(item)

    # column format 처리
    if isinstance(target[0], tuple):
        # 이중 칼럼
        time_info = [int(item[-1][-2:]) for item in target]
    elif len(target[0].split("_")) == 2:
        time_info = [int(item[-2:]) for item in target]
    elif len(target[0].split("_")) == 3:
        time_info = [int(item.split("_")[1]) for item in target]
    else:
        raise ValueError("Unknown lagging marking format !")

    time_info_ascend = sorted(time_info, reverse=False)
    time_info_descend = sorted(time_info, reverse=True)

    # check ascending order
    if is_future:
        # 미래자료는 index가 클수록 더 먼 미래자료임
        # : 오름차순이 시간순서

        if time_info == time_info_ascend:
            # 작수 -> 큰수 : 현재 -> 미래
            return True

        elif time_info == time_info_descend:
            # 큰수 -> 작은수 : 미래 -> 과거
            return False

        else:
            raise ValueError("The column of given DataFrame is irregularly sorted!")
    else:
        # 과거자료는 index가 클수록 더 과거 미래자료임
        # : 내림차순이 시간순서

        if time_info == time_info_ascend:
            # 작수 -> 큰수 : 현재 -> 과거
            return False

        elif time_info == time_info_descend:
            # 큰수 -> 작은수 : 과거 -> 현재
            return True

        else:
            raise ValueError("The column of given DataFrame is irregularly sorted!")


def _get_timeIndexSiteBoundary(
    indicies: pd.core.indexes.datetimes.DatetimeIndex,
):
    """다른 site가 되는 지점을 반환. 같은  지점의 끝이 아니라, 다른 지점이 시작되는 위치!"""
    assert len(indicies) > 0, "given indices has no index"

    site_time_boundary = [
        i + 1
        for i in range(len(indicies[:-1]))
        if indicies[i] > indicies[i + 1]
        # 시간 역순이 되는 순간도 있지만, 불연속적으로 증가하는 구간도 기준이 될 수 있음.
    ]

    return site_time_boundary


def slice_index_into_timeIndexSiteBoundary(
    item: pd.core.indexes.datetimes.DatetimeIndex,
):
    """slice dataframe into each site (시간 분절 기준)"""

    indices_each_site = []

    boundaries = _get_timeIndexSiteBoundary(item)

    idx_before = 0
    for idx_boundary in boundaries:
        indices_each_site.append(item[idx_before:idx_boundary])
        idx_before = idx_boundary

    indices_each_site.append(item[idx_boundary:])

    return indices_each_site, boundaries


def get_intersect_df_of_timeIndexSiteBoundary(df1: pd.DataFrame, df2: pd.DataFrame):
    """site 구분하면서 feature 합치는 함수
    df1, df2가 모두 같은 site갯수를 가진다 가정.
    1. 각 site별로 df1, df2 나눈다
    2. 각 site번호 별로 중복 time-index에 대해서만 feature 합친다 (column-wise)
    3. 합쳐진 각 site정보를 합친다 (row-wise)
    """
    # 지점별 날짜 index, scaler index 얻음
    indices_eachSite, boundaries1 = slice_index_into_timeIndexSiteBoundary(df1.index)
    indices_eachSite2, boundaries2 = slice_index_into_timeIndexSiteBoundary(df2.index)

    assert len(indices_eachSite) == len(indices_eachSite2), "feature별 site수가 다름!"

    # 지점별로 중복 날짜 추출해서 특징 합치기
    boundaries1.append(len(df1))
    boundaries2.append(len(df2))
    boundary_before1 = 0
    boundary_before2 = 0
    merged_two_feat_allSite = []
    for i, (idx1, idx2) in enumerate(zip(indices_eachSite, indices_eachSite2)):
        site_df1 = df1.iloc[boundary_before1 : boundaries1[i]]
        site_df2 = df2.iloc[boundary_before2 : boundaries2[i]]

        intersect = idx1.intersection(idx2)
        commonIdx_feat1 = site_df1.loc[intersect]
        commonIdx_feat2 = site_df2.loc[intersect]

        merged_two_feat_allSite.append(
            pd.concat([commonIdx_feat1, commonIdx_feat2], axis=1)
        )

        # 다음 loop에 쓸 boundary index 초기화
        boundary_before1 = boundaries1[i]
        boundary_before2 = boundaries2[i]

    allSite_allFeature_merged = pd.concat(merged_two_feat_allSite, axis=0)

    return allSite_allFeature_merged


def get_column_siteBoundary(
    cfg: OmegaConf, columns: pd.core.indexes.multi.MultiIndex
) -> list:
    """다른 site가 되는 지점을 반환. 같은  지점의 끝이 아니라, 다른 지점이 시작되는 위치!"""
    assert len(columns) > 0, "given indices has no index"

    # warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)
    # 시간순서 관계없는 meta 제거
    columns_edit = columns.copy()

    for item in cfg.meta_types:
        if item in columns:
            columns_edit = columns_edit.drop(item)

    # column이 어떤 타입인지에 따라 가공
    if isinstance(columns_edit[0], tuple):
        values = [int(item[1][-2:]) for item in columns_edit]
    elif isinstance(columns_edit[0], str):
        values = [int(item[-2:]) for item in columns_edit]
    else:
        raise ValueError("Unknown column value type!")

    site_time_boundary = [0]
    site_time_boundary.extend(
        [
            i + 1 + len(cfg.meta_types)
            for i in range(len(values[:-1]))
            if values[i] < values[i + 1]
        ]
    )
    site_time_boundary.append(len(columns))

    return site_time_boundary


def is_equivalent_time_interval(
    interval: pd.core.indexes.datetimes.DatetimeIndex,
    timeInterval: pd._libs.tslibs.timedeltas.Timedelta,
) -> bool:
    assert isinstance(
        interval, pd.core.indexes.datetimes.DatetimeIndex
    ), "only pd.core.indexes.datetimes.DatetimeIndex is allowed!"

    analysis = interval.to_series().diff().unique()

    if len(analysis) == 2 and analysis[1] == timeInterval:
        return True
    return False


def get_singleColName_from_multiCol(
    columns: pd.core.indexes.base.Index, sep: str = "_"
) -> list:
    names = []
    for c1, c2 in columns:
        if c2 == "":
            names.append(f"{c1}")
        else:
            names.append(f"{c1}{sep}{c2}")
    return names


def get_multiColName_from_sinlgeCol(
    columns: Union[pd.core.indexes.base.Index, str], sep: str = "_"
) -> list:
    if isinstance(columns[0], str):
        # KHOA같은 경우는 target이름에도 KG_0025처럼 underbar있어서 이상하게
        # 짤릴 수 있음 이때 rsplit으로 오른쪽 _lag00같은것만 자르도록 해야함!!
        col1 = [col.rsplit(sep, maxsplit=1)[0] for col in columns]
        col2 = [col.split(sep)[-1] for col in columns]
    else:
        col1 = [col[0] for col in columns]
        col2 = [col[1] for col in columns]
    return [col1, col2]

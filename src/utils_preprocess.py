from typing import Tuple, Union, Optional, List, Generator, Dict, Any
import os
import sys
import joblib
import pandas as pd
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from omegaconf import OmegaConf
from typing import List, Union
from sklearn.model_selection import StratifiedGroupKFold, KFold
from utils import (
    get_scaler_transformer,
    is_df_column_sorted_in_timeOrder,
    get_intersect_df_of_timeIndexSiteBoundary,
    is_equivalent_time_interval,
    get_multiColName_from_sinlgeCol,
    get_singleColName_from_multiCol,
    get_index_of_matching_substring,
    convert_infer_hourStr,
)

pd.options.mode.copy_on_write = True


class Dataset_HTY_pred(Dataset):
    ...

    # TODO prediction할 때는 tr, val ,te나누거나 할 필요없이 간단한 연산만 수행하면 됨
    def __init__(): ...


class Dataset_NIPA(Dataset):
    """Dataset object class optimized for NIPA project deep learning task!
    Args:
        cfg (OmegaConf): config file
        df (pd.DataFrame): input dataframe
        trValTe_idx (list): train, val, test index
        flag (str): train, val, test flag
        scaler_from_tr (object): scaler object from training set

    Procedure:
        1. split data into tr, val, te
        2. apply scaler
        3. apply lagging and future data
        4. remove nan
        5. make 3d data
    """

    def __init__(
        self,
        cfg: OmegaConf,
        idx_TrValTe: list,
        flag: str = None,
        scaler_from_tr: object = None,
    ):
        """
        idx_TrValTe: index indicating one of train or val or test set
        """
        assert flag is not None, "flag should be set!"

        self.cfg = cfg
        self.trValTe_idx = idx_TrValTe
        self.flag = flag
        if hasattr(cfg, "clsfPretrain_gen_dataloader"):
            self.clsfPretrain_gen_dataloader = cfg.clsfPretrain_gen_dataloader
        else:
            self.clsfPretrain_gen_dataloader = False

        # 순서주의!
        df = df.iloc[idx_TrValTe]

        if not is_equivalent_time_interval(df.index, pd.Timedelta(cfg.time_interval)):
            # 이제 22년을 test로 쓰고 나머지는 학습으로써서
            # 21년말에서 23년으로 이어지니깐 시간순서가 점프하게 됨.
            # 임시로 빈 시간대 채움
            # CAUTION: random shuffle해서 tr, val 추출하면 tr사이사이가 비어서
            # lagging까지 적용하면 tr전체가 nan이되는 마법을 볼 수 있음.
            df = df.asfreq(pd.Timedelta(cfg.time_interval))

        # get class weight only from training set
        if self.flag == "train":
            self.class_weight = self.__calc_class_weight(self.df)
        else:
            self.class_weight = None

        # get scaler from only from the training set
        if self.flag == "train":
            self.__set_scaler()
        else:
            assert scaler_from_tr is not None, "scaler should be set in train flag!"
            self.scaler = scaler_from_tr
        self.__apply_scaler()

        self.__set_lag_future_data()

        # fill_missing_modal이더라도 진행은 하되, y에 있는 nan은 허용하지 않음
        self.__remove_nan()

        # ================ 미리 3d reshape하는게 성능상 좋음 ================
        # nan유무 관계없이 3d shape 만들어짐
        X_obs_2d = self.x
        self.time_indices_final = X_obs_2d.index

        # xarray 쓰던 시절 (심지어 더 느림)
        # X_obs_2d_dummy = X_obs_2d.copy()
        # X_obs_2d_dummy.columns = get_multiColName_from_sinlgeCol(X_obs_2d.columns)
        # xarray = X_obs_2d_dummy.stack(dropna=False).to_xarray().to_array()
        # X_obs_3d_ = np.transpose(xarray.values, [1, 2, 0])
        # X_obs_3d_ = X_obs_3d_[:, ::-1, :]  # 뒤집어줘야 시간순서 맞음!!
        # cols_3d = list(xarray._indexes["variable"].to_pandas_index())
        # X_obs_3d_ = X_obs_3d_.squeeze()

        feat_uniq = X_obs_2d.filter(like="lag00").columns
        cols_3d = [item.split("_")[0] for item in feat_uniq]

        assert (
            self.cfg.seq_len * len(cols_3d) == X_obs_2d.shape[1]
        ), "X_obs_2d shape is wrong!"

        X_obs_3d = np.zeros(
            (X_obs_2d.shape[0], self.cfg.seq_len, len(cols_3d)), dtype=np.float32
        )
        for i, feat in enumerate(cols_3d):
            feat_cols = [col for col in X_obs_2d.columns if col.startswith(feat)]
            X_obs_3d[:, :, i] = X_obs_2d[feat_cols].values

        # self.is_targetTime = self.time_indices_final.isin(targetTime_whole)

        if self.flag == "train":
            # class_weight를 target이면, non-target / target 비율만큼 준다.
            magnitude = (
                (len(self.time_indices_final) - self.is_targetTime.sum())
                / (self.is_targetTime.sum())
            ) * self.cfg.class_weight_regulator
            print(f"magnitude : {magnitude}")

            if not cfg.give_weight_by.weight_style == "noWeight":
                # residual높은거에 가중치 적용됬는데, target이면 추가 가중치 먹음
                mask = (self.class_weight > 1) & self.is_targetTime
                self.class_weight[mask] += magnitude

                if self.cfg.give_weight_by.weight_to_springTide:
                    # springTide이면서 residual높으면 더 가중치!
                    mask = (self.class_weight > 1) & self.is_springTide
                    self.class_weight[mask] += magnitude

                    # springTide이면서 targetTime이면서 residual높으면 더더 가중치!
                    mask_ultamite = mask & self.is_targetTime
                    self.class_weight[mask_ultamite] += magnitude

        if self.cfg.is_diff_residual:
            # self.y become y_diff
            # if should be recovered using recover_diff_residual()
            # which is using self.diff_base
            self.__make_diff_residual()

        # 마무리: dataset에 쓸만한 property들 저장
        if isinstance(self.x, pd.DataFrame):
            self.cols_3d = cols_3d
            self.x = X_obs_3d.astype(np.float32)
            # self.columns_xlag = self.x.columns
            # self.x = self.x.values.astype(np.float32)

        if isinstance(self.y, pd.DataFrame):
            self.columns_ylag = self.y.columns
            self.y = self.y.values.astype(np.float32)

    def __calc_class_weight(self, df: pd.DataFrame):
        """
        weight의 의미가 ml, dl 다름
            ml : tree 분기에 class weight를 주는 의미. label 0인 개체 weight 덜주기
                (간접적으로 1가중치 주는것임)
            dl :
                1. 클래스 별 loss weight: 1을 틀리면 cost팍팍주기 (hparam으로 조절)
                2. 클래스 1인 개체 더 많이 뽑기 : WeightedRandomSampler로
                항 별로 정해질 값으로 조절됨
                즉, ml보다 class imbalance 두배로 신경쓰긴 함. 오버피팅 조심할것!
        """
        assert self.cfg.give_weight_by.weight_style in [
            "function",
            "constant",
            "noWeight",
        ], "weight style is given wrong!"
        # FIXME 하드코딩: residual만을 대상으로 코딩함.
        # 미래 예측시간대의 residual 최댓값을 가중치 대상으로 삼음!
        df = df.filter(like="residual")
        df_target_value = pd.concat(
            [
                df.shift(periods=-int(pred), freq=self.cfg.time_interval).add_suffix(
                    f"_future{int(pred):02d}"
                )
                for pred in self.cfg.infer_hour_decoded
            ],
            axis=1,  # column이 늘어남
        )
        df_target_value = df_target_value.fillna(0).abs()
        target_value = np.nanmax(df_target_value.values, axis=1)

        # give less weight in y==0 samples
        class_weight = np.ones_like(df_target_value.iloc[:, 0])

        threshold = self.cfg.give_weight_by.thresh_dict[self.cfg.infer_feature]
        if self.cfg.give_weight_by.weight_style == "function":
            value = np.clip(target_value - threshold, 0, None)
            class_weight = value + 1
            # class_weight = (
            #     value + 1 / self.cfg.give_weight_by.weight
            # ) * self.cfg.give_weight_by.weight
            # class_weight = class_weight.clip(
            #     1, self.cfg.give_weight_by.weight
            # ).squeeze()

        elif self.cfg.give_weight_by.weight_style == "constant":
            mask = target_value > threshold
            class_weight[mask] = self.cfg.give_weight_by.weight

        elif self.cfg.give_weight_by.weight_style == "noWeight":
            pass

        assert len(df_target_value) == len(
            class_weight
        ), "class_weight length is wrong!"

        return class_weight

    def get_class_weight(self) -> np.ndarray:
        return self.class_weight

    def __set_scaler(self):
        """get scaler using df_train"""
        assert self.flag == "train", "scaler should be set only in train flag!"
        scaler = get_scaler_transformer(self.cfg.scaler_type)

        # 240701일 수정내역: nan있어도 scaler적용됨. self.outlier_value_based를
        # 미리 nan처리해서 outlier없이 scaler를 만드는게 상식적임!
        # before: residual의 mean, var : [2.627, 323.3]
        # after:  residual의 mean, var : [2.616, 277.05]
        scaler.fit(self.df)
        self.scaler = scaler

    def __apply_scaler(self):
        """apply scaler to the df of matching flag"""
        self.df = pd.DataFrame(
            self.scaler.transform(self.df),
            columns=self.df.columns,
            index=self.df.index,
        )

    def __set_lag_future_data(self):
        """get lagging and future data for each flag
        y feature는 residual만 있다고 가정함 (2023년 ML모델 호환은 아직 구현 안함)"""

        # FIXME: lagging for 2d data
        # TODO: lagging for 3d image data

        df = self.df
        x_lag, x_future = get_Xlag_Xfuture(self.cfg, df)
        TWH_future = get_DataFuture(self.cfg, self.df_TWH_predTide)

        # outlier qc
        nan_mask = pd.Index(self.outlier_value_based).intersection(df.index)
        df.loc[nan_mask] = np.nan
        TWH_future.loc[nan_mask] = np.nan

        TWH_future.drop(columns="TWH_future00", inplace=True)
        # TODO 일단은 단일 예측변수만 지원하는 코딩을 했는데, 일반화 되야하면 어떡하지?
        # 그냥 단순히 many-to-many로 입력자료 그대로 예측하는 경우가 대부분일것 같음
        # 그렇다면 단순히 timeIndex만 잘 조정하면 됨
        y = x_future.filter(like=self.cfg.infer_features[0])

        if self.cfg.is_timeseries_forecast and not is_df_column_sorted_in_timeOrder(
            self.cfg, y, is_future=True
        ):
            y = y.iloc[:, ::-1]
            TWH_future = TWH_future.iloc[:, ::-1]

        assert len(x_lag) == len(y), "x_lag, y의 길이가 다름!"

        # 입력자료에서 빼내기
        for col in self.cfg.do_not_use_features:
            for _col in x_lag.columns:
                if col in _col:
                    x_lag = x_lag.drop(columns=_col)

        self.x = x_lag
        self.y = y
        self.TWH_future = TWH_future

    def __remove_nan(self):
        # remove nan
        # fill_missing_modal이더라도 진행은 하되, y에 있는 nan은 허용하지 않음
        x = self.x
        y = self.y

        if not self.cfg.fill_missing_modal:
            bool1 = x.isna().any(axis=1)
            bool2 = y.isna().any(axis=1)
            drop_mask = bool1 | bool2
        else:
            drop_mask = y.isna().any(axis=1)

        if self.class_weight is not None:  # for only train
            self.class_weight = self.class_weight[np.flatnonzero(~drop_mask)]
            assert (
                len(self.class_weight) > 0
            ), "all input data contains nan! Debugging is needed!"

        X_nan_checked = x.iloc[np.flatnonzero(~drop_mask)]
        y_nan_checked = y.iloc[np.flatnonzero(~drop_mask)]

        missing_ratio_df = pd.DataFrame(
            {"missing_ratio": [sum(drop_mask) / len(x) * 100]}, index=[self.cfg.station]
        )
        dash_board_path = "/".join(self.cfg.log_path.split("/")[:3])
        missing_ratio_path = os.path.join(dash_board_path, "missing_ratio.csv")
        if os.path.exists(missing_ratio_path):
            existing_df = pd.read_csv(missing_ratio_path, index_col=0)
            missing_ratio_df = pd.concat([existing_df, missing_ratio_df], axis=0)
        missing_ratio_df.to_csv(missing_ratio_path)

        if self.cfg.check_obs_missing_ratio:
            # X 뿐만 아니라 y에 의한 nan도 있음!!
            for col in x.columns:
                feat_tmp = x[col]
                missing_one_feat = feat_tmp.isna().sum().values[0] / len(feat_tmp) * 100
                print(f"missing ratio of {col} : {missing_one_feat :.2f}")

        # check nan
        if self.class_weight is not None:
            assert np.isnan(self.class_weight).sum() == 0, "class_weight has nan!"
        if not self.cfg.fill_missing_modal:
            assert X_nan_checked.isna().sum().sum() == 0, "X has nan!"
        assert y_nan_checked.isna().sum().sum() == 0, "y has nan!"

        self.x = X_nan_checked
        self.y = y_nan_checked

    def inverse_transform(self, data: torch.Tensor) -> np.ndarray:
        """scaler 및 diff recovery도 수행함!"""
        if isinstance(data, torch.Tensor):
            data = data.cpu().detach().numpy()
        elif isinstance(data, np.ndarray) or isinstance(data, pd.DataFrame):
            pass
        else:
            raise ValueError("data should be torch.Tensor or np.ndarray!")

        if data.ndim == 3:
            if self.cfg.is_diff_residual:
                idx_residual = self.cols_3d.index("residual")
                data[..., idx_residual] = self.recover_diff_residual(
                    data[..., idx_residual]
                )

            for i in range(data.shape[1]):
                data[:, i, :] = self.scaler.inverse_transform(data[:, i, :])
            return data
        else:
            if self.cfg.is_diff_residual:
                data = self.recover_diff_residual(data)
            return self.scaler.inverse_transform(data)

    # def __getitems__(self, idices):  # 이 함수는 indices 한번에 받는 함수임.

    def __getitem__(self, idx):
        x = self.x[idx, ...]  # lagging hours x n_features

        if hasattr(self.cfg, "fill_missing_modal") and self.cfg.fill_missing_modal:
            # x: [lagging hours, Channel]
            pairs = ~torch.isnan(x).any(axis=0)  # 이건 torch에서만 가능
            x[:, ~pairs] = 0.0  # nan있는 특징은 모든 시간에 대해서 0으로 덮어버림
            # FIXME:/home/sdh/HTY/src/utils_preprocess.py:583: UserWarning:
            # masked_fill_ received a mask with dtype torch.uint8, this behavior
            # is now deprecated,please use a mask with dtype torch.bool instead.
            # (Triggered internally at ../aten/src/ATen/native/TensorAdvancedIndexing.cpp:1772.)

            # TODO:FIXME: 이렇게 하나라도 missing이면 아예 날려버렸는데
            # 그거 대신에 nan아닌게 있어도 전체 0으로 덮어버리는게 조금이라도 자료 살림.
            # 더 최적화된 방법은 연구대상!!
            accessories = {"pairs": pairs}
        else:
            accessories = {}

        if self.clsfPretrain_gen_dataloader:
            y = self.class_label[idx]
            return x, y, {}, idx

        y = self.y[idx]

        return x, y, accessories, idx

    def __len__(self):
        return len(self.x)

    def recover_TWH(self, data):
        """TWH 원본 값으로 되돌리는 함수"""
        # FIXME data가 diff_recover, inv_scaler 둘 다 처리된 상태여야 함!
        # FIXME self.TWH_future가 diff, scaler 둘다 처리 안된건지 확인!
        assert False, "check something!"
        return data + self.TWH_future


def data_provider(
    cfg: OmegaConf,
    data_df: pd.DataFrame,
    idx_TrValTe: list,
    flag: str = None,
    scaler_from_tr: object = None,
):
    """input: cfg, data_df, train_idx, valid_idx, test_idx
    -> return dataset, data_loader"""
    assert flag is not None, "flag should be set! [train, val, test, pred]"

    if flag == "train":
        data_set = Dataset_NIPA(cfg, data_df, idx_TrValTe, flag)
        weight_for_sampler = data_set.get_class_weight()
        sampler = WeightedRandomSampler(
            weight_for_sampler, len(weight_for_sampler), replacement=True
        )
        data_loader = DataLoader(
            data_set,
            sampler=sampler,
            # 두번째 인자만큼 sampling을 해서 뽑힌 아이의 index를반환.
            batch_size=cfg.batch_size,
            # shuffle=True,  # 위에 sampler가 알아서 shuffle 해줌.
            drop_last=True,
            persistent_workers=True,  # 켜놔야 좀더 빠름
            pin_memory=True,  # 켜놔야 좀더 빠름
            num_workers=cfg.num_workers,
        )

    elif flag == "val":
        data_set = Dataset_NIPA(
            cfg, data_df, idx_TrValTe, flag, scaler_from_tr=scaler_from_tr
        )
        data_loader = DataLoader(
            data_set,
            sampler=None,
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=True,
            persistent_workers=True,
            pin_memory=True,
            num_workers=cfg.num_workers,
        )

    elif flag == "test":
        data_set = Dataset_NIPA(
            cfg, data_df, idx_TrValTe, flag, scaler_from_tr=scaler_from_tr
        )
        data_loader = DataLoader(
            data_set,
            sampler=None,
            batch_size=1,
            shuffle=False,
            drop_last=False,
            persistent_workers=True,
            pin_memory=True,
            num_workers=cfg.num_workers,
        )
    else:
        data_set = None  # FIXME

    return data_set, data_loader


class Custom_kfold_CV:
    """Define kfold evaluation split points using StratifiedGroupKFold"""

    def __init__(self, cfg: OmegaConf):
        self.cfg = cfg
        self.cv_periods = cfg.cv_periods

        # validation set도 마찬가지로, 1년치 혹은 1 / 5 로 통째로 나누는게
        # 시계열 추세를 헝크리지 않고 확인하기 좋은것같다.
        # 그러면 shuffle = False로 놓기
        # 하루단위로 group나눠서 random split하는건 선행연구에서 못 본듯한 방법임.
        # 그리고 하루 이상 lagging이나 future가 세팅되버리면 사용하기 어려운듯.

        # 하지만, trVal이 매년 업데이트되는 과정에서 validation group이 계속 바껴서
        # 모델의 학습 상태가 좋거나 나빠질 수 있다는 단점이 있음.

        # FIXME hardcoding !!!
        # self.split_method = KFold(
        #     n_splits=self.cfg.val_split_ratio,
        #     shuffle=False,  # FIXME
        #     # random_state=cfg.random_seed,
        # )

        self.split_method = "lastYear"
        # self.split_method = "debug"  # TODO FIXME

    def split_kfold(
        self,
        indices: pd.core.indexes.datetimes.DatetimeIndex,
        X: pd.DataFrame = None,
        y_dummy: pd.DataFrame = None,
    ) -> Generator[list, list, list]:
        for period in self.cv_periods:
            test_mask = np.logical_and(period[0] <= indices, indices <= period[1])

            indices_test = np.flatnonzero(test_mask)
            indices_trVal = np.flatnonzero(~test_mask)

            if isinstance(self.split_method, StratifiedGroupKFold):
                X_trainVal = X.iloc[indices_trVal]
                # class없는 regression task에서 그룹설정 하기위한 꼼수
                y_dummy = np.random.randint(0, 4, len(indices))
                groups = indices.year * 366 + indices.dayofyear

                idices_train, idices_valid = list(
                    self.split_method.split(X_trainVal, y_dummy, groups=groups)
                )[0]
            elif isinstance(self.split_method, KFold):
                idices_train, idices_valid = list(
                    self.split_method.split(indices_trVal)
                )[
                    -1
                ]  # 마지막 split만 사용
            elif self.split_method == "lastYear":
                lastYear = sorted(indices[indices_trVal].year.unique())[-1]
                idices_train = np.flatnonzero(indices[indices_trVal].year != lastYear)
                idices_valid = np.flatnonzero(indices[indices_trVal].year == lastYear)

            elif self.split_method == "debug":
                remaining_years = sorted(indices[indices_trVal].year.unique())
                # remaining_years.remove(2023)
                remaining_indices = indices[indices_trVal][
                    indices[indices_trVal].year.isin(remaining_years)
                ]
                idices_train, idices_valid = list(
                    KFold(
                        n_splits=self.cfg.val_split_ratio,
                        shuffle=False,
                    ).split(remaining_indices)
                )[-1]
            else:
                raise ValueError("Unkown split method !")

            newIdices_train = indices_trVal[idices_train]
            newIdices_valid = indices_trVal[idices_valid]
            assert len(set(newIdices_train) & set(newIdices_valid)) == 0
            assert len(set(newIdices_train) & set(indices_test)) == 0
            assert len(set(newIdices_valid) & set(indices_test)) == 0
            if not self.split_method == "debug":
                assert len(test_mask) == len(set(idices_valid)) + len(
                    set(newIdices_train)
                ) + len(set(indices_test))

        yield newIdices_train, newIdices_valid, indices_test

    def split_using_Xy(
        self, X: Union[np.ndarray, dict], y: pd.DataFrame
    ) -> Generator[np.ndarray, np.ndarray, np.ndarray]:
        """Drop nan values and get index of each split
        X, y가 같은 길이 가진다는 가정 하에 y의 datetime index가지고 split
        Args:
            X (Union[np.ndarray, dict]): design matrix.
                when 2d, ndarray
                when 3d, dict["X_obs":ndarray, "X_img":list]
            y (pd.Dataframe): label with time information columns.
        """
        if isinstance(X, dict):
            X = X["X_obs"]

        assert len(X) == len(y), "X and y have different length !"

        for period in self.cv_periods:
            test_mask = np.logical_and(period[0] < y.index, y.index <= period[1])
            X_train = X[~test_mask]
            y_train = y[~test_mask]

            indices_test = np.flatnonzero(test_mask)
            trVal_idx = np.flatnonzero(~test_mask)

            if (
                self.cfg.is_step4
                and not self.cfg.is_step4_predictStep
                and not self.cfg.analyze_trainSet
            ):
                idices_train = np.array([0, 1])
                idices_valid = np.array([0, 1])
            else:
                # class없는 regression task에서 그룹설정 하기위한 꼼수
                y_dummy = np.random.randint(0, 4, len(y_train))
                groups = y_train.index.year * 366 + y_train.index.dayofyear

                idices_train, idices_valid = list(
                    self.SGKFold.split(X_train, y_dummy, groups=groups)
                )[0]

                idices_train = trVal_idx[idices_train]
                idices_valid = trVal_idx[idices_valid]

                assert len(set(idices_train) & set(idices_valid)) == 0
                assert len(set(idices_train) & set(indices_test)) == 0
                assert len(set(idices_valid) & set(indices_test)) == 0
                assert len(test_mask) == len(set(idices_valid)) + len(
                    set(idices_train)
                ) + len(set(indices_test))

            yield idices_train, idices_valid, indices_test


def get_Xlag_Xfuture(cfg: OmegaConf, df: pd.DataFrame) -> tuple:
    """index, column변경하기, lagging 변수 추가 등"""

    # assert is_equivalent_time_interval(
    #     df.index, pd.Timedelta(cfg.time_interval)
    # ), "There is missing timepoint. shift method will lead to nonsensical value!"

    idx_original = df.index.copy()

    col_select = get_index_of_matching_substring(cfg.input_features, df.columns)

    # lagging 들어가는게 있고, lagging 안하는게 있고, 아예 빼는게 있고
    df_lag = df.drop(columns=df.columns.drop(df.columns[col_select]))
    df_nolag = df.drop(columns=df.columns[col_select])

    x_lag = pd.concat(
        [
            df_lag.shift(periods=lag, freq=cfg.time_interval).add_suffix(
                f"_lag{lag:02d}"
            )
            for lag in range(cfg.seq_len - 1, -1, -1)
        ],  # 양수 shift는 현재 자료를 미래로 보냄 (미래 입장에서 과거 자료를 가지게 되므로 lagging임)
        axis=1,  # column이 늘어남
    ).loc[idx_original]

    # 미래 자료는 양수에, 낮은 index부터 높은 index가 시간순서에 맞음
    x_future = pd.concat(
        [
            df_lag.shift(periods=-int(pred), freq=cfg.time_interval).add_suffix(
                f"_future{int(pred):02d}"
            )
            for pred in cfg.infer_hour_decoded
        ],
        axis=1,  # column이 늘어남
    )

    if "0" not in cfg.infer_hour_decoded:
        x_future.loc[idx_original[-1]] = np.nan
    # 현재 정보가 없으면, 마지막 인덱스 자료는 따로 처리해야함.
    # 마지막 인덱스 외에도, lagging시간보다 더 길게 결측이 연속되면 새로만들어진 y_dummy
    # 에 자료가 없게된다. 이럴경우는 미리 이런 인덱스 찾아서 예외처리 해도되고,
    # 그냥 나중에 결과적으로 나오는 인덱스를 예외처리해도 됨.
    # 일단 후자로 처리함.
    not_exis_idx = df.index.difference(x_future.index)
    x_future_final = x_future.loc[idx_original.difference(not_exis_idx)]
    for idx in not_exis_idx:
        x_future_final.loc[idx] = np.nan
    x_future_final.sort_index(inplace=True)

    assert (
        x_future_final.index != df.index
    ).sum() == 0, "index processing has some bug !!!"

    x_lag.index.name = "datetime"
    x_future_final.index.name = "datetime"

    # x_lag.columns = get_multiColName_from_sinlgeCol(x_lag.columns)
    assert (
        x_future_final.index != x_lag.index
    ).sum() == 0, "index processing has some bug !!!"

    # no_lag 데이터는 따로 dl model path를 따지 않고, 모든 lagging 시간에 동일하게 넣음
    x_nolag = pd.concat(
        [
            df_nolag.add_suffix(f"_lag{lag:02d}")
            for lag in range(cfg.seq_len - 1, -1, -1)
        ],  # 양수 shift는 현재 자료를 미래로 보냄 (미래 입장에서 과거 자료를 가지게 되므로 lagging임)
        axis=1,  # column이 늘어남
    )

    # x_nolag.columns = get_multiColName_from_sinlgeCol(x_nolag.columns)

    # ML이랑 입력자료 종류 차이를 만들고싶지 않으면 TWH, 예측조위 lagging은 없애야함 !
    x_nolag.drop(columns=list(x_nolag.filter(regex="TWH").columns), inplace=True)
    x_nolag.drop(columns=list(x_nolag.filter(regex="predTide").columns), inplace=True)

    # merge x_lag, x_nolag
    x_lag = pd.concat([x_lag, x_nolag], axis=1)

    # 추후 inverse_scale등 작업 쉽게하려고 column 순서 바로잡기
    new_cols = []
    for i in range(len(df.columns)):
        cols = x_lag.filter(like=df.columns[i]).columns
        cols = sorted(cols, reverse=True)
        new_cols.extend(cols)
    x_lag_columnReordered = x_lag[new_cols]
    assert x_lag.shape == x_lag_columnReordered.shape, "column order has some bug !!!"

    return x_lag_columnReordered, x_future_final


def get_DataFuture(cfg: OmegaConf, df_TWH_tidePred: pd.DataFrame) -> tuple:
    """TWH: Total Water Height
    TWH를 future로 뽑는 코드임. future를 뽑는 코드를 만들어서 get_Xlag_Xfuture
    랑 공유하면 좋을거같음.

    TideRes: TWH - predTide
    """
    infer_hours = [0] + [int(item) for item in cfg.infer_hour_decoded]

    # shift연산 전에 규칙적인 시간간격인지 반드시 check!
    assert is_equivalent_time_interval(
        df_TWH_tidePred.index, pd.Timedelta(cfg.time_interval)
    ), "There is missing timepoint. shift method will lead to nonsensical value!"

    # assert is_equivalent_time_interval(
    #     residual.index, pd.Timedelta(cfg.time_interval)
    # ), "There is missing timepoint. shift method will lead to nonsensical value!"

    idx_original = df_TWH_tidePred.index.copy()
    y_TWH = pd.concat(
        [
            df_TWH_tidePred.TWH.to_frame()
            .shift(periods=-pred, freq=cfg.time_interval)
            .add_suffix(f"_future{pred:02d}")
            for pred in infer_hours
        ],
        axis=1,  # column이 늘어남
    ).loc[idx_original]

    # y_res = pd.concat(
    #     [
    #         residual.shift(periods=-pred, freq=cfg.time_interval).add_suffix(
    #             f"_future{pred:02d}"
    #         )  # 미래의 정보를 현재로
    #         for pred in infer_hours
    #     ],
    #     axis=1,  # column이 늘어남
    # ).loc[idx_original]

    if not is_df_column_sorted_in_timeOrder(cfg, y_TWH, is_future=True):
        y_TWH = y_TWH.iloc[:, ::-1]
    # if not is_df_column_sorted_in_timeOrder(cfg, y_res, is_future=True):
    #     y_res = y_res.iloc[:, ::-1]

    return y_TWH

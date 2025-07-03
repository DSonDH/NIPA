from typing import Tuple, Union, Optional, List, Generator, Dict, Any
import os
import glob
import pandas as pd
import numpy as np
import torch
import joblib

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from omegaconf import OmegaConf
from typing import List, Union
from sklearn.model_selection import StratifiedGroupKFold, KFold
from utils import (
    get_scaler_transformer,
    is_equivalent_time_interval,
)
from scipy.ndimage import zoom

pd.options.mode.copy_on_write = True


def get_images(cfg: OmegaConf) -> pd.DataFrame:
    """get image paths (preprocessed satellite data)"""

    # load preprocessed satellite data
    time_index = pd.date_range(
        start=cfg.experiment_start_date,
        end=cfg.experiment_end_date,
        freq=cfg.time_interval,
        inclusive="left",
    )

    foi = [
        item
        for item in cfg.input_features
        if item not in cfg.input_feature_exclude[cfg.infer_feature]
    ]

    # main csv
    df_merged = pd.DataFrame(index=time_index, columns=foi)

    for feature in foi:
        images = glob.glob(
            f"{cfg.data_path}/{feature}/**/*_SpaceTimeItp.png", recursive=True
        )

        # NPP는 8일 간격이므로 예외
        if feature == "NPP":
            assert len(images) == 230, "image count mismatch with df length !"

            images_npp = [np.nan] * len(df_merged)
            for img_path in images:
                basename = os.path.basename(img_path)
                time_str = basename.split("_")[0]
                time = pd.to_datetime(time_str, format="%Y%m%d")
                idx = df_merged.index.get_loc(time)
                images_npp[idx] = img_path

            images = images_npp
        else:
            assert len(images) == len(
                df_merged
            ), "image count mismatch with df length !"

        df_merged[feature] = images

    return df_merged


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
        df: pd.DataFrame,
        idx_TrValTe: list,
        flag: str = None,
        scaler_from_tr: object = None,
        images_full: np.ndarray = None,
    ):
        """
        idx_TrValTe: index indicating one of train or val or test set
        """
        assert flag is not None, "flag should be set!"

        self.cfg = cfg
        self.trValTe_idx = idx_TrValTe
        self.flag = flag

        if not is_equivalent_time_interval(df.index, pd.Timedelta(cfg.time_interval)):
            df = df.asfreq(pd.Timedelta(cfg.time_interval))

        self.df = df

        # extract df, images by trValTe_idx
        self.df = self.df.iloc[self.trValTe_idx]
        self.images_full = images_full[self.trValTe_idx, ...]
        self.target_idx = self.df.columns.get_loc(self.cfg.infer_feature)

        # !!!!! npp가 섞이면, 8일 간격으로 해야함
        # 인덱스도 8일 간격으로 연속된게 연속의 기준임.!!!!!
        if cfg.infer_feature == "NPP":
            mask_npp = [isinstance(v, str) for v in self.df.NPP.values]
            self.df = self.df[mask_npp]
            self.images_full = self.images_full[mask_npp, ...]

        # get class weight only from training set
        if self.flag == "train":
            self.class_weight = self.__calc_class_weight(self.df)
        else:
            self.class_weight = None

        if self.flag == "train":
            self.__set_scaler()
        else:
            if scaler_from_tr is not None:
                self.scaler = scaler_from_tr
            else:
                raise ValueError("scaler_from_tr should be set!")

        self.__apply_scaler()

        # # TODO image transformer 로직 설정
        # # 그러나, 물리적으로 말이 되는 범위로 다시 설정하기
        # if flag == "train":
        #     self.transform = transforms.Compose(
        #         [
        #             # 어차피 지역 fix되었으니, 과작합되는게 좋을지도 .. ?
        #             # transforms.RandomHorizontalFlip(
        #             #     cfg.options_dataloader_img.hflip_proba
        #             # ),
        #             # transforms.RandomRotation(
        #             #     cfg.options_dataloader_img.random_rotate_angle
        #             # ),
        #             transforms.ToTensor(),  # Tensor로 바꾸고 (0~1로 normalize)
        #         ]
        #     )
        # else:
        #     self.transform = transforms.Compose(
        #         [
        #             transforms.ToTensor(),  # Tensor로 바꾸고 (0~1로 normalize)
        #         ]
        #     )

        # nan mask 기록 및 nan을 0으로 대체
        self.nan_mask = np.isnan(self.images_full)
        self.images_full = np.nan_to_num(self.images_full, nan=0.0)

    def __calc_class_weight(self, df: pd.DataFrame):
        """get class weight using ???"""
        class_weight = 1  # FIXME write your own code here
        return class_weight

    def get_class_weight(self) -> np.ndarray:
        return self.class_weight

    def __set_scaler(self):
        """get scaler using df_train"""
        assert self.flag == "train", "scaler should be set only in train flag!"

        img_dim = self.cfg.options_dataloader_img.resize_len
        if os.path.exists(
            f"./data/{self.cfg.site}_Target_{self.cfg.infer_feature}_{self.cfg.scaler_type}Scaler_{img_dim}x{img_dim}.pkl"
        ):
            scaler = joblib.load(
                f"./data/{self.cfg.site}_Target_{self.cfg.infer_feature}_{self.cfg.scaler_type}Scaler_{img_dim}x{img_dim}.pkl"
            )
            self.scaler = scaler
        else:
            scaler = get_scaler_transformer(self.cfg.scaler_type)

            # nan있어도 scaler적용됨
            target = np.transpose(self.images_full, (0, 2, 3, 1))  # 값복사
            target = target.reshape(-1, target.shape[-1])

            scaler.fit(target)

            joblib.dump(
                scaler,
                f"./data/{self.cfg.site}_Target_{self.cfg.infer_feature}_{self.cfg.scaler_type}Scaler_{img_dim}x{img_dim}.pkl",
            )

            self.scaler = scaler

    def __apply_scaler(self):
        """apply scaler to the df of matching flag"""
        tmp = np.transpose(self.images_full, (0, 2, 3, 1))  # 값복사
        tmp = tmp.reshape(-1, tmp.shape[-1])

        tmp = self.scaler.transform(tmp)

        reshaped = tmp.reshape(
            self.images_full.shape[0],
            self.images_full.shape[2],
            self.images_full.shape[3],
            -1,
        )
        self.images_full = np.transpose(reshaped, (0, 3, 1, 2))

    # def __getitems__(self, idices):  # 이 함수는 indices 한번에 받는 함수임.

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.cfg.seq_len - 1  # seq_len에 현재 포함이므로
        # index 뽑힐때 seq_len반영 안되서 뽑히니까 여기서 더하는거 맞음

        r_begin = s_end
        if self.cfg.infer_feature == "NPP":
            # FIXME 이미 8일 간격으로 되어있으므로, 실제간격이 아니라 index로 찾아야함.
            r_end = [r_begin + i + 1 for i in range(len(self.cfg.infer_time_decoded))]
        else:
            r_end = [r_begin + int(i) for i in self.cfg.infer_time_decoded]

        x = self.images_full[s_begin : s_end + 1]
        y = self.images_full[r_end, self.target_idx]

        # self.transform(x) # TODO image transform 함수 만들면 여기서 적용해야함

        x = torch.tensor(x, dtype=torch.float32)
        y = torch.tensor(y, dtype=torch.float32)

        # seq_x_mark = self.data_stamp[s_begin:s_end]
        # seq_y_mark = self.data_stamp[r_begin:r_end]

        accessory = {}

        return x, y, accessory, index

    def __len__(self):
        # 애초에 인덱스 뽑히는 범위를 꼬다리 안걸리게 설정하면 __getitem__에서
        # 처리할 수고가 덜어짐
        return (
            len(self.images_full)
            - self.cfg.seq_len
            - int(self.cfg.infer_time_decoded[-1])
            + 1
        )

    def inverse_transform(
        self, data: torch.Tensor, idx_instance: int, idx_scaler: int
    ) -> np.ndarray:
        """
        apply inverse scaler
        """
        if isinstance(data, torch.Tensor):
            data = data.cpu().detach().numpy()
        elif isinstance(data, np.ndarray) or isinstance(data, pd.DataFrame):
            pass
        else:
            raise ValueError("data should be torch.Tensor or np.ndarray!")

        # inverse scaler
        mean = self.scaler.mean_[idx_scaler]
        std = self.scaler.scale_[idx_scaler]

        data_recovered = data * std + mean

        return data_recovered

    def re_zoom(self, data: torch.Tensor) -> np.ndarray:
        """
        apply rezoom
        생략: nan recovery

        # TODO FIXME Nan 처리 시 발생하는 이슈들
        !!! 현업화에서는 미래 chla에 대한 정답이 없으니깐 nan처리를 할수가 없음
        그렇다면, 현재(lag00)을 기준으로 nan처리를 해 ?
        그렇다면 현재가 구름 잔뜩 껴서 nan이 많으면 예측도 쓰레기가 되버림
        아예 nan처리 안하는게 오히려 적절해보임
        """

        width = self.cfg.options_dataloader_img.original_width
        height = self.cfg.options_dataloader_img.original_height
        zoom_factors = (height / data.shape[2], width / data.shape[3])

        if self.cfg.infer_feature == "chla":
            data_reZoomed = np.zeros(
                (data.shape[0], 3, height, width), dtype=np.float32
            )
            for i in range(data.shape[0]):
                resized_1d = zoom(data[i, 0, ...], zoom_factors, order=1)
                resized_3d = zoom(data[i, 1, ...], zoom_factors, order=1)
                resized_5d = zoom(data[i, 2, ...], zoom_factors, order=1)

                data_reZoomed[i, 0, ...] = resized_1d
                data_reZoomed[i, 1, ...] = resized_3d
                data_reZoomed[i, 2, ...] = resized_5d

        elif self.cfg.infer_feature == "NPP":
            data_reZoomed = np.zeros(
                (data.shape[0], len(self.cfg.infer_time_decoded), height, width),
                dtype=np.float32,
            )
            for i in range(data.shape[0]):
                resized_8d = zoom(data[i, 0, ...], zoom_factors, order=1)
                resized_16d = zoom(data[i, 1, ...], zoom_factors, order=1)
                resized_24d = zoom(data[i, 2, ...], zoom_factors, order=1)
                resized_32d = zoom(data[i, 3, ...], zoom_factors, order=1)

                data_reZoomed[i, 0, ...] = resized_8d
                data_reZoomed[i, 1, ...] = resized_16d
                data_reZoomed[i, 2, ...] = resized_24d
                data_reZoomed[i, 3, ...] = resized_32d

        return data_reZoomed


def data_provider(
    cfg: OmegaConf,
    data_df: pd.DataFrame,
    idx_TrValTe: list,
    flag: str = None,
    scaler_from_tr: object = None,
    images_full: np.ndarray = None,
):
    """input: cfg, data_df, train_idx, valid_idx, test_idx
    -> return dataset, data_loader"""
    assert flag is not None, "flag should be set! [train, val, test, pred]"

    if flag == "train":
        data_set = Dataset_NIPA(
            cfg, data_df, idx_TrValTe, flag, images_full=images_full
        )
        if cfg.give_weight_by.weight_style != "noWeight":
            assert isinstance(
                WeightedRandomSampler, int
            ), "WeightedRandomSampler should not be int!"
            weight_for_sampler = data_set.get_class_weight()
            sampler = WeightedRandomSampler(
                weight_for_sampler, len(weight_for_sampler), replacement=True
            )
        else:
            sampler = None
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
            cfg,
            data_df,
            idx_TrValTe,
            flag,
            scaler_from_tr=scaler_from_tr,
            images_full=images_full,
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
            cfg,
            data_df,
            idx_TrValTe,
            flag,
            scaler_from_tr=scaler_from_tr,
            images_full=images_full,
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

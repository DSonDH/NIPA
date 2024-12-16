import numpy as np
import pandas as pd
from typing import Union, Tuple
from omegaconf import OmegaConf
from sklearn.metrics import (
    r2_score,
    f1_score,
    accuracy_score,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)


def calculate_correlation(obs: np.ndarray, infer: np.ndarray) -> float:
    """calculate Pearson Correlation Coefficient"""

    def calc_an_intance(obs: np.ndarray, infer: np.ndarray) -> float:
        """this actual correlation calculating function takes 1d data and returns a scalar
        아래 assert문 :
            서로 다른 특성에 대해서 한번에 corr 계산하는게 말이 안된다는 뜻임.
            단순 err의 덧셈/평균은 수학적으로 개별 평균의 평균 == 전체 평균 이므로
            간단히 계산하는데, corr 수식상으로는 그렇지 않으므로 따로 떼서 계산함.
            여기서는 공통 특성을 가지는 모든 instance들을 모아서 corr 계산하는 의미.
        """
        assert (
            obs.ndim == 1
        ), "observation shape should be 1d array for correlation calculation"
        assert (
            infer.ndim == 1
        ), "inference shape should be 1d array for correlation calculation"

        std_infer = infer.std()
        std_obs = obs.std()

        # prevent zero division and allocate dummy score
        if (std_obs == 0) or (std_infer * std_obs == 0):
            return np.float64(1)

        mean_infer = infer.mean()
        mean_obs = obs.mean()
        corr = ((infer - mean_infer) * (obs - mean_obs)).mean() / (std_infer * std_obs)

        return corr

    # 각 time point, output(feauture)별로는 값이 다른게 정상임.
    # 값이 다른게 정상인 아이들로 correlation 계산해서 선형에 가깝게 나왔냐 아니냐를 보는게 말이 안됨.
    # 따라서 각각의 time-step, output별로 각각 모든 instance들을 모아서 corr계산후
    # 이들을 모두 더함.
    if obs.ndim == 1:
        return calc_an_intance(obs, infer)

    elif obs.ndim == 2:
        corrs = np.zeros(obs.shape[1])
        for i in range(obs.shape[1]):
            corrs[i] = calc_an_intance(obs[:, i], infer[:, i])
        return corrs.mean()

    elif obs.ndim == 3:
        corrs = np.zeros(obs.shape[1] * obs.shape[2])

        count = 0
        for i in range(obs.shape[1]):
            for j in range(obs.shape[2]):
                corrs[count] = calc_an_intance(obs[:, i, j], infer[:, i, j])
                count += 1
        return corrs.mean()
    else:
        raise ValueError


def calculate_TWH_improvement_percentage(
    tideResidual: np.ndarray, infer: np.ndarray
) -> float:
    rmse1 = np.sqrt(np.mean((tideResidual) ** 2))
    rmse2 = np.sqrt(np.mean((tideResidual - infer) ** 2))
    if rmse1 == 0.0:  # prevent zero division
        return 0.0
    return (rmse1 - rmse2) / rmse1 * 100


def calculate_metrics_regression(
    gt: np.ndarray = None,
    infer: np.ndarray = None,
    is_selfsupervised: bool = False,
    calc_for_each24h: bool = False,
    rgrs_decimal_limit: int = 3,
    infer2: np.ndarray = None,
) -> dict:
    """true, infer로 성능 계산
    https://sequence-data.tistory.com/5
    # CAUTION !!
    NaN 처리하지 않음. sklearn함수에서 에러 뱉을 수 있음.!
    Args:
        true : np.ndarray (N x M)
        infer : np.ndarray (N x M)

    Return:
        A dictionary containing; mae, mse, rmse, corr

    test case 1d TS forecasting
        obs = np.array([1., 1., 1., 1.])
        infer = np.array([1.1, 1.1, 1.1, 1.1])

    test case 1d TS forecasting2
        obs = np.array([0, 0, 1., 2.1, 2.1])
        infer = np.array([1, 1, 0.5, 2.1, 2.1])

    test case 2d TS forecasting
        obs = np.array([[0, 0, 1, 1], [0, 0, 2.1, 2.1]])
        infer = np.array([[0, 0, 1, 1], [1, 1, 1.1, 1.1]])

    test case 2d multi-output regression
        obs = np.array([[0, 1, 2, 3], [0, 0, 0., 0.]])
        infer = np.array([[0, 1., 2, 3], [1, 1, 1.1, 1.1]])

    test case 3d multi-output TSforecasting
        obs = np.array([[[0, 1, 2, 3], [0, 0, 0., 0.]], [[0, 1, 2, 3], [0, 0, 0., 0.]]])
        infer = np.array([[[0, 1., 2, 3], [1, 1, 1.1, 1.1]], [[0, 1, 2, 3], [1., 1., 1., 1.]]])
    """
    assert (
        len(gt) > 0 and len(infer) > 0
    ), "Error of metric_all(): true or infer length is zero"

    assert len(gt) == len(infer), "obs, infer length do not same !"

    if type(gt) != np.ndarray:
        gt = np.array(gt).squeeze()
    if type(infer) != np.ndarray:
        infer = np.array(infer).squeeze()

    if infer.ndim > 1:
        infer = infer.squeeze()
    if gt.ndim > 1:
        gt = gt.squeeze()

    if calc_for_each24h:
        assert (
            gt.shape[1] % 24 == 0 and infer.shape[1] % 24 == 0
        ), "24h로 나누어 떨어지지 않음"

    # TODO 아래 key값들을 cfg에 metrics에 넣어서 merge_all_cv에서도 처리되도록 해야함
    result_dict = dict(
        mae=np.mean(np.abs(infer - gt)),
        mse=np.mean((infer - gt) ** 2),
        # 주의 : 1차원 인데 squeeze안되서 ** 2 하면 element-wise가 아니라,
        # N x 1 * 1 X N = N x N 으로 결과 나와버림 !!
        rmse=np.sqrt(np.mean((infer - gt) ** 2)),
        # rmse는 개별로 루트 씌우는게 아님.
        # 주의 : 1차원 인데 squeeze안되서 ** 2 하면 element-wise가 아니라,
        # N x 1 * 1 X N = N x N 으로 결과 나와버림 !!
    )
    if not is_selfsupervised:
        result_dict[f"rmse_astro"] = np.sqrt(np.mean((gt) ** 2))
        result_dict["TWH_improvement_percentage"] = (
            calculate_TWH_improvement_percentage(tideResidual=gt, infer=infer)
        )
        result_dict["corr"] = calculate_correlation(gt, infer)
        result_dict["r2"] = r2_score(y_true=gt, y_pred=infer)

    if calc_for_each24h and gt.shape[1] > 24:  # 24h 단위로 계산
        for i in range(gt.shape[1] // 24):
            _gt = gt[:, i * 24 : (i + 1) * 24]
            _infer = infer[:, i * 24 : (i + 1) * 24]
            hour = (i + 1) * 24

            result_dict[f"mae_{hour}h"] = np.mean(np.abs(_infer - _gt))
            result_dict[f"mse_{hour}h"] = np.mean((_infer - _gt) ** 2)
            result_dict[f"rmse_{hour}h"] = np.sqrt(np.mean((_infer - _gt) ** 2))
            result_dict[f"corr_{hour}h"] = calculate_correlation(_gt, _infer)
            result_dict[f"rmse_astro_{hour}h"] = np.sqrt(np.mean((_gt) ** 2))
            result_dict[f"TWH_improvement_percentage_{hour}h"] = (
                calculate_TWH_improvement_percentage(tideResidual=_gt, infer=_infer)
            )
            result_dict[f"r2_{hour}h"] = r2_score(y_true=_gt, y_pred=_infer)

    # if infer2 is not None:
    #     assert False, "write your elegant code here!"
    #     # TODO: 시계열 3종류 (gt, model_infer, model2_infer로 relative error계산하는 옵션 추가하기)
    for k, v in result_dict.items():
        result_dict[k] = np.round(v, rgrs_decimal_limit)

    return result_dict


def _append_each_scores(scores: Union[dict, None], new_scores: dict) -> dict:
    """모든 성능과 confusion matrix 성분값 append"""
    assert new_scores is not None, "None dictionary cannot be updated!"

    if scores is None:
        for k, v in new_scores.items():
            new_scores[k] = [v]
        return new_scores

    for k, v in new_scores.items():
        scores[k].append(v)

    return scores


def calculate_metrics_classification(
    obs: pd.Series = None, infer: np.ndarray = None, num_class: int = 2
):
    """calculate classification metric
    각각의 time-step, output별로 각각 모든 instance들을 모아서 성능계산후
    # 이들을 모두 더함.

    # CAUTION !!!
    1. input obs, infer는 모두 round된 결과만 받음.
        (확률이 아닌, 라벨을 받음, float아닌 integer)
        함수 안에서 round, argmax 처리 안함 !
        assert obs.dtype() is np.int64 해서 제한 하기에는 ...
        np.float64나 다른 dtype으로 라벨 되어있는것도 허용하고 싶음.
        다만 확률을 가져다 쓰는거는 user가 알아서 피해야함.

    2. zero_division=1.로 설정함.
        즉 infer, gt 전부 0이면 f1-score는 100%인것임.
        다르게 설정해야되면 코드 바꿔야 함.

    3. class성분이 적어서 confusion matrix 일부 성분만 나와도 억지로 성분 채우도록 함.
    """

    assert obs is not None, "give observation (ground truth) data"
    assert infer is not None, "give inference data"
    assert len(obs) == len(infer), "obs, infer length do not same !"

    scores = None

    if obs.ndim == 1:  # batchSize
        scores = _calc_clasf_an_column(
            obs,
            infer,
            num_class=num_class,
        )

    elif obs.ndim == 2:  # batchSize x pred_hours (or num_features)
        for i in range(obs.shape[1]):
            scores = _append_each_scores(
                scores,
                _calc_clasf_an_column(obs[:, i], infer[:, i], num_class=num_class),
            )

    elif obs.ndim == 3:  # batchSize x pred_hours x num_features
        for i in range(obs.shape[1]):
            for j in range(obs.shape[2]):
                scores = _append_each_scores(
                    scores,
                    _calc_clasf_an_column(
                        obs[:, i, j],
                        infer[:, i, j],
                        num_class=num_class,
                    ),
                )
    else:
        raise ValueError

    # 평균낸 값도 기록
    scores_avg = {f"{k}-avg": np.mean(v) for k, v in scores.items()}
    scores.update(scores_avg)
    return scores


def _calc_clasf_an_column(
    obs: pd.Series = None, infer: np.ndarray = None, num_class: int = 2
) -> dict:
    """calculate classification scores
    # CAUTION !!!
    0. obs, infer 모두 1d 벡터만 받음.

    1. input obs, infer는 모두 round된 결과만 받음.
        (확률이 아닌, 라벨을 받음, float아닌 integer)
        함수 안에서 round, argmax 처리 안함 !
        assert obs.dtype() is np.int64 해서 제한 하기에는 ...
        np.float64나 다른 dtype으로 라벨 되어있는것도 허용하고 싶음.
        다만 확률을 가져다 쓰는거는 user가 알아서 피해야함.

    2. zero_division은 infer, gt모두 0만 있으면 1.0, 나머지는 0.임.
        즉 infer, gt 전부 0이면 f1-score는 100%인것임.
        gt는 0먄 있는데 1이나 2를 infer해버리면 POD처리 곤란한데, 0%로 처리
        infer는 0만 있는데 실제 1이나 2가 있으면 PAG 처리 곤란한데, 0%로 처리

    3. class성분이 적어서 confusion matrix 일부 성분만 나와도 억지로 성분 채우도록 함.
        confusion matrix row는 obs, column은 infer로 정한다.
    """
    assert obs.ndim == 1, "This function only accepts one dimesion obs"
    assert infer.ndim == 1, "This function only accepts one dimesion obs"

    real_classes = set(np.unique(obs)) | set(np.unique(infer))

    if len(real_classes) == 1 and list(real_classes)[0] == 0:
        zero_division = 1.0
    else:
        zero_division = 0.0

    # actually, using average="macro" in binary classification is not an ordinary way.
    metrics = dict(
        ACC=accuracy_score(y_true=obs, y_pred=infer),
        CSI_macro=jaccard_score(
            y_true=obs, y_pred=infer, average="macro", zero_division=zero_division
        ),
        PAG_macro=precision_score(
            y_true=obs, y_pred=infer, average="macro", zero_division=zero_division
        ),
        POD_macro=recall_score(
            y_true=obs, y_pred=infer, average="macro", zero_division=zero_division
        ),
        F1_macro=f1_score(
            y_true=obs, y_pred=infer, average="macro", zero_division=zero_division
        ),
    )
    if num_class <= 2:
        _metrics = dict(
            CSI=jaccard_score(
                y_true=obs, y_pred=infer, average="binary", zero_division=zero_division
            ),
            PAG=precision_score(
                y_true=obs, y_pred=infer, average="binary", zero_division=zero_division
            ),
            POD=recall_score(
                y_true=obs, y_pred=infer, average="binary", zero_division=zero_division
            ),
            F1=f1_score(
                y_true=obs, y_pred=infer, average="binary", zero_division=zero_division
            ),
        )
    else:
        _metrics = dict(
            CSI_micro=jaccard_score(
                y_true=obs, y_pred=infer, average="micro", zero_division=zero_division
            ),
            PAG_micro=precision_score(
                y_true=obs, y_pred=infer, average="micro", zero_division=zero_division
            ),
            POD_micro=recall_score(
                y_true=obs, y_pred=infer, average="micro", zero_division=zero_division
            ),
            F1_micro=f1_score(
                y_true=obs, y_pred=infer, average="micro", zero_division=zero_division
            ),
        )
    metrics.update(_metrics)

    # confusion matrix 추가
    # confusion_matrix함수 안쓰고 직접 cm작성하는게 모든 경우 대처하며 심플하고 빠름
    # row : obs, column : infer
    _cm = np.zeros([num_class, num_class])
    for i in range(len(obs)):
        _cm[int(obs[i]), infer[i]] += 1

    cm = _cm.flatten()
    # cm1, cm2, cm3, cm4, cm5, cm6, cm7, cm8, cm9 = cm
    # row1(col1, col2, col3), row2, row3 순서

    # KxK class 모두 반영!
    metrics.update({f"cm{i + 1}": cm[i] for i in range(len(cm))})

    return metrics


def record_obs_infer_allCV(
    cfg: OmegaConf,
    yTe_or_None: Union[pd.Series, pd.DataFrame, None],
    test_infer_outputs: np.ndarray,
    obs_infer_allCV: pd.DataFrame,
    cv_idx: int,
) -> Tuple[pd.DataFrame, list, list]:
    """k-fold cv evaluation cv별 성능 기록 함수. 성능, obs-infer pair 기록
    debug 정보 station_{infer_hour}H_cv{cv_idx}" 이름 뒤에 기록함
    """
    # y_te이 None일때 코딩
    if yTe_or_None is None:
        obs_infer = pd.DataFrame(test_infer_outputs, columns=[f"infer_CV{cv_idx}"])
        obs_infer_allCV = pd.concat([obs_infer_allCV, obs_infer], axis=1)
        return obs_infer_allCV

    # 실제 정답, 예측 라벨 기록
    for i in range(yTe_or_None.shape[1]):
        column_name = yTe_or_None.columns[i]
        obs_infer = (
            yTe_or_None[column_name]
            .copy()
            .to_frame(name=column_name + f"_obs_CV{cv_idx}")
        )
        # record inference result
        obs_infer.loc[yTe_or_None.index, f"{column_name}_infer_CV{cv_idx}"] = (
            test_infer_outputs[:, i]
        )
        obs_infer.index = obs_infer_allCV.index
        obs_infer_allCV = pd.concat([obs_infer_allCV, obs_infer], axis=1)

    assert len(obs_infer_allCV.columns) == 2 * len(yTe_or_None.columns) * (
        cv_idx
    ), "obs, infer # column do not match!"

    return obs_infer_allCV


def merge_scores_allCV(
    cfg: OmegaConf, metric_names: list, scores_3cv_list: list
) -> dict:
    """k-fold cv evaluation 마무리 함수. 모든 cv별 성능 합침
    각 성분별 python int, float로 궂이 바꾸는 이유는 python 고유 데이터 타입이
    아니면, OmegaConf.save에서 AttributeError뱉기 때문임.
    """
    scores_dict = {}
    for metric in metric_names:
        values = [scores_3cv_list[i][metric] for i in range(len(cfg.cv_periods))]

        if "cm" in metric:  # integer values
            scores_dict[metric] = int(sum(values))

        elif metric in cfg.metrics["rgrs"]:
            scores_dict[metric] = float(
                np.mean(values).round(cfg.metrics.rgrs_decimal_limit)
            )  # hard coding 하긴 함...

        else:
            scores_dict[metric] = float(
                np.mean(values).round(cfg.metrics.clsf_decimal_limit)
            )  # hard coding 하긴 함...

    return scores_dict


def is_improved_score(
    direction: str = "maximize", before: float = None, after: float = None
) -> bool:
    assert (before is not None) and (after is not None)

    return (direction == "maximize" and after > before) or (
        (direction == "minimize" and after < before)
    )

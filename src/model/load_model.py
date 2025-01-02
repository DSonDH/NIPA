# import lightgbm
# import xgboost as xgb

from omegaconf import OmegaConf
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# from utils_ml import (
#     MyMultiOutputRegressor,
#     MyIterativeML,
#     MyRegressorChain,
#     MyClassifierChain,
# )
from model import (
    PatchTST,
    dnn,
    lstm,
    multimodal_fusion,
    ImageNetwork_using_torch_vision_backbone,
    # Xception,
    DeformTime,
    LightTS,
    TiDE,
    FITS,
)
from utils import DotDict
from copy import deepcopy


def get_estimator(cfg: OmegaConf, _model_params: dict = None) -> object:
    """
    !!!!! 각 알고리즘의 document를 잘 읽어보고 (특히 class imbalance 부분의 옵션)
    weight 조절하는 argument를 잘 주어야지 예상치 못한 버그를 예방할 수 있음.
    """
    model_params = deepcopy(_model_params)

    if model_params is None:
        model_params = {}

    # if cfg.model_name == "rf":
    #     if cfg.is_regressor:
    #         ...
    #     else:
    #         return lightgbm.LGBMClassifier(
    #             #  gbdt, traditional Gradient Boosting Decision Tree.
    #             #  dart, Dropouts meet Multiple Additive Regression Trees.
    #             #  goss, Gradient-based One-Side Sampling.
    #             #  rf, Random Forest.
    #             # is_unbalance = True,
    #             # scale_pos_weight = weight,
    #             **model_params,
    #         )

    # elif cfg.model_name == "lgb":
    #     if cfg.is_regressor:
    #         return lightgbm.LGBMRegressor(
    #             # is_unbalance = True,
    #             # scale_pos_weight = weight,
    #             **model_params
    #         )
    #     else:
    #         return lightgbm.LGBMClassifier(
    #             # is_unbalance = True,
    #             # scale_pos_weight = weight,
    #             **model_params
    #         )

    # elif cfg.model_name == "cb":
    #     return catboost.CatBoostClassifier(
    #         # class_weights = [1, weight],
    #         **model_params,
    #     )

    # elif cfg.model_name == "xgb":
    #     if cfg.is_regressor:
    #         return xgb.XGBRegressor(
    #             # scale_pos_weight = weight,
    #             **model_params,
    #         )
    #     else:
    #         return xgb.XGBClassifier(
    #             # scale_pos_weight = weight,
    #             **model_params,
    #         )

    if cfg.model_name == "dnn":
        if cfg.is_regressor:
            assert False, "Write your elegant code here!"
        else:
            return dnn.DNN_Model(model_params)

    elif cfg.model_name == "vision_backbone":
        if cfg.is_regressor:
            assert False, "Write your elegant code here!"
        else:
            return ImageNetwork_using_torch_vision_backbone.ImageNetwork(
                model_params, is_multimodal=False
            )

    elif cfg.model_name == "lstm":
        model_params.update({"pred_len": cfg.pred_len})
        model_params.update({"seq_len": cfg.seq_len})
        return lstm.LSTM(DotDict(model_params))

    elif cfg.model_name == "multimodal":
        if cfg.is_regressor:
            assert False, "Write your elegant code here!"
        else:
            param_lstm = model_params.copy()
            param_lstm.pop("fusion")
            param_lstm.pop("image")
            param_lstm.update({**param_lstm["time_series"]})
            param_lstm = DotDict(param_lstm)

            param_img = model_params.copy()
            param_img.pop("fusion")
            param_img.pop("time_series")
            param_img.update({**param_img["image"]})
            param_img = DotDict(param_img)

            lstm_model = lstm.LSTM(param_lstm, is_multimodal=True)
            image_backbone_model = (
                ImageNetwork_using_torch_vision_backbone.ImageNetwork(
                    param_img, is_multimodal=True
                )
            )
            return multimodal_fusion.Fusion(
                model_params, lstm_model, image_backbone_model
            )

    elif cfg.model_name == "PatchTST":
        assert cfg.is_regressor, "This model is only for regression task!"
        model_params.update({"pred_len": cfg.pred_len})
        model_params.update({"seq_len": cfg.seq_len})
        if (
            hasattr(model_params, "is_selfsupervised")
            and model_params["is_selfsupervised"]
        ):  # TODO 왜 이 함수 안에서 만들었지 ?
            model_params.update({"mask_ratio": cfg.mask_ratio})
            # x에서 얼마만큼 masking해서 y를 만들지 비율
        return PatchTST.Model(DotDict(model_params))

    elif cfg.model_name == "DeformTime":
        assert cfg.is_regressor, "This model is only for regression task!"
        model_params.update({"pred_len": cfg.pred_len})
        model_params.update({"seq_len": cfg.seq_len})
        return DeformTime.Model(DotDict(model_params))

    elif cfg.model_name == "LightTS":
        assert cfg.is_regressor, "This model is only for regression task!"
        model_params.update({"pred_len": cfg.pred_len})
        model_params.update({"seq_len": cfg.seq_len})

        return LightTS.Model(DotDict(model_params))

    elif cfg.model_name == "TiDE":
        assert cfg.is_regressor, "This model is only for regression task!"
        model_params.update({"pred_len": cfg.pred_len})
        model_params.update({"seq_len": cfg.seq_len})

        return TiDE.Model(DotDict(model_params))

    elif cfg.model_name == "FITS":
        assert cfg.is_regressor, "This model is only for regression task!"
        model_params.update({"pred_len": cfg.pred_len})
        model_params.update({"seq_len": cfg.seq_len})

        return FITS.Model(DotDict(model_params))

    else:
        assert 0, "Error in model.load_model.py: no such model name !"


# # load scikit-learn multi-output model
# def load_multioutput_ML(model_name: str, params: dict):
#     base_model = get_estimator(model_name, params)
#     # assert params["num_outputs"] > 1, "single output model should call get_estimator()!"

#     return MyMultiOutputRegressor(base_model)

#     # if "rgrs" in model_name:
#     #     return MultiOutputRegressor(base_model)
#     # else:
#     #     return MultiOutputClassifier(base_model)


# def load_chain_ML(model_name: str, params: dict):
#     base_model = get_estimator(model_name, params)

#     if params["is_regressor"]:
#         return MyRegressorChain(base_model)
#     else:
#         return MyClassifierChain(base_model)


# def load_iterative_ML(model_name: str, params: dict):
#     base_model = get_estimator(model_name, params)

#     return MyIterativeML(base_model)


# # load scikit-learn pipeline
# def load_pipe(model_name: str, params: dict):
#     base_model = get_estimator(model_name, params)

#     pipe = make_pipeline(
#         StandardScaler(),
#         base_model,
#     )

#     return pipe

from omegaconf import OmegaConf
from model import (
    dnn,
    # lstm,
    multimodal_fusion,
    ImageNetwork_using_torch_vision_backbone,
    MogaNet,
    PredFormer,
)
from utils import DotDict
from copy import deepcopy


def get_estimator(
    cfg: OmegaConf, _model_params: dict = None, dataset_tr: object = None
) -> object:
    """
    !!!!! 각 알고리즘의 document를 잘 읽어보고 (특히 class imbalance 부분의 옵션)
    weight 조절하는 argument를 잘 주어야지 예상치 못한 버그를 예방할 수 있음.
    """
    model_params = deepcopy(_model_params)

    if model_params is None:
        model_params = {}

    # TODO FIXME 데이터에 따라서 동적으로 바뀌는 모델 파라미터는 여기서 정의
    # input feature 갯수 따라서 달라짐
    if dataset_tr is not None:
        model_params["enc_in"] = dataset_tr.df.shape[-1]
        model_params["dec_in"] = dataset_tr.df.shape[-1]
        model_params["num_outputs"] = cfg.num_outputs

        model_params["in_shape"] = (
            cfg.infer_time_decoded[-1],
            *dataset_tr.images_full.shape[1:],
        )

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

    elif cfg.model_name == "MogaNet":
        assert cfg.is_regressor, "This model is only for regression task!"
        model_params.update({"pred_len": cfg.pred_len})
        model_params.update({"seq_len": cfg.seq_len})

        return MogaNet.MogaNet(DotDict(model_params))

    elif cfg.model_name == "PredFormer":
        assert cfg.is_regressor, "This model is only for regression task!"
        model_params.update({"pred_len": cfg.pred_len})
        model_params.update({"seq_len": cfg.seq_len})

        assert (
            cfg.options_dataloader_img.resize_len % model_params["patch_size"] == 0
        ), "Image height must be divisible by the patch size."
        assert (
            cfg.options_dataloader_img.resize_len % model_params["patch_size"] == 0
        ), "Image width must be divisible by the patch size."

        return PredFormer.Model(DotDict(model_params))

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

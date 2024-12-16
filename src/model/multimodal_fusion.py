import torch.nn as nn
import torch
import numpy as np

from utils import DotDict

"""
train_dl
val_dl
test_dl

ehr_model = LSTM(
    input_dim=76,
    num_classes=args.num_classes,
    hidden_dim=args.dim,
    dropout=args.dropout,
    layers=args.layers,
).to(device)

cxr_model = CXRModels(args, device).to(device)
model = Fusion(args, ehr_model, cxr_model).to(device)

if args.load_state_ehr is not None:
    load_ehr_pheno(load_state=args.load_state_ehr)
if args.load_state_cxr is not None:
    load_cxr_pheno(load_state=args.load_state_cxr)
if args.load_state is not None:
    load_state()

if "uni_ehr" in args.fusion_type:
    freeze(model.cxr_model)
elif "uni_cxr" in args.fusion_type:
    freeze(model.ehr_model)
elif "late" in args.fusion_type:
    freeze(model)
elif "early" in args.fusion_type:
    freeze(model.cxr_model)
    freeze(model.ehr_model)
elif "lstm" in args.fusion_type:
    # freeze(model.cxr_model)
    # freeze(model.ehr_model)
    pass
"""


class Fusion(nn.Module):
    def __init__(self, hparams: DotDict, lstm: callable, image_network: callable):
        super(Fusion, self).__init__()
        self.hparams = hparams
        self.timeSeries_model = lstm
        self.image_model = image_network

        target_class = self.hparams.num_class

        # lstm 결과는 그대로 fusion 모델에 씀
        timeSeries_hidden_feat_dim = self.timeSeries_model.hidden_feat_dim

        # image feature를 timeSeries feature와 동일한 크기로 맞춤
        # TODO feature 건드리지 않고 바로 단순 합치는 방법도 해볼 순 있음
        self.img_linear_projection = nn.Linear(
            self.image_model.hidden_feat_dim, timeSeries_hidden_feat_dim
        )

        feats_dim = (
            self.timeSeries_model.hidden_feat_dim
            + self.img_linear_projection.out_features
        )

        # for simple concatenating and apply linear output layer
        self.fused_linear_classifier = nn.Sequential(
            nn.Linear(feats_dim, self.hparams.num_class)
        )

        # for merging through lstm and apply linear output layer
        self.lstm_fusion_layer = nn.LSTM(
            feats_dim, timeSeries_hidden_feat_dim, batch_first=True, dropout=0.0
        )
        self.fused_lstm_classifier = nn.Sequential(
            nn.Linear(timeSeries_hidden_feat_dim, target_class)
        )

    def forward(self, x_obs:torch.tensor, x_img:torch.tensor, accessories:dict):
        """feed-forward multimodal network
        pairs : obs, img 모두 존재하는지 instance마다 boolean으로 마킹한 것

        * forward 과정에서 cpu 왔다갔다 하지 않게
            필요한 데이터는 dataloader에서 모두 뽑게 하고,
            forward 내에서는 가능한 gpu내부에서만 놀도록 torch함수 쓰는게 좋다
        * 메모리 줄이려면 double보단 float
        """
        pairs = accessories["pairs"]
        seq_lengths = accessories["seq_lengths"]
        # forward 과정에서 연산되는게 맞는걸까 ... dataloader에서 추출되서 사용만 하는게 더 빠르지 않을까?
        # seq_lengths = [x_obs.shape[1]] * x_obs.shape[0]

        # forward 내부 torch연산으로 만들 수 없다면,
        # dataloader에서 추가로 dicitonary로 반환하도록 코드 여기저기 수정...

        # extract time-series feature
        # batchSize x num_class, batchSize x hidden_feature_length
        timeSeries_preds, timeSeries_feats = self.timeSeries_model(x_obs, seq_lengths)

        # extract image feature
        image_preds, image_feats = self.image_model(x_img)
        img_feature_projected = self.img_linear_projection(image_feats)

        if self.hparams.fusion_type in ["late_fusion"]:
            # simple merge
            feats = torch.cat([timeSeries_feats, img_feature_projected], dim=1)
            fused_preds = self.fused_linear_classifier(feats)

            return nn.Softmax(dim=1)(fused_preds)
            # return {
            #     "output": fused_preds,
            #     "timeSeries_feature": timeSeries_feats,
            #     "image_feature": img_feature_projected,
            # }

        elif self.hparams.fusion_type == "lstm":
            # image feature 없는 부분은 0으로 바꿈(채움)
            img_feature_projected[list(~np.array(pairs))] = 0
            if len(timeSeries_feats.shape) == 1:
                # None 넣는건 해당 dim에 unsqueeze하는것과 같음.
                feats = torch.cat(
                    [
                        timeSeries_feats[None, None, :],
                        img_feature_projected[:, None, :],
                    ],
                    dim=1,
                )
            else:
                feats = torch.cat(
                    [timeSeries_feats[:, None, :], img_feature_projected[:, None, :]],
                    dim=1,
                )

            # 원본 길이가 아닌 1이나 2로 넣네 ... ?
            seq_lengths = np.array([1] * len(seq_lengths))
            seq_lengths[pairs] = 2

            feats = torch.nn.utils.rnn.pack_padded_sequence(
                feats, seq_lengths, batch_first=True, enforce_sorted=False
            )

            _, (hidden_feature, _) = self.lstm_fusion_layer(feats)
            out = hidden_feature.squeeze()
            fused_preds = self.fused_lstm_classifier(out)
            
            return nn.Softmax(dim=1)(fused_preds)
            # return {
            #     "output": fused_preds,
            #     "timeSeries_feature": timeSeries_feats,
            #     "image_feature": img_feature_projected,
            # }

        else:
            assert 0, "unknown multimodal fusion type !"

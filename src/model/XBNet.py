import torch
import numpy as np
import torch.nn as nn
from xgboost import XGBClassifier
from collections import OrderedDict

from utils import DotDict


class Seq(torch.nn.Sequential):
    """
    Seq uses sequential module to implement tree in the forward.
    """

    # 이 클래스에서 개체 __init__ call 안하면, 상속받은 부모 클래스에서 __init__처리됨

    def init_child(self, xgboost, num_layers_boosted, epsilon=0.001):
        """
        :param num_layers_boosted(int,optional): Number of layers to be boosted
            in the neural network.
        :param ep(int,optional): Epsilon for smoothing. Deafult: 0.001
        """
        self.xgboost = xgboost
        self.epsilon = epsilon
        self.boosted_layers = OrderedDict()
        self.num_layers_boosted = num_layers_boosted

    def forward(self, batch_x, label, is_train):
        self.label = label
        layer_output = batch_x  # 아래 for loop에서 계속 덮어씌워질 변수

        for i, module in enumerate(self):
            layer_output = module(layer_output)

            if is_train and i < self.num_layers_boosted:
                feature_importance = self.xgboost.fit(
                    layer_output.cpu().detach().numpy(),  # 원래 layer_output변수가 바뀌진 않음
                    self.label.detach().numpy(),
                ).feature_importances_

                self.boosted_layers[i] = torch.from_numpy(
                    np.array(feature_importance) + self.epsilon
                )
        return layer_output


class XBNETClassifier(torch.nn.Module):
    """
    XBNetClassifier is a model for classification tasks that tries to combine
        tree-based models with
    neural networks to create a robust architecture.
         :param X_values(numpy array): Features on which model has to be trained
         :param y_values(numpy array): Labels of the features i.e target variable
         :param num_layers(int): Number of layers in the neural network
         :param num_layers_boosted(int,optional): Number of layers to be boosted
            in the neural network. Default value: 1
         :param input_through_cmd(Boolean): Use to tell how you provide the inputs
         :param inputs_for_gui(list): Use only for providing inputs through list
            and when input_through_cmd is set to True
    """

    def __init__(
        self,
        hparams: dict,
        num_layers_boosted: int = 1,
        set_bias: bool = True,
    ):
        super(XBNETClassifier, self).__init__()
        self.name = "Classification"
        self.layers = OrderedDict()
        self.boosted_layers = {}
        self.num_layers_boosted = num_layers_boosted
        self.hparams = DotDict(hparams)
        self.num_layers_boosted = self.hparams.num_layers_boosted
        self.set_bias = self.hparams.set_bias

        input_dim = self.hparams.input_dim
        for i, output_dim in enumerate(self.hparams.num_nodes):
            self.layers[str(i)] = nn.Linear(
                input_dim, output_dim, bias=set_bias
            )
            input_dim = output_dim
        self.input_out_dim = self.hparams.num_nodes[0]

        # final output layer
        self.layers[str(i + 1)] = nn.Linear(input_dim, self.hparams.num_class)  # multiclass classification
        self.layers[str(i + 2)] = nn.Softmax(dim=1)

        # Instantiates and trains a XGBRegressor on the first layer of the neural
        # network to set its feature importances as the weights of the layer
        self.feature_importance = self.hparams.feature_importance
        self.FIs = self.feature_importance
        for i in range(1, self.input_out_dim):
            self.FIs = np.column_stack(
                (self.FIs, self.feature_importance)
            )

        self.layers[str(0)].weight = nn.Parameter(
            torch.from_numpy(self.FIs.T)
            )

        # dl모델과 함께 돌 xgb 설정
        # load_model.py 에서 안부르고 여기서 알아서 불러오도록 함
        # 원 논문에서는 xgb튜닝에 큰 관심을 두지 않은듯 함
        hparams_xgb = {
            k: self.hparams.setting_xgb[k]
            for k in self.hparams.setting_xgb.keys()
            if k != "tree_method"
        }  # tree_method=hparams.tree_method 학습중엔 여러모로 불편해질듯?
        self.xgboost = XGBClassifier(**hparams_xgb)
        self.sequential = Seq(self.layers)
        self.sequential.init_child(self.xgboost, self.num_layers_boosted)
        
    def forward(self, x, label, is_train=True):
        x = self.sequential(x, label, is_train)
        return x

    def save(self, path):
        """
        Saves the entire model in the provided path
        :param path(string): Path where model should be saved
        """
        torch.save(self, path)

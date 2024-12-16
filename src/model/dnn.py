import torch
import torch.nn.functional as F

from torch import nn
from utils import DotDict

class DNN_BLOCK(torch.nn.Module):
    def __init__(self, 
                 drop_rate: float, 
                 input_dim: int, 
                 output_dim: int
                 ):
        super(DNN_BLOCK, self).__init__()
        self.linear_1 = nn.Linear(input_dim, output_dim)
        self.bn_1 = nn.BatchNorm1d(output_dim)

        self.linear_2 = nn.Linear(input_dim + output_dim, output_dim)
        self.bn_2 = nn.BatchNorm1d(output_dim)
        self.drop = nn.Dropout(drop_rate)

    def forward(self, x):
        """
        x -> linear -> batchnorm -> relu ->dropout통과한 값을 original_x와 concat
        다시 linear -> batchnorm -> relu ->dropout을 통과
        """
        og = nn.Identity()(x)
        x = self.linear_1(x)
        x = self.bn_1(x)
        x = F.relu(x)
        x = self.drop(x)
        x = torch.cat([og, x], axis=-1)

        x = self.linear_2(x)
        x = self.bn_2(x)
        x = F.relu(x)
        x = self.drop(x)

        return x


class DNN_Model(torch.nn.Module):
    def __init__(self, hparams) -> None:
        super(DNN_Model, self).__init__()

        self.hparams = DotDict(hparams)
        input_dim = self.hparams.input_dim
        module_list = []
        for output_dim in self.hparams.num_nodes:
            module_list.append(DNN_BLOCK(
                self.hparams.drop_rate, input_dim, output_dim
                )
            )
            input_dim = output_dim

        self.head = nn.Linear(input_dim, self.hparams.num_class)  # multiclass classification
        self.out_activation = nn.Softmax(dim=1)
        self.model = nn.Sequential(*module_list, self.head, self.out_activation)

    def forward(self, x):
        out = self.model(x)  # out
        return out

import torch
import torchvision
import torch.nn as nn
from utils import DotDict

# Depthwise Separable Convolution
class SeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.seperable = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=1, padding=1, bias=False),
            nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False),
        )

    def forward(self, x):
        x = self.seperable(x)
        return x


# EnrtyFlow
class EntryFlow(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        self.conv2_residual = nn.Sequential(
            SeparableConv(64, 128),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            SeparableConv(128, 128),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        self.conv2_shortcut = nn.Sequential(
            nn.Conv2d(64, 128, 1, stride=2, padding=0), nn.BatchNorm2d(128)
        )

        self.conv3_residual = nn.Sequential(
            nn.ReLU(),
            SeparableConv(128, 256),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            SeparableConv(256, 256),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        self.conv3_shortcut = nn.Sequential(
            nn.Conv2d(128, 256, 1, stride=2, padding=0), nn.BatchNorm2d(256)
        )

        self.conv4_residual = nn.Sequential(
            nn.ReLU(),
            SeparableConv(256, 728),
            nn.BatchNorm2d(728),
            nn.ReLU(),
            SeparableConv(728, 728),
            nn.BatchNorm2d(728),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        self.conv4_shortcut = nn.Sequential(
            nn.Conv2d(256, 728, 1, stride=2, padding=0), nn.BatchNorm2d(728)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2_residual(x) + self.conv2_shortcut(x)
        x = self.conv3_residual(x) + self.conv3_shortcut(x)
        x = self.conv4_residual(x) + self.conv4_shortcut(x)

        # iteration 2에서 학습 중단했더니, conv하면서 값이 계속 커지고 
        # 분산도 몹시 커지는데 bn이 이를 잡아주질 못하고있었음.
        # train할때는 괜찮았던 mean, std가 validation에서는 부적합하다는 가설을 세우고
        # batch norm이 학습한 mean, var (running_mean, running_var)을 까봄.
        # 그리고 batchnorm공식문서 보니 momentum으로 여러 배치 샘플에 대해서 일반화된
        # mean, var를 배우는걸 볼 수 있었음. 그래서 iteration 10으로 조금 더 학습할 수있게 했음.
        # 너무 적은 샘플에 과적합되서 validation할떄 안좋을 수 있음.

        # x_copy = x
        # for layer in self.conv3_residual:
        #     x_copy = layer(x_copy)
        #     print(layer)
        #     print(
        #         self.conv3_residual[5].running_mean.mean(), 
        #         self.conv3_residual[5].running_mean.std()
        #     )
        #     print(
        #         self.conv3_residual[5].running_var.mean(), 
        #         self.conv3_residual[5].running_var.std(), '\n\n'
        #     )
        
        """ batch normalization이 학습하는 값의 크기가 생각보다 몹시 크다 ...
        그리고 학습 되면서 평균 분산이 다 작아진다 ... ??
        tensor(7.3804, device='cuda:0') tensor(77.7915, device='cuda:0')
        tensor(5786.8398, device='cuda:0') tensor(7908.8496, device='cuda:0') 
        //
        tensor(7.3251, device='cuda:0') tensor(77.8669, device='cuda:0')
        tensor(5736.7412, device='cuda:0') tensor(7845.8008, device='cuda:0') 
        //
        tensor(6.9622, device='cuda:0') tensor(74.0960, device='cuda:0')
        tensor(5288.6006, device='cuda:0') tensor(7247.6387, device='cuda:0') 
        //
        tensor(6.6689, device='cuda:0') tensor(70.9326, device='cuda:0')
        tensor(4786.5161, device='cuda:0') tensor(6550.7729, device='cuda:0') 
        //
        tensor(6.3927, device='cuda:0') tensor(67.9488, device='cuda:0')
        tensor(4318.4395, device='cuda:0') tensor(5905.4604, device='cuda:0') 
        """
        return x


# MiddleFlow
class MiddleFlow(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_residual = nn.Sequential(
            nn.ReLU(),
            SeparableConv(728, 728),
            nn.BatchNorm2d(728),
            nn.ReLU(),
            SeparableConv(728, 728),
            nn.BatchNorm2d(728),
            nn.ReLU(),
            SeparableConv(728, 728),
            nn.BatchNorm2d(728),
        )

        self.conv_shortcut = nn.Sequential()

    def forward(self, x):
        return self.conv_shortcut(x) + self.conv_residual(x)


# ExitFlow
class ExitFlow(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1_residual = nn.Sequential(
            nn.ReLU(),
            SeparableConv(728, 1024),
            nn.BatchNorm2d(1024),
            nn.ReLU(),
            SeparableConv(1024, 1024),
            nn.BatchNorm2d(1024),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        self.conv1_shortcut = nn.Sequential(
            nn.Conv2d(728, 1024, 1, stride=2, padding=0), nn.BatchNorm2d(1024)
        )

        self.conv2 = nn.Sequential(
            SeparableConv(1024, 1536),
            nn.BatchNorm2d(1536),
            nn.ReLU(),
            SeparableConv(1536, 2048),
            nn.BatchNorm2d(2048),
            nn.ReLU(),
        )

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.conv1_residual(x) + self.conv1_shortcut(x)
        x = self.conv2(x)
        x = self.avg_pool(x)
        return x


# Xception
class Xception(nn.Module):
    def __init__(self, hparams, init_weights=True):
        super().__init__()
        self.hparams = DotDict(hparams)
        self.init_weights = init_weights

        self.entry = EntryFlow()
        self.middle = self._make_middle_flow()
        self.exit = ExitFlow()

        self.linear = nn.Linear(2048, self.hparams.num_class)

        # weights initialization
        if self.init_weights:
            self._initialize_weights()

    def _make_middle_flow(self):
        middle = nn.Sequential()
        for i in range(8):
            middle.add_module("middle_block_{}".format(i), MiddleFlow())
        return middle

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.entry(x)
        x = self.middle(x)
        x = self.exit(x)
        x = x.view(x.size(0), -1)
        x = self.linear(x)
        preds = nn.Softmax(dim=1)(x)
        return preds

__all__ = ["PatchTST"]

# Cell
from typing import Callable, Optional
from torch import nn
from torch import Tensor

from src.model.layers.PatchTST_backbone import PatchTST_backbone
from src.model.layers.PatchTST_layers import series_decomp



class Model(nn.Module):
    def __init__(
        self,
        configs,
        max_seq_len: Optional[int] = 1024,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        norm: str = "BatchNorm",
        # attn_dropout: float = 0.0,
        act: str = "gelu",
        key_padding_mask: bool = "auto",
        padding_var: Optional[int] = None,
        attn_mask: Optional[Tensor] = None,
        res_attention: bool = True,
        pre_norm: bool = False,
        store_attn: bool = False,
        pe: str = "zeros",
        learn_pe: bool = True,
        is_selfsupervised: bool = False,
        num_class: int = 0,
        verbose: bool = False,
        abstract_nvars: str = None,
        **kwargs
    ):

        super().__init__()

        # load parameters
        self.c_in = configs.enc_in
        self.context_window = configs.seq_len
        self.target_window = configs.pred_len

        n_layers = configs.e_layers
        n_heads = configs.n_heads
        self.d_model = configs.d_model
        d_ff = configs.d_ff
        dropout = configs.dropout
        head_dropout = configs.head_dropout
        attn_dropout = configs.attn_dropout

        individual = configs.individual

        self.patch_len = configs.patch_len
        stride = configs.stride
        padding_patch = configs.padding_patch

        revin = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last

        decomposition = configs.decomposition
        kernel_size = configs.kernel_size
        abstract_nvars = configs.abstract_nvars
        mask_ratio_or_None = None

        pe = configs.pe

        if configs.is_selfsupervised is not None:
            is_selfsupervised = configs.is_selfsupervised
            mask_ratio_or_None = configs.mask_ratio

        if hasattr(configs, "is_clsfPretrain"):
            self.is_clsfPretrain = configs.is_clsfPretrain
            num_class = configs.num_class
        else:
            self.is_clsfPretrain = False

        fill_missing_modal = configs.fill_missing_modal

        # self.MM_module_intrp = nn.Sequential(
        #     nn.Linear(self.c_in * self.context_window, 2048),
        #     nn.ReLU(),
        #     nn.Linear(2048, 1024),
        #     nn.ReLU(),
        #     nn.Linear(1024, self.c_in * self.context_window),
        #     nn.ReLU(),
        # )
        # self.MM_module_merge = nn.Sequential(
        #     nn.Linear(self.c_in * self.context_window, 2048),
        #     nn.ReLU(),
        #     nn.Linear(2048, 1024),
        #     nn.ReLU(),
        #     nn.Linear(1024, self.c_in * self.context_window),
        #     nn.ReLU(),
        # )

        # model
        self.decomposition = decomposition
        if self.decomposition:
            self.decomp_module = series_decomp(kernel_size)
            self.model_trend = PatchTST_backbone(
                c_in=self.c_in,
                context_window=self.context_window,
                target_window=self.target_window,
                patch_len=self.patch_len,
                stride=stride,
                max_seq_len=max_seq_len,
                n_layers=n_layers,
                d_model=self.d_model,
                n_heads=n_heads,
                d_k=d_k,
                d_v=d_v,
                d_ff=d_ff,
                norm=norm,
                attn_dropout=attn_dropout,
                dropout=dropout,
                act=act,
                key_padding_mask=key_padding_mask,
                padding_var=padding_var,
                attn_mask=attn_mask,
                res_attention=res_attention,
                pre_norm=pre_norm,
                store_attn=store_attn,
                pe=pe,
                learn_pe=learn_pe,
                padding_patch=padding_patch,
                individual=individual,
                revin=revin,
                affine=affine,
                subtract_last=subtract_last,
                verbose=verbose,
                abstract_nvars=abstract_nvars,  # FIXME
                is_selfsupervised=is_selfsupervised,
                is_clsfPretrain=self.is_clsfPretrain,
                num_class=num_class,
                mask_ratio_or_None=mask_ratio_or_None,
                fill_missing_modal=fill_missing_modal,
                **kwargs
            )
            self.model_res = PatchTST_backbone(
                c_in=self.c_in,
                context_window=self.context_window,
                target_window=self.target_window,
                patch_len=self.patch_len,
                stride=stride,
                max_seq_len=max_seq_len,
                n_layers=n_layers,
                d_model=self.d_model,
                n_heads=n_heads,
                d_k=d_k,
                d_v=d_v,
                d_ff=d_ff,
                norm=norm,
                attn_dropout=attn_dropout,
                dropout=dropout,
                act=act,
                key_padding_mask=key_padding_mask,
                padding_var=padding_var,
                attn_mask=attn_mask,
                res_attention=res_attention,
                pre_norm=pre_norm,
                store_attn=store_attn,
                pe=pe,
                learn_pe=learn_pe,
                head_dropout=head_dropout,
                padding_patch=padding_patch,
                individual=individual,
                revin=revin,
                affine=affine,
                subtract_last=subtract_last,
                verbose=verbose,
                abstract_nvars=abstract_nvars,  # FIXME
                is_selfsupervised=is_selfsupervised,
                is_clsfPretrain=self.is_clsfPretrain,
                num_class=num_class,
                mask_ratio_or_None=mask_ratio_or_None,
                fill_missing_modal=fill_missing_modal,
                **kwargs
            )
        else:
            self.model = PatchTST_backbone(
                c_in=self.c_in,
                context_window=self.context_window,
                target_window=self.target_window,
                patch_len=self.patch_len,
                stride=stride,
                max_seq_len=max_seq_len,
                n_layers=n_layers,
                d_model=self.d_model,
                n_heads=n_heads,
                d_k=d_k,
                d_v=d_v,
                d_ff=d_ff,
                norm=norm,
                attn_dropout=attn_dropout,
                dropout=dropout,
                act=act,
                key_padding_mask=key_padding_mask,
                padding_var=padding_var,
                attn_mask=attn_mask,
                res_attention=res_attention,
                pre_norm=pre_norm,
                store_attn=store_attn,
                pe=pe,
                learn_pe=learn_pe,
                head_dropout=head_dropout,
                padding_patch=padding_patch,
                individual=individual,
                revin=revin,
                affine=affine,
                subtract_last=subtract_last,
                verbose=verbose,
                abstract_nvars=abstract_nvars,  # FIXME
                is_selfsupervised=is_selfsupervised,
                is_clsfPretrain=self.is_clsfPretrain,
                num_class=num_class,
                mask_ratio_or_None=mask_ratio_or_None,
                fill_missing_modal=fill_missing_modal,
                **kwargs
            )

    def forward(self, x, accessory: dict = None):  # x: [Batch, Input length, Channel]
        
        # FIXME: 태풍정보 따로떼서 lstm에 넣기 혹은 다른 모델에 넣기
        


        if self.decomposition:
            res_init, trend_init = self.decomp_module(x)
            res_init, trend_init = res_init.permute(0, 2, 1), trend_init.permute(
                0, 2, 1
            )  # x: [Batch, Channel, Input length]
            res = self.model_res(res_init)
            trend = self.model_trend(trend_init)
            x = res + trend
            x = x.permute(0, 2, 1)  # x: [Batch, Input length, Channel]
        else:
            # x: [Batch, Input length, Channel] -> [Batch, Channel, Input length]
            x = x.permute(0, 2, 1)

            # # TODO FIXME 결측보간 3d CNN 추가하는건 같은 filter로 channel, time
            # # 둘 다 보간하는거니깐 상식적이지 않은거 같음. 그냥 flatten해서
            # # dnn으로 처리하고 reshape함

            # # residual for interpolation
            # batch_size, _, _ = x.size()
            # x_side = x.reshape(batch_size, -1)
            # x_side = self.MM_module_intrp(x_side)
            # x_side = x_side.view(batch_size, self.c_in, self.context_window)

            # # merge and abtract inputs
            # x = x + x_side
            # x = x.reshape(batch_size, -1)
            # x = self.MM_module_merge(x)
            # x = x.view(batch_size, self.c_in, self.context_window)
            
            # PatchTST backbone
            x = self.model(x, accessory)

            if (
                self.model.is_selfsupervised
            ):  # model에 이 파라미터 넣은건 batch뽑기위한 트릭이었는듯
                self.y_ssl_oneBatch = self.model.y_ssl_oneBatch

                self.model.y_ssl_oneBatch.shape  # [bs x n_vars x num_patch x patch_len]
                x = x.permute(0, 2, 1, 3)
            elif self.is_clsfPretrain:
                x = nn.Softmax(dim=-1)(x)
            else:
                x = x.permute(0, 2, 1)  # x: [Batch, Input length, Channel]

        return x

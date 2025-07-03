import torch
from torch import nn
from einops import rearrange
from einops.layers.torch import Rearrange
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from model.PredFormer_modules import Attention, PreNorm


class SwiGLU(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.SiLU,
        norm_layer=None,
        bias=True,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)

        self.fc1_g = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.fc1_x = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = (
            norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        )
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    def init_weights(self):
        nn.init.ones_(self.fc1_g.bias)
        nn.init.normal_(self.fc1_g.weight, std=1e-6)

    def forward(self, x):
        x_gate = self.fc1_g(x)
        x = self.fc1_x(x)
        x = self.act(x_gate) * x
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class GatedTransformer(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        attn_dropout=0.0,
        drop_path=0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PreNorm(
                            dim,
                            Attention(
                                dim,
                                heads=heads,
                                dim_head=dim_head,
                                dropout=attn_dropout,
                            ),
                        ),
                        PreNorm(dim, SwiGLU(dim, mlp_dim, drop=dropout)),
                        DropPath(drop_path) if drop_path > 0.0 else nn.Identity(),
                        DropPath(drop_path) if drop_path > 0.0 else nn.Identity(),
                    ]
                )
            )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        for attn, ff, drop_path1, drop_path2 in self.layers:
            x = x + drop_path1(attn(x))
            x = x + drop_path2(ff(x))
        return self.norm(x)


class PredFormerLayer(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        attn_dropout=0.0,
        drop_path=0.1,
    ):
        super(PredFormerLayer, self).__init__()

        self.temporal_transformer_first = GatedTransformer(
            dim, depth, heads, dim_head, mlp_dim, dropout, attn_dropout, drop_path
        )
        self.space_transformer = GatedTransformer(
            dim, depth, heads, dim_head, mlp_dim, dropout, attn_dropout, drop_path
        )
        self.temporal_transformer_second = GatedTransformer(
            dim, depth, heads, dim_head, mlp_dim, dropout, attn_dropout, drop_path
        )

    def forward(self, x):
        b, t, n, _ = x.shape
        x_t, x_ori = x, x

        # t branch (first temporal)
        x_t = rearrange(x_t, "b t n d -> b n t d")
        x_t = rearrange(x_t, "b n t d -> (b n) t d")
        x_t = self.temporal_transformer_first(x_t)

        # s branch (space)
        x_ts = rearrange(x_t, "(b n) t d -> b n t d", b=b)
        x_ts = rearrange(x_ts, "b n t d -> b t n d")
        x_ts = rearrange(x_ts, "b t n d -> (b t) n d")
        x_ts = self.space_transformer(x_ts)

        # t branch (second temporal)
        x_tst = rearrange(x_ts, "(b t) n d -> b t n d", b=b)
        x_tst = rearrange(x_tst, "b t n d -> b n t d")
        x_tst = rearrange(x_tst, "b n t d -> (b n) t d")
        x_tst = self.temporal_transformer_second(x_tst)

        # ts output branch
        x_tst = rearrange(x_tst, "(b n) t d -> b n t d", b=b)
        x_tst = rearrange(x_tst, "b n t d -> b t n d", b=b)

        # add residual connection, we only add this for human3.6m
        # x_tst += x_ori

        return x_tst


def sinusoidal_embedding(n_channels, dim):
    pe = torch.FloatTensor(
        [
            [p / (10000 ** (2 * (i // 2) / dim)) for i in range(dim)]
            for p in range(n_channels)
        ]
    )
    pe[:, 0::2] = torch.sin(pe[:, 0::2])
    pe[:, 1::2] = torch.cos(pe[:, 1::2])
    return rearrange(pe, "... -> 1 ...")


class Model(nn.Module):
    def __init__(self, cfg, **kwargs):
        super().__init__()
        self.patch_size = cfg["patch_size"]
        self.num_patches_h = cfg.in_shape[2] // self.patch_size
        self.num_patches_w = cfg.in_shape[3] // self.patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w
        self.seq_len = cfg["seq_len"]
        self.dim = cfg["dim"]
        self.num_channels = cfg["enc_in"]
        self.num_classes = self.num_channels
        self.heads = cfg["heads"]
        self.dim_head = cfg["dim_head"]
        self.dropout = cfg["dropout"]
        self.attn_dropout = cfg["attn_dropout"]
        self.drop_path = cfg["drop_path"]
        self.scale_dim = cfg["scale_dim"]
        self.Ndepth = cfg["Ndepth"]  # Ensure this is defined
        self.depth = cfg["depth"]  # Ensure this is defined

        self.patch_dim = self.num_channels * self.patch_size**2
        self.to_patch_embedding = nn.Sequential(
            Rearrange(
                "b t c (h p1) (w p2) -> b t (h w) (p1 p2 c)",
                p1=self.patch_size,
                p2=self.patch_size,
            ),
            nn.Linear(self.patch_dim, self.dim),
        )

        self.pos_embedding = nn.Parameter(
            sinusoidal_embedding(self.seq_len * self.num_patches, self.dim),
            requires_grad=False,
        ).view(1, self.seq_len, self.num_patches, self.dim)

        self.blocks = nn.ModuleList(
            [
                PredFormerLayer(
                    self.dim,
                    self.depth,
                    self.heads,
                    self.dim_head,
                    self.dim * self.scale_dim,
                    self.dropout,
                    self.attn_dropout,
                    self.drop_path,
                )
                for i in range(self.Ndepth)
            ]
        )

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.num_channels * self.patch_size**2),
        )

    def forward(self, x, idx_T=None, idx_C=None):
        B, T, C, H, W = x.shape

        # Patch Embedding
        x = self.to_patch_embedding(x)

        # Positional Embedding
        # x: (12, 5, 4096, 256)
        # self.pos_embedding: (1, 12, 4096, 256)
        x += self.pos_embedding.to(x.device)

        # PredFormer Encoder
        for blk in self.blocks:
            x = blk(x)

        # MLP head
        x = self.mlp_head(x.reshape(-1, self.dim))
        x = x.view(
            B,
            T,
            self.num_patches_h,
            self.num_patches_w,
            C,
            self.patch_size,
            self.patch_size,
        )
        x = x.permute(0, 1, 4, 2, 5, 3, 6).reshape(B, T, C, H, W)

        # TODO FIXME Time, channel 여기서 선택하도록 하드코딩
        if idx_T is not None and idx_C is not None:
            x = x[:, idx_T, idx_C, :, :]

        return x


# model_config = {
#     # image h w c
#     'height': 64,
#     'width': 64,
#     'num_channels': 1,
#     # video length in and out
#     'pre_seq': 10,
#     'after_seq': 10,
#     # patch size
#     'patch_size': 8,
#     'dim': 256,
#     'heads': 8,
#     'dim_head': 32,
#     # dropout
#     'dropout': 0.0,
#     'attn_dropout': 0.0,
#     'drop_path': 0.0,
#     'scale_dim': 4,
#     # depth
#     'depth': 1,
#     'Ndepth': 24
# }

# model = PredFormer_Model(model_config)
# x = torch.rand(1, 10, 1, 64, 64)
# output = model(x)
# print(output.shape)  # [B, T, C, H, W]
# # # Calculate FLOPs
# flops = FlopCountAnalysis(model, x)
# print(f'Number of flops: {flop_count_table(flops)}')

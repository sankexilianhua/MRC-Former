"""MRC-Former, from FSpaReshapeViT_copy_ryson.py."""
# Original implementation credits https://github.com/lucidrains/vit-pytorch
import torch
from torch import nn
try:
    from timm.layers import DropPath, trunc_normal_
except ImportError:
    from timm.models.layers import DropPath, trunc_normal_
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class PreCNN(nn.Module):
    """Hybrid spectral and spatial embedding using 3D then 2D convolutions."""

    def __init__(
        self, in_channels=30, conv_dim=8, emd_patch=3, patch_size=19, out_chanels=64, classes=16
    ):
        super(PreCNN, self).__init__()
        self.in_channels = in_channels
        self.conv3d_features = nn.Sequential(
            nn.Conv3d(1, out_channels=conv_dim, kernel_size=(7, 1, 1), padding="same"),
            nn.BatchNorm3d(conv_dim),
            nn.ReLU(),
        )
        self.conv3d_features2 = nn.Sequential(
            nn.Conv3d(conv_dim, out_channels=conv_dim, kernel_size=(1, 3, 3), padding="same"),
            nn.BatchNorm3d(conv_dim),
            nn.ReLU(),
        )
        self.conv2d_features = nn.Sequential(
            nn.Conv2d(
                in_channels=conv_dim * (in_channels), out_channels=out_chanels, kernel_size=(1, 1)
            ),
            nn.BatchNorm2d(out_chanels),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_chanels,
                out_channels=out_chanels,
                kernel_size=(3, 3),
                padding="same",
            ),
            nn.BatchNorm2d(out_chanels),
            nn.ReLU(),
        )

    def forward(self, x):
        x = torch.unsqueeze(x, dim=1)
        x = self.conv3d_features(x)
        x = self.conv3d_features2(x)
        b, c, p, w, h = x.shape
        x = torch.reshape(x, (b, c * p, w, h))
        x = self.conv2d_features(x)
        return x


class VITBlock(nn.Module):
    """Symmetric positional encoding, lightweight attention and feed-forward updates."""

    def __init__(
        self,
        dim,
        heads,
        input_resolution=7,
        mlp_dim=12.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.1,
        drop_path=0.2,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        fused_window_process=False,
        is_pos=2,
        is_cnn=1,
    ):
        super().__init__()
        self.is_pos = is_pos
        self.dim = dim
        self.is_cnn = is_cnn
        self.input_resolution = input_resolution
        self.heads = heads
        self.pos_embedding = nn.Parameter(
            torch.empty(1, input_resolution * input_resolution, self.dim)
        )
        self.pos_embedding_trans = nn.Parameter(
            torch.empty(1, self.dim, input_resolution // 2 + 1, input_resolution // 2 + 1)
        )
        self.pos_rea = Rearrange(
            "b c h w-> b (h w) c", h=self.input_resolution, w=self.input_resolution, c=self.dim
        )
        self.mid = input_resolution // 2
        torch.nn.init.normal_(self.pos_embedding, std=0.02)
        torch.nn.init.normal_(self.pos_embedding_trans, std=0.02)
        self.norm1 = norm_layer(dim)
        self.attn = LSGAttention(
            dim,
            att_inputsize=input_resolution,
            num_heads=heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = mlp_dim
        self.mlp = Mlp(
            in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop
        )
        self.norm3 = norm_layer(dim)
        print("is_pos:", is_pos, "is_cnn", is_cnn)

    def forward(self, x):
        if self.is_pos == 1:
            x = x + self.pos_embedding
        if self.is_pos == 2:
            symmetric_pos_embedding = self.pos_embedding_trans.clone()
            for i in range(self.mid + 1):
                for j in range(self.mid + 1):
                    symmetric_pos_embedding[:, :, i, j] = self.pos_embedding_trans[:, :, j, i]
            n = x.new_zeros((1, self.dim, self.input_resolution, self.input_resolution))
            n[:, :, : self.mid + 1, : self.mid + 1] = symmetric_pos_embedding
            n[:, :, self.mid :, : self.mid + 1] = torch.flip(symmetric_pos_embedding, dims=[2])
            n[:, :, :, self.mid :] = torch.flip(n, dims=[3])[:, :, :, self.mid :]
            x = x + self.pos_rea(n)
        shortcut = x
        x = self.norm1(x)
        x = self.attn(x)
        x = shortcut + self.drop_path(x)
        shortcut = x
        x = self.norm2(x)
        x = self.mlp(x) + x
        x = shortcut + self.drop_path(x)
        x = self.norm3(x)
        return x

    def extra_repr(self):
        return f"dim={self.dim}, input_resolution={self.input_resolution}, heads={self.heads}"


class VITBranch(nn.Module):
    """Keep the historical submodules and names for strict checkpoint loading."""

    def __init__(
        self,
        in_channels=30,
        patch_size=19,
        out_chanels=64,
        classes=16,
        emd_patch=1,
        dim=64,
        heads=8,
        mlp_dim=128,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        depth=2,
        drop_path_rate=0.1,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        is_pos=1,
        is_cnn=1,
    ):
        super(VITBranch, self).__init__()
        self.PreCNN = PreCNN(
            in_channels=in_channels, emd_patch=1, patch_size=patch_size, out_chanels=out_chanels
        )
        self.ture_patch_size = patch_size
        self.pre_dim = out_chanels
        self.dim = dim
        self.num_heads = heads
        self.num_tokens = (self.ture_patch_size // emd_patch) ** 2
        head_dim = dim // heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim, bias=True)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop_rate)
        self.softmax = nn.Softmax(dim=-1)
        self.depth = depth
        self.to_patch_embedding = nn.Sequential(
            Rearrange("b c h w -> b (h w) c"), nn.Linear(self.pre_dim, dim),
        )
        self.centerPooling = CenterPooling2()
        self.is_cnn = is_cnn
        self.pool = 1
        self.pooling1 = nn.AvgPool2d(2)
        self.pooling2 = nn.AvgPool2d(2)
        if self.pool == 0:
            self.ture_patch_size2 = self.ture_patch_size // 2
            self.reapooling1 = Rearrange(
                "b (h w) c-> b c h w", h=self.ture_patch_size, w=self.ture_patch_size
            )
            self.reapooling2 = Rearrange(
                "b c h w-> b (h w) c", h=self.ture_patch_size2, w=self.ture_patch_size2
            )
            self.ture_patch_size3 = self.ture_patch_size2 // 2
        self.layers1 = VITBlock(
            dim=dim,
            input_resolution=self.ture_patch_size,
            heads=heads,
            mlp_dim=mlp_dim,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            act_layer=act_layer,
            norm_layer=norm_layer,
            is_pos=is_pos,
            is_cnn=is_cnn,
        )
        self.layers_same_2 = VITBlock(
            dim=dim,
            input_resolution=self.ture_patch_size,
            heads=heads,
            mlp_dim=mlp_dim,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            act_layer=act_layer,
            norm_layer=norm_layer,
            is_pos=is_pos,
            is_cnn=is_cnn,
        )
        self.layers_pool_2 = VITBlock(
            dim=dim,
            input_resolution=getPatch(self.ture_patch_size, 1),
            heads=heads,
            mlp_dim=mlp_dim,
            drop=drop_rate,
            attn_drop=attn_drop_rate,
            act_layer=act_layer,
            norm_layer=norm_layer,
            is_pos=is_pos,
            is_cnn=is_cnn,
        )
        self.norm = norm_layer(self.dim)
        self.poolingup1 = PoolingCenterTrans(patch_size=self.ture_patch_size, model="avg")
        self.poolingup2 = PoolingCenterTrans(
            patch_size=getPatch(self.ture_patch_size, 1), model="avg"
        )
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.dim, classes) if classes > 0 else nn.Identity()
        self.head2 = nn.Linear(self.num_tokens, self.dim)
        self.rea1 = Rearrange("b (h w) c-> b c h w", h=self.ture_patch_size, w=self.ture_patch_size)
        self.rea2 = Rearrange("b c h w-> b (h w) c", h=self.ture_patch_size, w=self.ture_patch_size)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"absolute_pos_embed"}

    def forward(self, x, mask=None):
        x = self.to_patch_embedding(x)
        x = self.layers1(x) + x
        if self.is_cnn == 1:
            if self.pool == 1:
                if self.depth > 1:
                    # The released path pools once before global averaging.
                    x = self.poolingup1(x)
            if self.pool == 0:
                if self.depth > 1:
                    x = self.reapooling2(self.pooling1(self.reapooling1(x)))
                    x = self.layers_pool_2(x) + x
        else:
            x = self.layers_same_2(x) + x
        x = self.avgpool(x.transpose(1, 2))
        x = torch.flatten(x, 1)
        return self.head(x)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, num_heads={self.num_heads}"


class MRCFormerNetwork(nn.Module):
    """MRC-Former classifier for PCA patches of shape (B, bands, H, W)."""

    def __init__(
        self,
        spectral_channal=200,
        in_channels=30,
        is_fusion=1,
        patch_size=19,
        out_chanels=64,
        classes=16,
        cnn_patch_size=5,
        model=2,
        emd_patch=1,
        dim=64,
        heads=16,
        mlp_dim=32,
        drop_rate=0.2,
        attn_drop_rate=0.0,
        depth=2,
        drop_path_rate=0.1,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        is_att=1,
        is_pos=1,
        is_cnn=1,
        is_trans=1,
    ):
        super(MRCFormerNetwork, self).__init__()
        print("is_trans:", is_trans)
        self.is_trans = is_trans
        self.is_cnn = is_cnn
        self.ture_patch_size = patch_size
        self.model = model
        self.is_fusion = is_fusion
        self.PreCNN = PreCNN(
            in_channels=in_channels, emd_patch=1, patch_size=patch_size, out_chanels=out_chanels
        )
        self.vit_branch = VITBranch(
            in_channels=in_channels,
            patch_size=patch_size,
            out_chanels=out_chanels,
            classes=classes,
            emd_patch=emd_patch,
            dim=dim,
            heads=heads,
            mlp_dim=mlp_dim,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            depth=depth,
            drop_path_rate=drop_path_rate,
            act_layer=act_layer,
            norm_layer=norm_layer,
            is_pos=is_pos,
            is_cnn=is_cnn,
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
        x = self.PreCNN(x)
        x = self.vit_branch(x)
        return x


class LSGAttention(nn.Module):
    """Tokenization and attention with shared keys and values."""

    def __init__(
        self,
        dim,
        att_inputsize,
        num_heads,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.att_inputsize = att_inputsize
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)
        totalpixel = self.att_inputsize * self.att_inputsize
        gauss_coords_h = torch.arange(totalpixel) - int((totalpixel - 1) / 2)
        gauss_coords_w = torch.arange(totalpixel) - int((totalpixel - 1) / 2)
        gauss_x, gauss_y = torch.meshgrid([gauss_coords_h, gauss_coords_w], indexing="ij")
        sigma = 10
        gauss_pos_index = torch.exp(
            torch.true_divide(-(gauss_x ** 2 + gauss_y ** 2), (2 * sigma ** 2))
        )
        self.register_buffer("gauss_pos_index", gauss_pos_index)
        self.token_wA = nn.Parameter(
            torch.empty(1, self.att_inputsize * self.att_inputsize, dim), requires_grad=True
        )
        torch.nn.init.xavier_normal_(self.token_wA)
        self.token_wV = nn.Parameter(torch.empty(1, dim, dim), requires_grad=True)
        torch.nn.init.xavier_normal_(self.token_wV)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        wa = repeat(self.token_wA, "() n d -> b n d", b=B_)
        wa = rearrange(wa, "b h w -> b w h")
        A = torch.einsum("bij,bjk->bik", x, wa)
        A = rearrange(A, "b h w -> b w h")
        A = A.softmax(dim=-1)
        VV = repeat(self.token_wV, "() n d -> b n d", b=B_)
        VV = torch.einsum("bij,bjk->bik", x, VV)
        x = torch.einsum("bij,bjk->bik", A, VV)
        absolute_pos_bias = self.gauss_pos_index.unsqueeze(0)
        q = self.qkv(x).reshape(B_, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = x.reshape(B_, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = x.reshape(B_, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn + absolute_pos_bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, num_heads={self.num_heads}"


class Mlp(nn.Module):
    def __init__(
        self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class PoolingCenterTrans(nn.Module):
    def __init__(self, patch_size, model="avg"):
        super().__init__()
        self.patch_size = patch_size
        self.rea1 = Rearrange("b (h w) c-> b c h w", h=patch_size, w=patch_size)
        self.patch_size2 = getPatch(patch_size, 1)
        self.rea2 = Rearrange("b c h w-> b (h w) c", h=self.patch_size2, w=self.patch_size2)
        self.centerconv = CenterPooling2(model=model)

    def forward(self, x):
        x = self.rea1(x)
        x = self.centerconv(x)
        return self.rea2(x)


class CenterPooling2(nn.Module):
    """Original center-aware pooling with separate even and odd radius cases."""

    def __init__(self, model="avg"):
        super().__init__()
        self.AvgPool2d = nn.AvgPool2d(
            2,
            stride=None,
            padding=0,
            ceil_mode=False,
            count_include_pad=True,
            divisor_override=None,
        )
        if model == "max":
            self.AvgPool2d = nn.MaxPool2d(2, stride=2, padding=0)

    def forward(self, x):
        b, c, w, h = x.shape
        if h <= 3:
            return x
        center_h = h // 2
        center_w = w // 2
        if (w // 2) % 2 == 0:
            x_with_extra_cols = torch.cat(
                (
                    x[:, :, :, : center_w + 1],
                    x[:, :, :, center_w : center_w + 1],
                    x[:, :, :, center_w + 1 :],
                ),
                dim=3,
            )
            x_10x10 = torch.cat(
                (
                    x_with_extra_cols[:, :, : center_h + 1, :],
                    x_with_extra_cols[:, :, center_h : center_h + 1, :],
                    x_with_extra_cols[:, :, center_h + 1 :, :],
                ),
                dim=2,
            )
        else:
            x_with_extra_cols = torch.cat(
                (
                    x[:, :, :, : center_w + 1],
                    x[:, :, :, center_w - 1 : center_w],
                    x[:, :, :, center_w : center_w + 1],
                    x[:, :, :, center_w : center_w + 1],
                    x[:, :, :, center_w + 1 : center_w + 2],
                    x[:, :, :, center_w + 1 :],
                ),
                dim=3,
            )
            x_10x10 = torch.cat(
                (
                    x_with_extra_cols[:, :, : center_h + 1, :],
                    x_with_extra_cols[:, :, center_h - 1 : center_h, :],
                    x_with_extra_cols[:, :, center_h : center_h + 1, :],
                    x_with_extra_cols[:, :, center_h : center_h + 1, :],
                    x_with_extra_cols[:, :, center_h + 1 : center_h + 2, :],
                    x_with_extra_cols[:, :, center_h + 1 :, :],
                ),
                dim=2,
            )
        x = self.AvgPool2d(x_10x10)
        return x


def getPatch(patch, deep):
    new_patch = patch
    for i in range(deep):
        if (new_patch // 2) % 2 == 1:
            new_patch = (new_patch + 3) // 2
        else:
            new_patch = (new_patch + 1) // 2
    return new_patch


def MRCFormer(
    num_channels=30,
    patch_size=21,
    classes=16,
    is_att=1,
    is_pos=2,
    is_cnn=1,
    is_trans=1,
    dim=64,
    depth=2,
    head=2,
):
    print(depth)
    return MRCFormerNetwork(
        in_channels=num_channels,
        cnn_patch_size=9,
        out_chanels=64,
        dim=dim,
        mlp_dim=12,
        model=2,
        depth=depth,
        heads=head,
        emd_patch=1,
        patch_size=patch_size,
        classes=classes,
        is_att=is_att,
        is_pos=is_pos,
        is_cnn=is_cnn,
        is_trans=is_trans,
    )


FusionVITx = MRCFormer

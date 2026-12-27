"""
Hybrid2 Components: Swin encoder and CNN decoders.

Skip connections, attention and multi-scale aggregation are in ``enhancements.py``.
"""

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint

try:
    from timm.layers import DropPath, to_2tuple, trunc_normal_
except ImportError:  # timm < 0.9
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_

from .enhancements import (
    CrossAttentionBottleneck,
    DetailBranch,
    ImprovedCBAM,
    MultiScaleAggregation,
    PositionalEmbedding2D,
    create_skip_connection,
    get_norm_layer,
    resolve_fusion_method,
)


def init_transformer_weights(m):
    """Weight initialisation used by Swin Transformer."""
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


# ============================================================================
# SWIN TRANSFORMER COMPONENTS (Encoder)
# ============================================================================

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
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


def window_partition(x, window_size):
    """Partition input into non-overlapping windows."""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """Reverse window partition to reconstruct feature map."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """Window-based multi-head self attention (W-MSA) module with relative position bias."""
    
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))

        # Relative position index
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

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


class SwinTransformerBlock(nn.Module):
    """Swin Transformer Block."""
    
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            H, W = self.input_resolution
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class PatchMerging(nn.Module):
    """Patch Merging Layer."""
    
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class BasicLayer(nn.Module):
    """A basic Swin Transformer layer for one stage."""
    
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])

        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward_blocks(self, x):
        """Run the transformer blocks only, at the resolution of this stage."""
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def forward(self, x):
        x = self.forward_blocks(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class PatchEmbed(nn.Module):
    """Image to Patch Embedding"""
    
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


class SwinEncoder(nn.Module):
    """
    Swin Transformer encoder that extracts multi-scale features for segmentation.
    
    Provides 4 feature levels at different scales (strides 4, 8, 16, 32) suitable for CNN decoders.
    Each level is the normalised output of that stage's transformer blocks, taken before
    the patch merging that leads to the next stage.
    """
    
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=96, depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, **kwargs):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                               input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                                 patches_resolution[1] // (2 ** i_layer)),
                               depth=depths[i_layer],
                               num_heads=num_heads[i_layer],
                               window_size=window_size,
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=qkv_bias, qk_scale=qk_scale,
                               drop=drop_rate, attn_drop=attn_drop_rate,
                               drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                               norm_layer=norm_layer,
                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                               use_checkpoint=use_checkpoint)
            self.layers.append(layer)

        # Output norms. Stage 4 uses ``self.norm``, which pretrained checkpoints contain;
        # stages 1-3 have no counterpart there and are trained from scratch.
        self.out_norms = nn.ModuleList([
            norm_layer(int(embed_dim * 2 ** i)) for i in range(self.num_layers - 1)])
        self.norm = norm_layer(self.num_features)
        self.apply(init_transformer_weights)

    def forward(self, x):
        """Forward pass through Swin encoder."""
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        
        features = []
        for i, layer in enumerate(self.layers):
            x = layer.forward_blocks(x)
            norm = self.norm if i == self.num_layers - 1 else self.out_norms[i]
            H, W = layer.input_resolution
            features.append(norm(x).transpose(1, 2).reshape(x.shape[0], -1, H, W))
            if layer.downsample is not None:
                x = layer.downsample(x)

        return features

    def get_channels(self):
        """Get the number of channels for each feature level."""
        return [int(self.embed_dim * 2 ** i) for i in range(self.num_layers)]
    
    def get_strides(self):
        """Get the stride for each feature level."""
        return [4 * (2 ** i) for i in range(self.num_layers)]


# ============================================================================
# DECODER BUILDING BLOCKS
# ============================================================================

class SimpleDecoderBlock(nn.Module):
    """Two 3x3 convolutions with GroupNorm or BatchNorm."""

    def __init__(self, in_channels, out_channels, use_groupnorm=True):
        super().__init__()
        norm_type = 'group' if use_groupnorm else 'batch'
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = get_norm_layer(out_channels, norm_type)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = get_norm_layer(out_channels, norm_type)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)))


class ResNet50BottleneckBlock(nn.Module):
    """ResNet50-style bottleneck block: 1x1 reduce, 3x3, 1x1 expand (x4)."""

    expansion = 4

    def __init__(self, in_channels, base_channels, use_groupnorm=True):
        super().__init__()
        norm_type = 'group' if use_groupnorm else 'batch'
        out_channels = base_channels * self.expansion

        self.conv1 = nn.Conv2d(in_channels, base_channels, 1, bias=False)
        self.bn1 = get_norm_layer(base_channels, norm_type)
        self.conv2 = nn.Conv2d(base_channels, base_channels, 3, padding=1, bias=False)
        self.bn2 = get_norm_layer(base_channels, norm_type)
        self.conv3 = nn.Conv2d(base_channels, out_channels, 1, bias=False)
        self.bn3 = get_norm_layer(out_channels, norm_type)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                get_norm_layer(out_channels, norm_type)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + self.shortcut(x))


class MBConvBlock(nn.Module):
    """
    Mobile Inverted Bottleneck Convolution (MBConv) block, as used in EfficientNet.
    Structure: Expand -> Depthwise -> SE -> Project, with a residual when shapes match.
    """

    def __init__(self, in_channels, out_channels, expansion_ratio=6,
                 kernel_size=3, se_ratio=0.25, use_groupnorm=True, drop_path=0.):
        super().__init__()
        norm_type = 'group' if use_groupnorm else 'batch'
        expanded = int(in_channels * expansion_ratio)

        self.expand = nn.Identity()
        if expansion_ratio != 1:
            self.expand = nn.Sequential(
                nn.Conv2d(in_channels, expanded, 1, bias=False),
                get_norm_layer(expanded, norm_type),
                nn.SiLU(inplace=True)
            )
        self.depthwise = nn.Sequential(
            nn.Conv2d(expanded, expanded, kernel_size, padding=kernel_size // 2,
                      groups=expanded, bias=False),
            get_norm_layer(expanded, norm_type),
            nn.SiLU(inplace=True)
        )
        se_channels = max(1, int(in_channels * se_ratio))
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(expanded, se_channels, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(se_channels, expanded, 1),
            nn.Sigmoid()
        )
        self.project = nn.Sequential(
            nn.Conv2d(expanded, out_channels, 1, bias=False),
            get_norm_layer(out_channels, norm_type)
        )
        self.use_residual = in_channels == out_channels
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        out = self.depthwise(self.expand(x))
        out = self.project(out * self.se(out))
        return x + self.drop_path(out) if self.use_residual else out


# ============================================================================
# DECODERS
# ============================================================================

class Hybrid2Decoder(nn.Module):
    """
    Common CNN decoder of the Hybrid2 models.

    Encoder stages f1..f4 have strides 4, 8, 16 and 32.

        f1..f4 -> [multi-scale aggregation] -> 2 Swin blocks -> projection
               -> [CBAM] -> [positional embedding] -> [cross-attention]
               -> decoder1 + f3 -> decoder2 + f2 -> decoder3 + f1
               -> decoder4 [+ stride-2 detail] -> segmentation head

    Subclasses choose the channel widths and the convolution block of a stage.
    All flags behave identically for every subclass.

    With deep supervision, forward returns ``(main, [H/16, H/8, H/4])``; the
    auxiliary logits stay at their native resolution.
    """

    name = None
    decoder_channels = None  # widths for strides 4, 8, 16, 32
    head_channels = None     # width at strides 2 and 1

    def __init__(self, encoder_channels, num_classes=6,
                 use_deep_supervision=False, use_cbam=False,
                 use_smart_skip=False, use_cross_attn=False,
                 use_multiscale_agg=False, use_groupnorm=True,
                 use_pos_embed=True, use_bottleneck_swin=True,
                 use_detail_branch=False, fusion_method='simple',
                 bottleneck_num_heads=None, bottleneck_window_size=7,
                 bottleneck_drop_path=0.1, img_size=224):
        super().__init__()

        self.num_classes = num_classes
        self.encoder_channels = encoder_channels
        self.use_deep_supervision = use_deep_supervision
        self.use_cbam = use_cbam
        self.use_cross_attn = use_cross_attn
        self.use_multiscale_agg = use_multiscale_agg
        self.use_groupnorm = use_groupnorm
        self.use_pos_embed = use_pos_embed
        self.use_bottleneck_swin = use_bottleneck_swin
        self.use_detail_branch = use_detail_branch
        self.img_size = img_size
        self.fusion_method = resolve_fusion_method(fusion_method, use_smart_skip)
        self.use_smart_skip = self.fusion_method == 'smart'

        c1, c2, c3, c4 = self.decoder_channels
        head = self.head_channels
        encoder_dim = encoder_channels[3]
        bottleneck_size = img_size // 32

        # ---- Bottleneck -----------------------------------------------------
        self.multiscale_agg = MultiScaleAggregation(
            encoder_channels, use_groupnorm=use_groupnorm) if use_multiscale_agg else None

        if use_bottleneck_swin:
            # Same width, and by default the same 32 channels per head, as Swin stage 4.
            self.bottleneck_layer = BasicLayer(
                dim=encoder_dim,
                input_resolution=(bottleneck_size, bottleneck_size),
                depth=2,
                num_heads=bottleneck_num_heads or encoder_dim // 32,
                window_size=bottleneck_window_size,
                drop_path=bottleneck_drop_path)
            self.bottleneck_norm = nn.LayerNorm(encoder_dim)
            self.bottleneck_layer.apply(init_transformer_weights)
        else:
            self.bottleneck_layer = None

        self.feature_projection = nn.Sequential(
            nn.Conv2d(encoder_dim, c4, 1, bias=False),
            self._norm(c4),
            nn.ReLU(inplace=True)
        )
        self.bottleneck_cbam = ImprovedCBAM(c4) if use_cbam else None
        self.pos_embed = PositionalEmbedding2D(
            c4, bottleneck_size, bottleneck_size) if use_pos_embed else None
        self.cross_attn = CrossAttentionBottleneck(
            decoder_dim=c4, encoder_dim=encoder_dim, num_heads=8) if use_cross_attn else None

        # ---- Decoder stages: each doubles the resolution, then fuses a skip ---
        self.decoder1 = self._stage(c4, c3)
        self.skip1 = create_skip_connection(self.fusion_method, encoder_channels[2], c3, use_groupnorm)
        self.decoder2 = self._stage(c3, c2)
        self.skip2 = create_skip_connection(self.fusion_method, encoder_channels[1], c2, use_groupnorm)
        self.decoder3 = self._stage(c2, c1)
        self.skip3 = create_skip_connection(self.fusion_method, encoder_channels[0], c1, use_groupnorm)

        # Strides 4 -> 2 -> 1. The encoder has no features here; the optional
        # detail branch supplies stride-2 features taken from the image.
        self.decoder4 = nn.Sequential(self._upsample(), self._make_final_block(c1, head))
        self.detail_branch = DetailBranch(
            head, use_groupnorm=use_groupnorm) if use_detail_branch else None
        self.final_upsample = self._upsample()

        self.seg_head = nn.Sequential(
            nn.Conv2d(head, head, 3, padding=1, bias=False),
            self._norm(head),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(head, num_classes, 1)
        )

        # Deep supervision heads for strides 16, 8 and 4
        self.aux_heads = nn.ModuleList([
            nn.Conv2d(channels, num_classes, 3, padding=1) for channels in (c3, c2, c1)
        ]) if use_deep_supervision else None

        self._print_summary()

    # ---- Overridden by subclasses -------------------------------------------
    def _make_block(self, in_channels, out_channels):
        """Convolution block(s) of one decoder stage."""
        raise NotImplementedError

    def _make_final_block(self, in_channels, out_channels):
        """Convolution block at stride 2."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            self._norm(out_channels),
            nn.ReLU(inplace=True)
        )

    # ---- Helpers --------------------------------------------------------------
    def _norm(self, channels):
        return get_norm_layer(channels, 'group' if self.use_groupnorm else 'batch')

    @staticmethod
    def _upsample():
        return nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def _stage(self, in_channels, out_channels):
        layers = [self._upsample(), self._make_block(in_channels, out_channels)]
        if self.use_cbam:
            layers.append(ImprovedCBAM(out_channels))
        return nn.Sequential(*layers)

    def _print_summary(self):
        print("=" * 80)
        print(f" {self.name.upper()} DECODER")
        print("=" * 80)
        print(f"  - Decoder Channels: {list(self.decoder_channels)}")
        print(f"  - Bottleneck Swin Blocks: {self.use_bottleneck_swin}")
        print(f"  - Skip Fusion: {self.fusion_method} ({type(self.skip1).__name__})")
        print(f"  - Deep Supervision: {self.use_deep_supervision}")
        print(f"  - CBAM Attention: {self.use_cbam}")
        print(f"  - Cross-Attention: {self.use_cross_attn}")
        print(f"  - Multi-Scale Aggregation: {self.use_multiscale_agg}")
        print(f"  - Detail Branch (stride 2): {self.use_detail_branch}")
        print(f"  - Normalization: {'GroupNorm' if self.use_groupnorm else 'BatchNorm'}")
        print(f"  - Positional Embeddings: {self.use_pos_embed}")
        print("=" * 80)

    # ---- Forward ----------------------------------------------------------------
    def forward(self, encoder_features, image=None):
        f1, f2, f3, f4 = encoder_features

        x = self.multiscale_agg(encoder_features) if self.multiscale_agg is not None else f4

        if self.bottleneck_layer is not None:
            B, C, H, W = x.shape
            tokens = self.bottleneck_norm(self.bottleneck_layer(x.flatten(2).transpose(1, 2)))
            x = tokens.transpose(1, 2).reshape(B, C, H, W)

        x = self.feature_projection(x)
        if self.bottleneck_cbam is not None:
            x = self.bottleneck_cbam(x)
        if self.pos_embed is not None:
            x = self.pos_embed(x)
        if self.cross_attn is not None:
            x = self.cross_attn(x, f4.flatten(2).transpose(1, 2))

        d1 = self.skip1(f3, self.decoder1(x))   # stride 16
        d2 = self.skip2(f2, self.decoder2(d1))  # stride 8
        d3 = self.skip3(f1, self.decoder3(d2))  # stride 4

        x = self.decoder4(d3)                   # stride 2
        if self.detail_branch is not None:
            if image is None:
                raise ValueError("use_detail_branch=True needs the input image")
            x = self.detail_branch(image, x)
        main_output = self.seg_head(self.final_upsample(x))

        if self.aux_heads is not None:
            return main_output, [head(d) for head, d in zip(self.aux_heads, (d1, d2, d3))]
        return main_output

    def get_model_info(self):
        """Get model information."""
        return {
            'decoder_type': type(self).__name__,
            'encoder_channels': self.encoder_channels,
            'decoder_channels': list(self.decoder_channels),
            'num_classes': self.num_classes,
            'fusion_method': self.fusion_method,
            'use_deep_supervision': self.use_deep_supervision,
            'use_cbam': self.use_cbam,
            'use_smart_skip': self.use_smart_skip,
            'use_cross_attn': self.use_cross_attn,
            'use_multiscale_agg': self.use_multiscale_agg,
            'use_groupnorm': self.use_groupnorm,
            'use_pos_embed': self.use_pos_embed,
            'use_bottleneck_swin': self.use_bottleneck_swin,
            'use_detail_branch': self.use_detail_branch,
            'total_params': sum(p.numel() for p in self.parameters()),
            'trainable_params': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }


class SimpleDecoder(Hybrid2Decoder):
    """Plain CNN decoder: two 3x3 convolutions per stage."""

    name = 'Simple'

    def __init__(self, encoder_channels, num_classes=6, efficientnet_variant='b4', **kwargs):
        # The variant only selects the channel widths.
        widths = {'b0': (16, 32, 64, 128), 'b4': (32, 64, 128, 256)}
        if efficientnet_variant not in widths:
            raise ValueError(f"Unsupported EfficientNet variant: {efficientnet_variant}")
        self.decoder_channels = widths[efficientnet_variant]
        self.head_channels = self.decoder_channels[0]
        super().__init__(encoder_channels, num_classes, **kwargs)

    def _make_block(self, in_channels, out_channels):
        return SimpleDecoderBlock(in_channels, out_channels, use_groupnorm=self.use_groupnorm)


class ResNet50Decoder(Hybrid2Decoder):
    """Decoder built from ResNet50 bottleneck blocks."""

    name = 'ResNet50'
    decoder_channels = (64, 128, 256, 512)
    head_channels = 64

    def _make_block(self, in_channels, out_channels):
        return ResNet50BottleneckBlock(
            in_channels, out_channels // ResNet50BottleneckBlock.expansion,
            use_groupnorm=self.use_groupnorm)


class EfficientNetB4Decoder(Hybrid2Decoder):
    """Decoder built from EfficientNet MBConv blocks, two per stage."""

    name = 'EfficientNet-B4'
    decoder_channels = (64, 128, 256, 256)
    head_channels = 64

    def _make_block(self, in_channels, out_channels):
        return nn.Sequential(
            MBConvBlock(in_channels, out_channels, use_groupnorm=self.use_groupnorm),
            MBConvBlock(out_channels, out_channels, use_groupnorm=self.use_groupnorm)
        )

    def _make_final_block(self, in_channels, out_channels):
        return MBConvBlock(in_channels, out_channels, use_groupnorm=self.use_groupnorm)

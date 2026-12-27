"""Hybrid-1: CNN encoder (EfficientNet-B4 or ResNet-50) with a Swin Transformer decoder.

Data flow for a 224x224 input and ``embed_dim`` = C::

    image -> CNN encoder -> 4 feature maps (H/4, H/8, H/16, H/32)
          -> adapters    -> tokens with C, 2C, 4C, 8C channels
          -> bottleneck  -> 2 Swin blocks (or MSFA+MCT) at H/32
          -> decoder     -> skip fusion + Swin blocks at H/16, H/8, H/4
          -> 4x expand   -> segmentation head at full resolution
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

try:
    from timm.layers import DropPath, to_2tuple, trunc_normal_
except ImportError:  # timm < 0.9
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_


FUSION_METHODS = ('simple', 'smart', 'fourier', 'gcff')
ADAPTER_MODES = ('external', 'streaming')
ENCODER_TYPES = ('efficientnet', 'resnet50')


def get_norm_layer(channels, norm_type='group', num_groups=32):
    """Factory function for normalization layers."""
    if norm_type == 'group':
        num_groups = min(num_groups, channels)
        while channels % num_groups != 0:
            num_groups -= 1
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels)
    else:
        return nn.BatchNorm2d(channels)


def tokens_to_map(tokens):
    """(B, H*W, C) -> (B, C, H, W) for square feature maps."""
    batch, length, channels = tokens.shape
    size = int(round(length ** 0.5))
    assert size * size == length, f"expected a square feature map, got {length} tokens"
    return tokens.transpose(1, 2).reshape(batch, channels, size, size)


def map_to_tokens(feature):
    """(B, C, H, W) -> (B, H*W, C)."""
    return feature.flatten(2).transpose(1, 2)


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
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))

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


class PatchExpand(nn.Module):
    def __init__(self, input_resolution, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x):
        H, W = self.input_resolution
        x = self.expand(x)
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        x = x.view(B, H, W, C)
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=2, p2=2, c=C // 4)
        x = x.view(B, -1, C // 4)
        x = self.norm(x)

        return x


class FinalPatchExpand_X4(nn.Module):
    def __init__(self, input_resolution, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(dim, 16 * dim, bias=False)
        self.output_dim = dim
        self.norm = norm_layer(self.output_dim)

    def forward(self, x):
        H, W = self.input_resolution
        x = self.expand(x)
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"

        x = x.view(B, H, W, C)
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=self.dim_scale, p2=self.dim_scale,
                      c=C // (self.dim_scale ** 2))
        x = x.view(B, -1, self.output_dim)
        x = self.norm(x)

        return x


class BasicLayer(nn.Module):
    """A stage of Swin blocks at one resolution (used by bottleneck and decoder)."""

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, use_checkpoint=False):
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

    def forward_blocks(self, x):
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def forward(self, x):
        return self.forward_blocks(x)


class BasicLayer_up(BasicLayer):
    """Decoder stage: Swin blocks, then an optional 2x patch expanding layer."""

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 norm_layer=nn.LayerNorm, upsample=None, **kwargs):
        super().__init__(dim, input_resolution, depth, num_heads, window_size,
                         norm_layer=norm_layer, **kwargs)
        self.upsample = None
        if upsample is not None:
            self.upsample = upsample(input_resolution, dim=dim, dim_scale=2, norm_layer=norm_layer)

    def forward(self, x):
        x = self.forward_blocks(x)
        return x if self.upsample is None else self.upsample(x)


class CNNFeatureAdapter(nn.Module):
    """Adapts CNN features to transformer format with re-embedding"""
    def __init__(self, in_channels, out_channels, spatial_size, use_groupnorm=False):
        super().__init__()
        self.spatial_size = spatial_size
        self.out_channels = out_channels
        self.use_groupnorm = use_groupnorm
        
        # Projection layer to match transformer dimensions
        if use_groupnorm:
            # For CNN features, use GroupNorm
            self.projection = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                get_norm_layer(out_channels, 'group'),
                nn.GELU()
            )
        else:
            self.projection = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.GELU()
            )
        
        # Additional fully connected layer for feature refinement
        self.fc_refine = nn.Linear(out_channels, out_channels)
        self.norm = nn.LayerNorm(out_channels)  # Always LayerNorm for tokens
        
        # Initialize weights properly (Vision Transformer style)
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights following Vision Transformer convention."""
        # Truncated normal initialization for Linear layers (ViT style)
        trunc_normal_(self.fc_refine.weight, std=.02)
        if self.fc_refine.bias is not None:
            nn.init.constant_(self.fc_refine.bias, 0)
        
        # LayerNorm initialization
        nn.init.constant_(self.norm.bias, 0)
        nn.init.constant_(self.norm.weight, 1.0)
        
    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        
        # Project to target channels
        x = self.projection(x)  # (B, out_channels, H, W)
        
        # Flatten spatial dimensions
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, out_channels)
        
        # Refine features with FC layer
        x = self.fc_refine(x)
        x = self.norm(x)
        
        return x


class FourierFeatureFusion(nn.Module):
    """Fuse decoder and encoder tokens in the frequency domain.

    Magnitudes are blended with a learned weight per channel. The phase is that
    of the blended complex spectrum. Phase *angles* must not be averaged: they
    wrap around at +-pi, so the mean of +179 and -179 degrees would come out as
    0 instead of 180.
    """

    def __init__(self, in_dim1, in_dim2, out_dim, eps=1e-3):
        super().__init__()
        self.eps = eps
        self.proj1 = nn.Linear(in_dim1, out_dim)
        self.proj2 = nn.Linear(in_dim2, out_dim)
        self.mix_logit = nn.Parameter(torch.zeros(1, out_dim, 1, 1))  # sigmoid(0) = 0.5
        self.fusion_proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def _abs(self, spectrum):
        return (spectrum.pow(2).sum(dim=-1, keepdim=True) + self.eps ** 2).sqrt()

    def fuse_spectra(self, decoder_feat, encoder_feat):
        size = decoder_feat.shape[2:]
        # FFTs are not supported (or not accurate) in half precision.
        with torch.autocast(device_type=decoder_feat.device.type, enabled=False):
            weight = torch.sigmoid(self.mix_logit.float()).unsqueeze(-1)
            decoder_fft = torch.view_as_real(torch.fft.rfft2(decoder_feat.float(), norm='ortho'))
            encoder_fft = torch.view_as_real(torch.fft.rfft2(encoder_feat.float(), norm='ortho'))
            blended = weight * decoder_fft + (1 - weight) * encoder_fft
            magnitude = weight * self._abs(decoder_fft) + (1 - weight) * self._abs(encoder_fft)
            fused_fft = blended * (magnitude / self._abs(blended))
            return torch.fft.irfft2(torch.view_as_complex(fused_fft.contiguous()), s=size, norm='ortho')

    def forward(self, encoder_tokens, decoder_tokens):
        decoder_map = tokens_to_map(self.proj1(decoder_tokens))
        encoder_map = tokens_to_map(self.proj2(encoder_tokens))
        fused = map_to_tokens(self.fuse_spectra(decoder_map, encoder_map))
        return self.norm(self.fusion_proj(fused.to(decoder_map.dtype)))


# ============================================================================
# MSFA + MCT Hybrid Bottleneck Components
# ============================================================================

def pair(t):
    """Helper function to ensure tuple format"""
    return t if isinstance(t, tuple) else (t, t)


class PreNorm(nn.Module):
    """Pre-normalization for Transformer layers"""
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    """Feed-forward network for Transformer"""
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    """Multi-head self-attention for Transformer"""
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    """Transformer with PreNorm and residual connections"""
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])

        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class MSFA(nn.Module):
    """Multi-Scale Feature Aggregation, adapted from MSAGHNet.

    A 1x1 convolution, four atrous 3x3 convolutions (dilation 1, 2, 4, 8) that
    are re-weighted by a sigmoid attention map, and an average-pooling branch
    are concatenated and fused by a 1x1 convolution.
    """

    def __init__(self, ch_in=768, out_channel=768):
        super().__init__()
        depth = out_channel // 4
        self.pool = nn.AvgPool2d(3, stride=1, padding=1)
        self.conv = nn.Conv2d(ch_in, depth, 1)
        self.point_conv = nn.Conv2d(ch_in, depth, 1)
        self.atrous_convs = nn.ModuleList([
            nn.Conv2d(ch_in, depth, 3, padding=dilation, dilation=dilation)
            for dilation in (1, 2, 4, 8)
        ])
        self.attention = nn.Conv2d(depth * 4, 4, 1, groups=4, bias=False)
        self.conv_1x1_output = nn.Conv2d(depth * 6, out_channel, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        pooled = self.conv(self.pool(x))
        atrous = [conv(x) for conv in self.atrous_convs]
        weights = torch.sigmoid(self.attention(torch.cat(atrous, dim=1)))
        atrous = [branch * (1 + weights[:, i:i + 1]) for i, branch in enumerate(atrous)]
        return self.relu(self.conv_1x1_output(torch.cat([self.point_conv(x), *atrous, pooled], dim=1)))


class MCT(nn.Module):
    """Transformer branch of the MSAGHNet bottleneck (global self-attention).

    Every spatial position is one token. A learned position embedding and a
    class token are added; the class token is dropped at the end.
    """

    def __init__(self, *, image_size, dim, depth, heads, mlp_dim, dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()
        height, width = pair(image_size)
        self.to_patch_embedding = nn.Sequential(Rearrange('b c h w -> b (h w) c'), nn.Linear(dim, dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, height * width + 1, dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        trunc_normal_(self.pos_embedding, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.norm = nn.LayerNorm(dim)
        self.out = Rearrange('b (h w) c -> b c h w', h=height, w=width)

    def forward(self, x):
        x = self.to_patch_embedding(x)
        x = torch.cat([repeat(self.cls_token, '1 1 d -> b 1 d', b=x.shape[0]), x], dim=1)
        x = self.transformer(self.dropout(x + self.pos_embedding))
        return self.out(self.norm(x)[:, 1:])


class MSFAMCTHybridBottleneck(nn.Module):
    """MSFA and MCT in parallel, fused and added to the input tokens.

    (B, L, C) -> (B, L, C). The residual keeps the encoder feature available
    while the twelve randomly initialised transformer layers are still learning.
    """

    def __init__(self, img_size=224, dim=768):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.msfa = MSFA(ch_in=dim, out_channel=dim)
        self.mct = MCT(image_size=img_size // 32, dim=dim, depth=12, heads=16, mlp_dim=1024,
                       dim_head=64, dropout=0.1, emb_dropout=0.1)
        self.fusion = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, tokens):
        spatial = tokens_to_map(self.norm(tokens))
        fused = self.fusion(torch.cat([self.msfa(spatial), self.mct(spatial)], dim=1))
        return tokens + map_to_tokens(fused)


class MultiScaleTokenAggregation(nn.Module):
    """Add context from all encoder scales to the bottleneck tokens.

    Finer scales are averaged down to the bottleneck resolution. Bilinear
    interpolation would look at only four of the 64 source pixels at H/4.
    """

    def __init__(self, dims):
        super().__init__()
        self.projections = nn.ModuleList([nn.Linear(dim, dims[-1]) for dim in dims])
        self.fusion = nn.Linear(dims[-1] * len(dims), dims[-1])

    def forward(self, features):
        size = tokens_to_map(features[-1]).shape[2:]
        projected = [
            projection(map_to_tokens(F.adaptive_avg_pool2d(tokens_to_map(feature), size)))
            for projection, feature in zip(self.projections, features)
        ]
        return features[-1] + self.fusion(torch.cat(projected, dim=-1))


# ============================================================================
# SE-MSFE (Squeeze-and-Excitation Multi-Scale Feature Extraction) Components
# ============================================================================
# Adapted from components.py to work with EfficientNet encoder

class ChannelShuffle(nn.Module):
    """Channel Shuffle for SE-MSFE - adapted from components.py"""
    def __init__(self, groups=4):
        super(ChannelShuffle, self).__init__()
        self.groups = groups

    def forward(self, x):
        batch_size, num_channels, height, width = x.size()
        num_channels_per_group = num_channels // self.groups
        # Reshape input
        x = x.view(batch_size, self.groups, num_channels_per_group, height, width)
        # Transpose and reshape
        x = torch.transpose(x, 1, 2).contiguous()
        x = x.view(batch_size, -1, height, width)
        return x


class SEModule(nn.Module):
    """Squeeze-and-Excitation Module for SE-MSFE - adapted from components.py"""
    def __init__(self, channels, reduction=16):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        reduced = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, reduced, kernel_size=1, padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(reduced, channels, kernel_size=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input):
        x = self.avg_pool(input)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return input * x


class SE_MSFE(nn.Module):
    """
    SE-MSFE (Squeeze-and-Excitation Multi-Scale Feature Extraction) Module.
    Adapted from MSAGHNet paper (components.py) to replace a depthwise convolution.
    
    Architecture (from MSAGHNet paper Fig. 2):
    1. W_e: 3x3 conv + BN + ReLU
    2. Split to 5 branches:
       - con1: 1x1 conv (residual branch)
       - con3: 3x3 atrous conv (dilation=1) + 1x1
       - con5: 3x3 atrous conv (dilation=3) + 1x1
       - con7: 3x3 atrous conv (dilation=5) + 1x1
       - con9: 3x3 atrous conv (dilation=7) + 1x1
    3. Concat atrous branches (c3, c5, c7, c9) + channel shuffle
    4. Add residual (con1)
    5. SE block (global avg pool + FC-ReLU-FC-Sigmoid scale)
    """
    def __init__(self, ch_in, ch_out, use_groupnorm=False):
        super(SE_MSFE, self).__init__()
        
        # W_e: Initial projection (3x3 conv + BN + ReLU)
        norm_layer = get_norm_layer(ch_out, 'group') if use_groupnorm else nn.BatchNorm2d(ch_out)
        self.W_e = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1),
            norm_layer,
            nn.ReLU(inplace=True)
        )
        
        # Residual branch (1x1 conv)
        norm_layer_res = get_norm_layer(ch_out, 'group') if use_groupnorm else nn.BatchNorm2d(ch_out)
        self.con1 = nn.Sequential(
            nn.Conv2d(ch_out, ch_out, kernel_size=1, stride=1, padding=0),
            norm_layer_res,
            nn.ReLU(inplace=True)
        )
        
        # Multi-scale atrous branches (4 branches with dilations 1, 3, 5, 7)
        # Each branch: 3x3 atrous conv + 1x1 conv
        norm_layer_3 = get_norm_layer(ch_out // 4, 'group') if use_groupnorm else nn.BatchNorm2d(ch_out // 4)
        self.con3 = nn.Sequential(
            nn.Conv2d(ch_out, ch_out // 4, kernel_size=3, stride=1, padding=1, dilation=1),
            norm_layer_3,
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=1, stride=1),
            get_norm_layer(ch_out // 4, 'group') if use_groupnorm else nn.BatchNorm2d(ch_out // 4),
            nn.ReLU(inplace=True)
        )
        
        norm_layer_5 = get_norm_layer(ch_out // 4, 'group') if use_groupnorm else nn.BatchNorm2d(ch_out // 4)
        self.con5 = nn.Sequential(
            nn.Conv2d(ch_out, ch_out // 4, kernel_size=3, stride=1, padding=3, dilation=3),
            norm_layer_5,
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=1, stride=1),
            get_norm_layer(ch_out // 4, 'group') if use_groupnorm else nn.BatchNorm2d(ch_out // 4),
            nn.ReLU(inplace=True)
        )
        
        norm_layer_7 = get_norm_layer(ch_out // 4, 'group') if use_groupnorm else nn.BatchNorm2d(ch_out // 4)
        self.con7 = nn.Sequential(
            nn.Conv2d(ch_out, ch_out // 4, kernel_size=3, stride=1, padding=5, dilation=5),
            norm_layer_7,
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=1, stride=1),
            get_norm_layer(ch_out // 4, 'group') if use_groupnorm else nn.BatchNorm2d(ch_out // 4),
            nn.ReLU(inplace=True)
        )
        
        norm_layer_9 = get_norm_layer(ch_out // 4, 'group') if use_groupnorm else nn.BatchNorm2d(ch_out // 4)
        self.con9 = nn.Sequential(
            nn.Conv2d(ch_out, ch_out // 4, kernel_size=3, stride=1, padding=7, dilation=7),
            norm_layer_9,
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=1, stride=1),
            get_norm_layer(ch_out // 4, 'group') if use_groupnorm else nn.BatchNorm2d(ch_out // 4),
            nn.ReLU(inplace=True)
        )
        
        self.relu = nn.ReLU(inplace=True)
        self.shuffle = ChannelShuffle(4)
        self.se = SEModule(ch_out)

    def forward(self, x1):
        x1 = self.W_e(x1)
        c1 = self.con1(x1)  # Residual branch
        c3 = self.con3(x1)  # Dilation 1
        c5 = self.con5(x1)  # Dilation 3
        c7 = self.con7(x1)  # Dilation 5
        c9 = self.con9(x1)  # Dilation 7
        # Concat atrous branches, shuffle, add residual, then SE
        out = self.se(self.shuffle(torch.cat([c3, c5, c7, c9], dim=1)) + c1)
        return out


class _TimmEncoder(nn.Module):
    """ImageNet-pretrained timm backbone that returns its H/4 ... H/32 features.

    With ``with_stem_feature`` the H/2 feature is returned first as well.
    """

    def __init__(self, model_name, pretrained=True, with_stem_feature=False):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3, 4) if with_stem_feature else (1, 2, 3, 4),
        )
        channels = self.backbone.feature_info.channels()
        self.stem_channels = channels[0] if with_stem_feature else None
        self.stage_channels = channels[-4:]

    def new_modules(self):
        """Modules that were added to the backbone and are not pretrained."""
        return []

    def unfreeze_groups(self):
        """Backbone parts ordered from the deepest stage to the stem."""
        raise NotImplementedError

    def forward(self, x):
        return self.backbone(x)


class EfficientNetEncoder(_TimmEncoder):
    """EfficientNet encoder, optionally with SE-MSFE in its first stage.

    SE-MSFE replaces the depthwise convolution of the DepthwiseSeparableConv
    blocks, which timm only uses in the first stage (two blocks at H/2 for B4).
    The MBConv blocks of the later stages stay as they are: SE-MSFE uses
    standard convolutions on the expanded channels, which would multiply the
    parameter count there and discard most of the pretrained weights.
    """

    def __init__(self, model_name='tf_efficientnet_b4_ns', pretrained=True,
                 use_se_msfe=False, use_groupnorm=False, with_stem_feature=False):
        super().__init__(model_name, pretrained, with_stem_feature)
        if use_se_msfe:
            self._insert_se_msfe(use_groupnorm)

    def _insert_se_msfe(self, use_groupnorm):
        targets = [m for m in self.backbone.modules() if type(m).__name__ == 'DepthwiseSeparableConv']
        if not targets:
            raise ValueError("SE-MSFE needs DepthwiseSeparableConv blocks, but this backbone has none")
        for block in targets:
            conv = block.conv_dw
            se_msfe = SE_MSFE(conv.in_channels, conv.out_channels, use_groupnorm=use_groupnorm)
            se_msfe.W_e[0].stride = conv.stride
            block.conv_dw = se_msfe
        print(f"SE-MSFE replaces the depthwise convolution of {len(targets)} first-stage blocks")

    def new_modules(self):
        return [m for m in self.backbone.modules() if isinstance(m, SE_MSFE)]

    def unfreeze_groups(self):
        return list(self.backbone.blocks)[::-1] + [nn.ModuleList([self.backbone.conv_stem, self.backbone.bn1])]


class ResNet50Encoder(_TimmEncoder):
    """ResNet-50 encoder."""

    def __init__(self, model_name='resnet50', pretrained=True, with_stem_feature=False):
        super().__init__(model_name, pretrained, with_stem_feature)

    def unfreeze_groups(self):
        net = self.backbone
        return [net.layer4, net.layer3, net.layer2, net.layer1, nn.ModuleList([net.conv1, net.bn1])]


class SmartSkipConnectionTransformer(nn.Module):
    """Attention-based skip fusion.

    The encoder tokens (query) attend to the decoder tokens (key and value), so
    fine encoder detail is enriched with the semantic context of the decoder
    before both are concatenated and fused. The result is added to the decoder
    tokens.
    """

    def __init__(self, encoder_dim, decoder_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.align = nn.Sequential(
            nn.Linear(encoder_dim, decoder_dim),
            nn.LayerNorm(decoder_dim),
            nn.GELU(),
        )
        self.norm_context = nn.LayerNorm(decoder_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=decoder_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_attn = nn.LayerNorm(decoder_dim)
        self.dropout = nn.Dropout(dropout)
        self.fuse = nn.Sequential(
            nn.Linear(decoder_dim * 2, decoder_dim * 4),
            nn.LayerNorm(decoder_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(decoder_dim * 4, decoder_dim),
            nn.LayerNorm(decoder_dim),
        )

    def forward(self, encoder_tokens, decoder_tokens):
        skip = self.align(encoder_tokens)
        context = self.norm_context(decoder_tokens)
        # need_weights=False selects the memory-efficient attention kernels.
        # At H/4 the full attention matrix has 3136 x 3136 entries per head.
        attended, _ = self.attention(skip, context, context, need_weights=False)
        skip = self.norm_attn(skip + self.dropout(attended))
        return decoder_tokens + self.fuse(torch.cat([decoder_tokens, skip], dim=-1))


class SimpleSkipConnectionTransformer(nn.Module):
    """Project the encoder tokens, concatenate with the decoder tokens, fuse.

    The output feeds the residual path of the Swin blocks, so there is no
    activation after the last norm (a ReLU there would discard its negative half).
    """

    def __init__(self, encoder_dim, decoder_dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(encoder_dim, decoder_dim, bias=False),
            nn.LayerNorm(decoder_dim),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(decoder_dim * 2, decoder_dim, bias=False),
            nn.LayerNorm(decoder_dim),
        )

    def forward(self, encoder_tokens, decoder_tokens):
        return self.fuse(torch.cat([decoder_tokens, self.proj(encoder_tokens)], dim=-1))


class ContextBlock(nn.Module):
    """Global context block (GCNet): attention pooling and a channel-wise bias."""

    def __init__(self, inplanes, ratio):
        super().__init__()
        planes = int(inplanes * ratio)
        self.conv_mask = nn.Conv2d(inplanes, 1, kernel_size=1)
        self.channel_add_conv = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=1),
            nn.LayerNorm([planes, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes, inplanes, kernel_size=1),
        )

    def reset_parameters(self):
        # As in GCNet: a gentle attention mask, and a block that starts as identity.
        nn.init.kaiming_normal_(self.conv_mask.weight, mode='fan_in')
        nn.init.zeros_(self.conv_mask.bias)
        nn.init.zeros_(self.channel_add_conv[-1].weight)
        nn.init.zeros_(self.channel_add_conv[-1].bias)

    def forward(self, x):
        mask = self.conv_mask(x).flatten(2).softmax(dim=-1)                  # (B, 1, HW)
        context = torch.matmul(x.flatten(2), mask.transpose(1, 2))           # (B, C, 1)
        return x + self.channel_add_conv(context.unsqueeze(-1))


class CAMLayer(nn.Module):
    """Channel attention from max- and average-pooled descriptors."""

    def __init__(self, channel, reduction=8):
        super().__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, bias=False),
        )

    def forward(self, x):
        return x * torch.sigmoid(self.mlp(self.max_pool(x)) + self.mlp(self.avg_pool(x)))


class GCFFSkipConnectionTransformer(nn.Module):
    """Global Context Feature Fusion skip connection, adapted from MSAGHNet (Fig. 4).

    F = ReLU(W_e(encoder) + W_d(decoder)); output = psi(GC(F) + CA(F)) + W_e(encoder).
    """

    def __init__(self, encoder_dim, decoder_dim, use_groupnorm=False):
        super().__init__()
        norm_type = 'group' if use_groupnorm else 'batch'
        self.W_e = nn.Sequential(nn.Conv2d(encoder_dim, decoder_dim, 1), get_norm_layer(decoder_dim, norm_type))
        self.W_d = nn.Sequential(nn.Conv2d(decoder_dim, decoder_dim, 1), get_norm_layer(decoder_dim, norm_type))
        self.relu = nn.ReLU(inplace=True)
        self.gc = ContextBlock(decoder_dim, ratio=1. / 8.)
        self.ca = CAMLayer(decoder_dim)
        self.psi = nn.Sequential(nn.Conv2d(decoder_dim, decoder_dim, 1), nn.ReLU(inplace=True))

    def forward(self, encoder_tokens, decoder_tokens):
        encoder_map = self.W_e(tokens_to_map(encoder_tokens))
        decoder_map = self.W_d(tokens_to_map(decoder_tokens))
        fused = self.relu(encoder_map + decoder_map)
        return map_to_tokens(self.psi(self.gc(fused) + self.ca(fused)) + encoder_map)


class DetailFusion(nn.Module):
    """Fuse the encoder's H/2 feature into the full-resolution decoder feature.

    Without it nothing finer than H/4 reaches the head, while pen strokes are
    often thinner than four pixels.
    """

    def __init__(self, detail_channels, decoder_channels, hidden_channels=32, use_groupnorm=False):
        super().__init__()
        norm_type = 'group' if use_groupnorm else 'batch'
        self.proj = nn.Sequential(
            nn.Conv2d(detail_channels, hidden_channels, 1, bias=False),
            get_norm_layer(hidden_channels, norm_type),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_channels + hidden_channels, decoder_channels, 3, padding=1, bias=False),
            get_norm_layer(decoder_channels, norm_type),
            nn.ReLU(inplace=True),
        )

    def forward(self, detail, x):
        detail = F.interpolate(self.proj(detail), size=x.shape[2:], mode='bilinear', align_corners=False)
        return self.fuse(torch.cat([x, detail], dim=1))


class EfficientNetSwinUNet(nn.Module):
    """CNN encoder (EfficientNet or ResNet-50) with a Swin Transformer decoder.

    ``depths_decoder`` and ``num_heads`` are indexed by resolution stage, in the
    same order as in a Swin encoder: index 0 is H/4, 1 is H/8, 2 is H/16 and 3 is
    H/32. The decoder has blocks at stages 2, 1 and 0. Stage 3 is the bottleneck,
    which always has two blocks, so ``depths_decoder[3]`` only affects the
    stochastic depth schedule.
    """

    def __init__(self, img_size=224, num_classes=6, efficientnet_model='tf_efficientnet_b4_ns',
                 encoder_type='efficientnet', pretrained=True, embed_dim=96, depths_decoder=(2, 2, 2, 2),
                 num_heads=(3, 6, 12, 24), window_size=7, mlp_ratio=4.,
                 qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0.1, norm_layer=nn.LayerNorm, use_checkpoint=False,
                 use_deep_supervision=False, fusion_method='simple', use_bottleneck=False,
                 adapter_mode='external', use_multiscale_agg=False, use_groupnorm=False,
                 use_se_msfe=False, use_msfa_mct_bottleneck=False, use_detail_branch=False):
        super().__init__()

        if fusion_method not in FUSION_METHODS:
            raise ValueError(f"Unknown fusion_method '{fusion_method}', expected one of {FUSION_METHODS}")
        if adapter_mode not in ADAPTER_MODES:
            raise ValueError(f"Unknown adapter_mode '{adapter_mode}', expected one of {ADAPTER_MODES}")
        if encoder_type not in ENCODER_TYPES:
            raise ValueError(f"Unknown encoder_type '{encoder_type}', expected one of {ENCODER_TYPES}")
        if img_size % 32 != 0:
            raise ValueError(f"img_size must be divisible by 32, got {img_size}")
        if not use_bottleneck and (use_multiscale_agg or use_msfa_mct_bottleneck):
            raise ValueError("Multi-scale aggregation and the MSFA+MCT bottleneck need use_bottleneck=True")
        if use_se_msfe and encoder_type != 'efficientnet':
            raise ValueError("SE-MSFE is only available for the EfficientNet encoder")

        self.num_classes = num_classes
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.encoder_type = encoder_type
        self.use_deep_supervision = use_deep_supervision
        self.fusion_method = fusion_method
        self.use_bottleneck = use_bottleneck
        self.adapter_mode = adapter_mode
        self.use_multiscale_agg = use_multiscale_agg
        self.use_groupnorm = use_groupnorm
        self.use_se_msfe = use_se_msfe
        self.use_msfa_mct_bottleneck = use_msfa_mct_bottleneck
        self.use_detail_branch = use_detail_branch
        self.encoder_frozen = False
        self.num_layers = 4

        depths_decoder = list(depths_decoder)
        num_heads = list(num_heads)
        norm_type = 'group' if use_groupnorm else 'batch'

        # Encoder
        if encoder_type == 'resnet50':
            self.encoder = ResNet50Encoder(pretrained=pretrained, with_stem_feature=use_detail_branch)
        else:
            self.encoder = EfficientNetEncoder(
                model_name=efficientnet_model, pretrained=pretrained, use_se_msfe=use_se_msfe,
                use_groupnorm=use_groupnorm, with_stem_feature=use_detail_branch,
            )

        # Swin-T: [96, 192, 384, 768], Swin-B: [128, 256, 512, 1024]
        self.decoder_dims = [embed_dim * 2 ** i for i in range(4)]
        resolutions = [img_size // 2 ** (i + 2) for i in range(4)]

        # Adapters: CNN feature maps -> transformer tokens
        self.feature_adapters = None
        self.streaming_proj = None
        if adapter_mode == 'external':
            self.feature_adapters = nn.ModuleList([
                CNNFeatureAdapter(self.encoder.stage_channels[i], self.decoder_dims[i],
                                  resolutions[i], use_groupnorm=use_groupnorm)
                for i in range(4)
            ])
        else:
            self.streaming_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(self.encoder.stage_channels[i], self.decoder_dims[i], kernel_size=1, bias=False),
                    get_norm_layer(self.decoder_dims[i], 'group') if use_groupnorm else nn.Identity(),
                    nn.GELU(),
                )
                for i in range(4)
            ])

        # One stochastic depth schedule for all stages, increasing with depth as in Swin
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))]
        swin_kwargs = dict(
            window_size=window_size, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, norm_layer=norm_layer, use_checkpoint=use_checkpoint,
        )

        # Bottleneck at H/32
        bottleneck_dim = self.decoder_dims[-1]
        self.multiscale_agg = MultiScaleTokenAggregation(self.decoder_dims) if use_multiscale_agg else None
        self.bottleneck_layer = None
        if use_msfa_mct_bottleneck:
            self.bottleneck_layer = MSFAMCTHybridBottleneck(img_size=img_size, dim=bottleneck_dim)
        elif use_bottleneck:
            self.bottleneck_layer = BasicLayer(
                dim=bottleneck_dim, input_resolution=(resolutions[3], resolutions[3]), depth=2,
                num_heads=num_heads[3], drop_path=(dpr * 2)[-2:], **swin_kwargs)
        self.norm = norm_layer(bottleneck_dim)

        # Decoder: layers_up[0] only upsamples, layers_up[1..3] work at H/16, H/8, H/4
        self.layers_up = nn.ModuleList([
            PatchExpand((resolutions[3], resolutions[3]), dim=bottleneck_dim, dim_scale=2, norm_layer=norm_layer)
        ])
        self.skip_connections = nn.ModuleList()
        for stage in (2, 1, 0):
            dim = self.decoder_dims[stage]
            first_block = sum(depths_decoder[:stage])
            self.skip_connections.append(self._create_skip_connection(dim, num_heads[stage]))
            self.layers_up.append(BasicLayer_up(
                dim=dim, input_resolution=(resolutions[stage], resolutions[stage]), depth=depths_decoder[stage],
                num_heads=num_heads[stage], drop_path=dpr[first_block:first_block + depths_decoder[stage]],
                upsample=PatchExpand if stage > 0 else None, **swin_kwargs))
        self.norm_up = norm_layer(embed_dim)

        # Head
        self.up = FinalPatchExpand_X4(
            input_resolution=(resolutions[0], resolutions[0]), dim_scale=4, dim=embed_dim)
        self.final_proj = nn.Sequential(
            nn.Conv2d(embed_dim, 64, kernel_size=3, padding=1, bias=False),
            get_norm_layer(64, norm_type),
            nn.ReLU(inplace=True),
        )
        self.detail_fusion = None
        if use_detail_branch:
            self.detail_fusion = DetailFusion(self.encoder.stem_channels, 64, use_groupnorm=use_groupnorm)
        self.output = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            get_norm_layer(64, norm_type),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(64, num_classes, 1),
        )

        # Deep supervision: one classifier per decoder stage, at H/16, H/8 and H/4
        self.aux_norms = None
        self.aux_heads = None
        if use_deep_supervision:
            aux_dims = [self.decoder_dims[stage] for stage in (2, 1, 0)]
            self.aux_norms = nn.ModuleList([norm_layer(dim) for dim in aux_dims])
            self.aux_heads = nn.ModuleList([nn.Conv2d(dim, num_classes, 3, padding=1) for dim in aux_dims])

        self._initialize_weights()

    def _create_skip_connection(self, dim, num_heads):
        if self.fusion_method == 'fourier':
            return FourierFeatureFusion(in_dim1=dim, in_dim2=dim, out_dim=dim)
        if self.fusion_method == 'smart':
            return SmartSkipConnectionTransformer(encoder_dim=dim, decoder_dim=dim, num_heads=num_heads)
        if self.fusion_method == 'gcff':
            return GCFFSkipConnectionTransformer(encoder_dim=dim, decoder_dim=dim, use_groupnorm=self.use_groupnorm)
        return SimpleSkipConnectionTransformer(encoder_dim=dim, decoder_dim=dim)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _initialize_weights(self):
        """Initialise everything except the pretrained encoder.

        ``self.apply`` must not be used here: it would also reset the ImageNet
        weights of ``self.encoder``.
        """
        for name, child in self.named_children():
            if name != 'encoder':
                child.apply(self._init_weights)
        for module in self.encoder.new_modules():
            module.apply(self._init_weights)

        for module in self.modules():
            if isinstance(module, ContextBlock):
                module.reset_parameters()

        # Start the classifiers close to a uniform prediction.
        classifiers = [self.output[-1]] + (list(self.aux_heads) if self.aux_heads is not None else [])
        for classifier in classifiers:
            nn.init.normal_(classifier.weight, std=0.01)
            nn.init.zeros_(classifier.bias)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Freezing
    # ------------------------------------------------------------------
    def _new_encoder_parameter_ids(self):
        return {id(p) for module in self.encoder.new_modules() for p in module.parameters()}

    def pretrained_encoder_parameters(self):
        """Encoder parameters that come from ImageNet pretraining."""
        new = self._new_encoder_parameter_ids()
        return [p for p in self.encoder.parameters() if id(p) not in new]

    def freeze_encoder(self):
        """Freeze the pretrained encoder; adapters and SE-MSFE keep learning.

        Those parts are randomly initialised, so freezing them would leave the
        decoder to learn from a fixed random projection.
        """
        for param in self.pretrained_encoder_parameters():
            param.requires_grad = False
        self.encoder_frozen = True
        self.train(self.training)
        print("Encoder frozen (pretrained backbone only)")

    def unfreeze_encoder(self):
        """Unfreeze the encoder for fine-tuning."""
        for param in self.encoder.parameters():
            param.requires_grad = True
        self.encoder_frozen = False
        self.train(self.training)
        print("Encoder unfrozen")

    def unfreeze_layer_by_layer(self, layer_idx):
        """Unfreeze one encoder stage; index 0 is the deepest stage."""
        groups = self.encoder.unfreeze_groups()
        if not 0 <= layer_idx < len(groups):
            raise IndexError(f"layer_idx must be in [0, {len(groups) - 1}], got {layer_idx}")
        for param in groups[layer_idx].parameters():
            param.requires_grad = True
        self.encoder_frozen = not all(p.requires_grad for p in self.encoder.parameters())
        self.train(self.training)
        print(f"Unfroze encoder stage {layer_idx} (counted from the deepest)")

    def train(self, mode=True):
        super().train(mode)
        if mode and self.encoder_frozen:
            # Frozen BatchNorm layers must not update their running statistics.
            for module in self.encoder.modules():
                own_params = list(module.parameters(recurse=False))
                if own_params and not any(p.requires_grad for p in own_params):
                    module.eval()
        return self

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def encode(self, x):
        """Return (H/2 feature or None, list of four CNN features)."""
        features = list(self.encoder(x))
        stem = features.pop(0) if self.use_detail_branch else None
        return stem, features

    def adapt(self, features):
        """CNN feature maps -> tokens with the decoder dimensions."""
        if self.adapter_mode == 'external':
            return [adapter(feature) for adapter, feature in zip(self.feature_adapters, features)]
        return [map_to_tokens(proj(feature)) for proj, feature in zip(self.streaming_proj, features)]

    def bottleneck(self, tokens):
        x = tokens[-1] if self.multiscale_agg is None else self.multiscale_agg(tokens)
        if self.bottleneck_layer is not None:
            x = self.bottleneck_layer(x)
        return self.norm(x)

    def decode(self, x, tokens):
        """Return the H/4 decoder tokens and the features for deep supervision."""
        aux_features = []
        x = self.layers_up[0](x)
        for i, skip_connection in enumerate(self.skip_connections):
            layer = self.layers_up[i + 1]
            x = skip_connection(tokens[2 - i], x)
            x = layer.forward_blocks(x)
            aux_features.append(x)
            if layer.upsample is not None:
                x = layer.upsample(x)
        return self.norm_up(x), aux_features

    def head(self, x, stem=None):
        x = self.final_proj(tokens_to_map(self.up(x)))
        if self.detail_fusion is not None:
            x = self.detail_fusion(stem, x)
        return self.output(x)

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        stem, features = self.encode(x)
        tokens = self.adapt(features)
        x, aux_features = self.decode(self.bottleneck(tokens), tokens)
        logits = self.head(x, stem)

        if self.use_deep_supervision:
            return logits, self.process_aux_outputs(aux_features)
        return logits

    def process_aux_outputs(self, aux_features):
        """Auxiliary logits at H/16, H/8 and H/4; the loss downsamples the labels."""
        return [
            head(tokens_to_map(norm(feature)))
            for head, norm, feature in zip(self.aux_heads, self.aux_norms, aux_features)
        ]


MODEL_OPTIONS = (
    'img_size', 'num_classes', 'efficientnet_model', 'encoder_type', 'pretrained', 'embed_dim',
    'depths_decoder', 'num_heads', 'window_size', 'drop_rate', 'drop_path_rate', 'use_checkpoint',
    'use_deep_supervision', 'fusion_method', 'use_bottleneck', 'adapter_mode', 'use_multiscale_agg',
    'use_groupnorm', 'use_se_msfe', 'use_msfa_mct_bottleneck', 'use_detail_branch',
)


def create_model(config):
    """Create the model from a dict with any of ``MODEL_OPTIONS``; the rest keep their defaults."""
    return EfficientNetSwinUNet(**{key: config[key] for key in MODEL_OPTIONS if key in config})


class ProgressiveTrainer:
    """Freezing schedule: decoder first, then stage by stage, then everything."""

    def __init__(self, model, optimizer_config):
        self.model = model
        self.optimizer_config = optimizer_config
        self.phase = 0

    def get_optimizer(self):
        """Optimizer over the parameters that are trainable in the current phase."""
        return torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.optimizer_config['lr'],
            weight_decay=self.optimizer_config['weight_decay'],
        )

    def start_phase_0(self):
        print("=== Phase 0: Training decoder with frozen encoder ===")
        self.model.freeze_encoder()
        self.phase = 0

    def start_phase_1(self, layer_idx=0):
        print(f"=== Phase 1: Progressive unfreezing - Layer {layer_idx} ===")
        self.model.unfreeze_layer_by_layer(layer_idx)
        self.phase = 1

    def start_phase_2(self):
        print("=== Phase 2: Fine-tuning entire model ===")
        self.model.unfreeze_encoder()
        self.phase = 2

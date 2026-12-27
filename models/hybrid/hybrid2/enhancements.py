"""Optional enhancement modules for Hybrid2 decoders.

The Swin encoder and the decoder definitions live in ``components.py``. This
module owns the reusable attention, skip-fusion, positional and aggregation
building blocks that the decoders are assembled from.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


FUSION_METHODS = ('simple', 'smart', 'fourier')


def resolve_fusion_method(fusion_method='simple', use_smart_skip=False):
    """Turn the two skip-connection options into one decision.

    ``use_smart_skip`` is the older flag. It selects smart skips when no other
    fusion method was asked for; an explicit 'fourier' wins over it.
    """
    fusion_method = (fusion_method or 'simple').lower()
    if fusion_method not in FUSION_METHODS:
        raise ValueError(f"Unknown fusion_method '{fusion_method}', expected one of {FUSION_METHODS}")
    if use_smart_skip:
        if fusion_method == 'simple':
            return 'smart'
        if fusion_method == 'fourier':
            print("[Hybrid2] --use_smart_skip is ignored because fusion_method='fourier' was requested")
    return fusion_method


def get_norm_layer(channels, norm_type='group', num_groups=32):
    if norm_type == 'group':
        num_groups = min(num_groups, channels)
        while channels % num_groups != 0:
            num_groups -= 1
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels)
    return nn.BatchNorm2d(channels)


def resize_to(x, size):
    """Resize a feature map, averaging when shrinking.

    Bilinear interpolation only looks at four source pixels, so shrinking
    56x56 -> 7x7 with it would ignore most of the feature map.
    """
    size = tuple(size)
    height, width = x.shape[2:]
    if (height, width) == size:
        return x
    if height >= size[0] and width >= size[1]:
        if height % size[0] == 0 and width % size[1] == 0:
            return F.avg_pool2d(x, (height // size[0], width // size[1]))
        return F.adaptive_avg_pool2d(x, size)
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class ImprovedChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced_channels = max(8, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attention = self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))
        return x * attention


class ImprovedSpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        pooled = torch.cat([
            torch.mean(x, dim=1, keepdim=True),
            torch.amax(x, dim=1, keepdim=True),
        ], dim=1)
        return x * self.sigmoid(self.conv(pooled))


class ImprovedCBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_attention = ImprovedChannelAttention(channels, reduction)
        self.spatial_attention = ImprovedSpatialAttention()

    def forward(self, x):
        return self.spatial_attention(self.channel_attention(x))


class _SkipConnection(nn.Module):
    """Shared part of the skip connections: align the encoder feature."""

    def __init__(self, encoder_channels, decoder_channels, use_groupnorm=True):
        super().__init__()
        self.norm_type = 'group' if use_groupnorm else 'batch'
        self.proj = nn.Sequential(
            nn.Conv2d(encoder_channels, decoder_channels, 1, bias=False),
            get_norm_layer(decoder_channels, self.norm_type),
            nn.ReLU(inplace=True),
        )

    def align(self, encoder_feat, decoder_feat):
        return resize_to(self.proj(encoder_feat), decoder_feat.shape[2:])


class SimpleSkipConnection(_SkipConnection):
    """Concatenate the encoder and decoder features, then convolve."""

    def __init__(self, encoder_channels, decoder_channels, use_groupnorm=True):
        super().__init__(encoder_channels, decoder_channels, use_groupnorm)
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_channels * 2, decoder_channels, 3, padding=1, bias=False),
            get_norm_layer(decoder_channels, self.norm_type),
            nn.ReLU(inplace=True),
        )

    def forward(self, encoder_feat, decoder_feat):
        return self.fuse(torch.cat([decoder_feat, self.align(encoder_feat, decoder_feat)], dim=1))


class ImprovedSmartSkipConnection(SimpleSkipConnection):
    """Simple skip connection whose encoder feature is first filtered by CBAM."""

    def __init__(self, encoder_channels, decoder_channels, use_groupnorm=True):
        super().__init__(encoder_channels, decoder_channels, use_groupnorm)
        self.attention = ImprovedCBAM(decoder_channels)

    def forward(self, encoder_feat, decoder_feat):
        skip_feat = self.attention(self.align(encoder_feat, decoder_feat))
        return self.fuse(torch.cat([decoder_feat, skip_feat], dim=1))


class FourierSkipConnection(_SkipConnection):
    """Fuse the encoder and decoder features in the frequency domain.

    Magnitudes are blended with a learned weight per channel. The phase is that
    of the blended complex spectrum. Phase *angles* must not be averaged: they
    wrap around at +-pi, so the mean of +179 and -179 degrees would come out as
    0 instead of 180.
    """

    def __init__(self, encoder_channels, decoder_channels, use_groupnorm=True, eps=1e-3):
        super().__init__(encoder_channels, decoder_channels, use_groupnorm)
        self.eps = eps
        self.mix_logit = nn.Parameter(torch.zeros(1, decoder_channels, 1, 1))  # sigmoid(0) = 0.5
        self.fusion_proj = nn.Sequential(
            nn.Conv2d(decoder_channels, decoder_channels, 3, padding=1, bias=False),
            get_norm_layer(decoder_channels, self.norm_type),
            nn.ReLU(inplace=True),
        )

    def fuse_spectra(self, encoder_feat, decoder_feat):
        size = decoder_feat.shape[2:]
        # FFTs are not supported (or not accurate) in half precision.
        with torch.autocast(device_type=decoder_feat.device.type, enabled=False):
            # Real/imaginary pairs instead of complex abs(): abs() has no finite
            # gradient bound at 0, and the eps below keeps it smooth there.
            weight = torch.sigmoid(self.mix_logit.float()).unsqueeze(-1)
            decoder_fft = torch.view_as_real(torch.fft.rfft2(decoder_feat.float(), norm='ortho'))
            encoder_fft = torch.view_as_real(torch.fft.rfft2(encoder_feat.float(), norm='ortho'))
            blended = weight * decoder_fft + (1 - weight) * encoder_fft
            magnitude = weight * self._abs(decoder_fft) + (1 - weight) * self._abs(encoder_fft)
            fused_fft = blended * (magnitude / self._abs(blended))
            return torch.fft.irfft2(torch.view_as_complex(fused_fft.contiguous()), s=size, norm='ortho')

    def _abs(self, spectrum):
        return (spectrum.pow(2).sum(dim=-1, keepdim=True) + self.eps ** 2).sqrt()

    def forward(self, encoder_feat, decoder_feat):
        fused = self.fuse_spectra(self.align(encoder_feat, decoder_feat), decoder_feat)
        return self.fusion_proj(fused.to(decoder_feat.dtype))


def create_skip_connection(fusion_method, encoder_channels, decoder_channels, use_groupnorm=True):
    """The only place where a fusion method is mapped to a module."""
    skip_class = {
        'simple': SimpleSkipConnection,
        'smart': ImprovedSmartSkipConnection,
        'fourier': FourierSkipConnection,
    }[fusion_method]
    return skip_class(encoder_channels, decoder_channels, use_groupnorm=use_groupnorm)


class PositionalEmbedding2D(nn.Module):
    def __init__(self, channels, height, width):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, channels, height, width) * 0.02)

    def forward(self, x):
        return x + resize_to(self.pos_embed, x.shape[2:])


class MultiScaleAggregation(nn.Module):
    """Add context from all encoder stages to the deepest feature.

    Every stage is projected to ``hidden_channels``, averaged down to the
    resolution of the deepest stage, and fused. The result is added to the
    deepest feature, so the pretrained stage-4 representation is kept instead
    of being squeezed through the aggregation.
    """

    def __init__(self, encoder_channels_list, hidden_channels=256, use_groupnorm=True):
        super().__init__()
        norm_type = 'group' if use_groupnorm else 'batch'
        out_channels = encoder_channels_list[-1]
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, hidden_channels, 1, bias=False),
                get_norm_layer(hidden_channels, norm_type),
                nn.ReLU(inplace=True),
            )
            for channels in encoder_channels_list
        ])
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_channels * len(encoder_channels_list), out_channels, 1, bias=False),
            get_norm_layer(out_channels, norm_type),
        )

    def forward(self, features_list):
        deepest = features_list[-1]
        projected = [
            resize_to(projection(feature), deepest.shape[2:])
            for feature, projection in zip(features_list, self.projections)
        ]
        return deepest + self.fusion(torch.cat(projected, dim=1))


class CrossAttentionBottleneck(nn.Module):
    """Decoder tokens (query) attend to the encoder tokens (key and value)."""

    def __init__(self, decoder_dim, encoder_dim, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=decoder_dim,
            num_heads=num_heads,
            kdim=encoder_dim,
            vdim=encoder_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(decoder_dim)
        self.norm2 = nn.LayerNorm(decoder_dim)
        hidden_dim = int(decoder_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(decoder_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, decoder_dim),
            nn.Dropout(dropout),
        )

    def forward(self, decoder_feat, encoder_tokens):
        batch, channels, height, width = decoder_feat.shape
        tokens = decoder_feat.flatten(2).transpose(1, 2)
        attention, _ = self.cross_attn(tokens, encoder_tokens, encoder_tokens, need_weights=False)
        tokens = self.norm1(tokens + attention)
        tokens = self.norm2(tokens + self.ffn(tokens))
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)


class DetailBranch(nn.Module):
    """Fuse half-resolution image detail into the decoder.

    The first Swin stage works on 4x4 patches, so nothing finer than stride 4
    reaches the decoder otherwise, while pen strokes are often thinner than
    that. A small convolutional stem supplies stride-2 features.
    """

    def __init__(self, decoder_channels, stem_channels=32, in_chans=3, use_groupnorm=True):
        super().__init__()
        norm_type = 'group' if use_groupnorm else 'batch'
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, stem_channels, 3, stride=2, padding=1, bias=False),
            get_norm_layer(stem_channels, norm_type),
            nn.ReLU(inplace=True),
            nn.Conv2d(stem_channels, stem_channels, 3, padding=1, bias=False),
            get_norm_layer(stem_channels, norm_type),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_channels + stem_channels, decoder_channels, 3, padding=1, bias=False),
            get_norm_layer(decoder_channels, norm_type),
            nn.ReLU(inplace=True),
        )

    def forward(self, image, decoder_feat):
        return self.fuse(torch.cat([decoder_feat, self.stem(image)], dim=1))


__all__ = [
    'CrossAttentionBottleneck', 'DetailBranch', 'FourierSkipConnection', 'ImprovedCBAM',
    'ImprovedChannelAttention', 'ImprovedSmartSkipConnection', 'ImprovedSpatialAttention',
    'MultiScaleAggregation', 'PositionalEmbedding2D', 'SimpleSkipConnection',
    'create_skip_connection', 'get_norm_layer', 'resize_to', 'resolve_fusion_method',
]

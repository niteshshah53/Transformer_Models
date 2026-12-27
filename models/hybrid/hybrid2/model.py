"""
Hybrid2 model: Swin Transformer encoder, Swin bottleneck and a CNN decoder.
"""

import torch.nn as nn

from .components import (
    SwinEncoder,
    SimpleDecoder,
    ResNet50Decoder,
    EfficientNetB4Decoder
)


class Hybrid2Baseline(nn.Module):
    """Swin encoder followed by one of the CNN decoders."""

    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.num_classes = decoder.num_classes
        self.img_size = decoder.img_size

    def forward(self, x):
        return self.decoder(self.encoder(x), image=x)

    def get_model_info(self):
        """Get comprehensive model information."""
        return {
            'model_type': 'Hybrid2Baseline',
            'num_classes': self.num_classes,
            'img_size': self.img_size,
            'decoder': self.decoder.get_model_info(),
            'total_params': sum(p.numel() for p in self.parameters()),
            'trainable_params': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }


DECODERS = {
    'simple': SimpleDecoder,
    'resnet50': ResNet50Decoder,
    'efficientnet-b4': EfficientNetB4Decoder,
}


def create_hybrid2_baseline(num_classes=6, img_size=224, decoder='simple',
                           efficientnet_variant='b4',
                           use_deep_supervision=False, use_cbam=False,
                           use_smart_skip=False, use_cross_attn=False,
                           use_multiscale_agg=False, use_groupnorm=True,
                           use_pos_embed=True, use_detail_branch=False,
                           fusion_method='simple',
                           encoder_embed_dim=96,
                           encoder_depths=(2, 2, 2, 2),
                           encoder_num_heads=(3, 6, 12, 24),
                           encoder_window_size=7,
                           encoder_drop_path_rate=0.1,
                           use_checkpoint=False):
    """
    Create a Hybrid2 model with a configurable decoder and enhancements.

    Args:
        decoder: 'simple', 'EfficientNet-B4' or 'ResNet50'
        efficientnet_variant: channel widths of the 'simple' decoder ('b0' or 'b4')
        fusion_method: skip fusion - 'simple', 'smart' or 'fourier'
        use_smart_skip: older spelling of fusion_method='smart'
        use_detail_branch: add stride-2 image features to the last decoder stage
        encoder_*: Swin encoder settings, normally read from the config file
        use_checkpoint: gradient checkpointing in the encoder (less memory, slower)
    """
    # Everything needed to build the same model again. Stored in checkpoints for test.py.
    model_config = dict(
        num_classes=num_classes, img_size=img_size, decoder=decoder,
        efficientnet_variant=efficientnet_variant, use_deep_supervision=use_deep_supervision,
        use_cbam=use_cbam, use_smart_skip=use_smart_skip, use_cross_attn=use_cross_attn,
        use_multiscale_agg=use_multiscale_agg, use_groupnorm=use_groupnorm,
        use_pos_embed=use_pos_embed, use_detail_branch=use_detail_branch, fusion_method=fusion_method,
        encoder_embed_dim=encoder_embed_dim, encoder_depths=list(encoder_depths),
        encoder_num_heads=list(encoder_num_heads), encoder_window_size=encoder_window_size,
        encoder_drop_path_rate=encoder_drop_path_rate,
    )

    encoder = SwinEncoder(
        img_size=img_size,
        patch_size=4,
        in_chans=3,
        embed_dim=encoder_embed_dim,
        depths=list(encoder_depths),
        num_heads=list(encoder_num_heads),
        window_size=encoder_window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_path_rate=encoder_drop_path_rate,
        norm_layer=nn.LayerNorm,
        ape=False,
        patch_norm=True,
        use_checkpoint=use_checkpoint
    )

    decoder_key = decoder.lower().replace('_', '-')
    if decoder_key not in DECODERS:
        raise ValueError(f"Unknown decoder '{decoder}', expected one of {sorted(DECODERS)}")
    decoder_kwargs = {'efficientnet_variant': efficientnet_variant} if decoder_key == 'simple' else {}

    decoder_module = DECODERS[decoder_key](
        encoder_channels=encoder.get_channels(),
        num_classes=num_classes,
        use_deep_supervision=use_deep_supervision,
        use_cbam=use_cbam,
        use_smart_skip=use_smart_skip,
        use_cross_attn=use_cross_attn,
        use_multiscale_agg=use_multiscale_agg,
        use_groupnorm=use_groupnorm,
        use_pos_embed=use_pos_embed,
        use_detail_branch=use_detail_branch,
        fusion_method=fusion_method,
        bottleneck_num_heads=encoder_num_heads[-1],
        bottleneck_window_size=encoder_window_size,
        img_size=img_size,
        **decoder_kwargs
    )

    model = Hybrid2Baseline(encoder, decoder_module)
    model.model_config = model_config
    return model

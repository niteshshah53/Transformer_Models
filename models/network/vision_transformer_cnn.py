#!/usr/bin/env python3
"""
Hybrid-1 wrapper: builds EfficientNetSwinUNet from the config file and loads
pretrained Swin weights into its decoder.
"""

import os
import sys

import torch.nn as nn

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), '../../common'))

from cnn_transformer import create_model
from utils.pretrained import (
    is_checkpoint_configured,
    load_checkpoint_file,
    load_matching_weights,
    load_transfer_weights,
    resolve_checkpoint_path,
    swin_encoder_state,
    swin_geometry,
    weights_of,
)

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../common/configs')


def swin_state_for_decoder(state, use_bottleneck):
    """Rename Swin encoder weights to the decoder stage with the same resolution.

    =============  ==========  ============================
    Swin encoder   resolution  Hybrid-1
    =============  ==========  ============================
    layers.0       H/4         layers_up.3
    layers.1       H/8         layers_up.2
    layers.2       H/16        layers_up.1
    layers.3       H/32        bottleneck_layer, then norm
    =============  ==========  ============================

    ``layers_up.0`` is only a patch expanding layer, so stage 3 fits nowhere
    but in the bottleneck.
    """
    targets = {'layers.0.': 'layers_up.3.', 'layers.1.': 'layers_up.2.', 'layers.2.': 'layers_up.1.'}
    if use_bottleneck:
        targets['layers.3.'] = 'bottleneck_layer.'
    renamed = {}
    for key, value in state.items():
        for source, target in targets.items():
            # Patch merging has no counterpart in the decoder.
            if key.startswith(source + 'blocks.'):
                renamed[target + key[len(source):]] = value
        if use_bottleneck and key.startswith('norm.'):
            renamed[key] = value
    return renamed


def old_hybrid1_state(state):
    """Swin blocks of a Hybrid-1 checkpoint from before the model was corrected.

    Its fusion modules no longer exist, and its encoder did not start from the
    ImageNet weights, so only the Swin blocks are used. In these files the third
    entry of the Swin depths (18 blocks in Swin-Base) sits at H/8 instead of H/16.

    Returns (state, geometry), or None for any other checkpoint.
    """
    state = {key[len('model.'):]: value for key, value in state.items() if key.startswith('model.')}
    if 'layers_up.1.blocks.0.norm1.weight' not in state:
        return None
    depths, num_heads = [], []
    for prefix in ('layers_up.3', 'layers_up.2', 'layers_up.1', 'bottleneck_layer'):
        blocks = {key.split('.blocks.')[1].split('.')[0] for key in state if key.startswith(prefix + '.blocks.')}
        table = state.get(f'{prefix}.blocks.0.attn.relative_position_bias_table')
        depths.append(len(blocks) or 2)
        num_heads.append(table.shape[1] if table is not None else 2 * num_heads[-1])
    geometry = {'embed_dim': state['layers_up.3.blocks.0.norm1.weight'].shape[0],
                'depths': depths, 'num_heads': num_heads}
    blocks = {key: value for key, value in state.items()
              if '.blocks.' in key and key.startswith(('layers_up.', 'bottleneck_layer.'))
              and not key.endswith(('relative_position_index', 'attn_mask'))}
    return blocks, geometry


class CNNTransformerUnet(nn.Module):
    """CNN encoder with a Swin decoder, configured from a yacs config and flags.

    Args:
        config: configuration node, or None for Swin-Tiny decoder defaults
        decoder_depths: blocks per resolution stage [H/4, H/8, H/16, H/32]; overrides the config
        model_config: complete model options as stored in a checkpoint. When given,
            everything else is ignored and no pretrained weights are looked up.

    ``MODEL.PRETRAIN_CKPT`` may be a Swin checkpoint (its encoder stages go into
    the decoder stages of the same resolution) or a Hybrid-1 checkpoint that was
    trained on another dataset. Embed_dim, depths and heads are read from it,
    because its weights only fit a decoder of the same size.
    """

    def __init__(self, config=None, img_size=224, num_classes=6, use_deep_supervision=False,
                 fusion_method='simple', use_bottleneck=False, adapter_mode='external',
                 use_multiscale_agg=False, use_groupnorm=False, encoder_type='efficientnet',
                 use_se_msfe=False, use_msfa_mct_bottleneck=False, use_detail_branch=False,
                 decoder_depths=None, model_config=None):
        super().__init__()
        self._load_pretrained = None

        if model_config is None:
            model_config = {
                'img_size': img_size,
                'num_classes': num_classes,
                'encoder_type': encoder_type,
                'use_deep_supervision': use_deep_supervision,
                'fusion_method': fusion_method,
                'use_bottleneck': use_bottleneck,
                'adapter_mode': adapter_mode,
                'use_multiscale_agg': use_multiscale_agg,
                'use_groupnorm': use_groupnorm,
                'use_se_msfe': use_se_msfe,
                'use_msfa_mct_bottleneck': use_msfa_mct_bottleneck,
                'use_detail_branch': use_detail_branch,
                **self._options_from_config(config),
            }
            if decoder_depths is not None and self._load_pretrained is None:
                model_config['depths_decoder'] = list(decoder_depths)

        self.model = create_model(model_config)
        # Stored in checkpoints. The weights come from there, so ImageNet weights are not needed again.
        self.model_config = {**model_config, 'pretrained': False, 'use_checkpoint': False}
        self.num_classes = model_config['num_classes']
        self.img_size = model_config['img_size']
        self._print_summary(model_config)

    def _options_from_config(self, config):
        if config is None:
            return {}
        swin, encoder = config.MODEL.SWIN, config.MODEL.ENCODER
        options = {
            'efficientnet_model': encoder.EFFICIENTNET_MODEL,
            'pretrained': encoder.PRETRAINED,
            'embed_dim': swin.EMBED_DIM,
            'depths_decoder': list(swin.DECODER_DEPTHS),
            'num_heads': list(swin.NUM_HEADS),
            'window_size': swin.WINDOW_SIZE,
            'drop_path_rate': config.MODEL.DROP_PATH_RATE,
            'use_checkpoint': config.TRAIN.USE_CHECKPOINT,
        }
        if is_checkpoint_configured(config.MODEL.PRETRAIN_CKPT):
            path = resolve_checkpoint_path(config.MODEL.PRETRAIN_CKPT, CONFIG_DIR)
            geometry = self._read_pretrained(path)
            options['embed_dim'] = geometry['embed_dim']
            options['depths_decoder'] = geometry['depths']
            options['num_heads'] = geometry['num_heads']
        return options

    def _read_pretrained(self, path):
        """Read the checkpoint, prepare ``self._load_pretrained`` and return the geometry it needs."""
        checkpoint = load_checkpoint_file(path)
        trained_config = checkpoint.get('model_config') or {}
        state = weights_of(checkpoint)
        if 'depths_decoder' in trained_config:
            print(f"Trained Hybrid-1 to continue from: {path}")
            self._load_pretrained = lambda: load_transfer_weights(self, state, 'Hybrid-1')
            return {'embed_dim': trained_config['embed_dim'], 'depths': trained_config['depths_decoder'],
                    'num_heads': trained_config['num_heads']}

        old = old_hybrid1_state(state)
        if old is not None:
            print(f"Swin blocks for the decoder, from an old Hybrid-1: {path}")
            blocks, geometry = old
            self._load_pretrained = lambda: load_matching_weights(
                self.model, {key: value for key, value in blocks.items()
                             if self._has_swin_bottleneck() or not key.startswith('bottleneck_layer.')},
                'Hybrid-1 decoder')
            return geometry

        print(f"Swin weights for the decoder: {path}")
        swin_state = swin_encoder_state(checkpoint, path)
        self._load_pretrained = lambda: load_matching_weights(
            self.model, swin_state_for_decoder(swin_state, self._has_swin_bottleneck()), 'Hybrid-1 decoder')
        return swin_geometry(swin_state)

    def _has_swin_bottleneck(self):
        return self.model.use_bottleneck and not self.model.use_msfa_mct_bottleneck

    @staticmethod
    def _print_summary(options):
        print("Hybrid-1 model options:")
        for name, value in options.items():
            print(f"  {name}: {value}")

    def load_pretrained_decoder(self):
        """Load the weights of ``MODEL.PRETRAIN_CKPT``. Returns whether there were any.

        The CNN encoder already got its ImageNet weights when it was created.
        """
        if self._load_pretrained is None:
            print("No pretrained checkpoint configured: the decoder starts from random weights")
            return False
        self._load_pretrained()
        self._load_pretrained = None
        return True

    def freeze_encoder(self):
        self.model.freeze_encoder()

    def unfreeze_encoder(self):
        self.model.unfreeze_encoder()

    def forward(self, x):
        """(B, C, H, W) -> logits (B, num_classes, H, W), plus auxiliary logits with deep supervision."""
        return self.model(x)

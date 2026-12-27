#!/usr/bin/env python3
"""
Hybrid-2 test script: Swin Transformer encoder with CNN decoder.

Example:
    python test.py --dataset UDIADS_BIB --udiadsbib_root ../../U-DIADS-Bib-MS_patched \
                   --manuscript Latin2 --use_tta --is_savenii --output_dir ./Result/a1/Latin2

The architecture is read from the checkpoint. The architecture flags are still
accepted, and a flag that contradicts the checkpoint is reported.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../common'))

from utils.segmentation_testing import CRFParameters, TestingSpec, add_common_arguments, main


def build_model(model_config):
    from hybrid2.model import create_hybrid2_baseline
    return create_hybrid2_baseline(**model_config)


SPEC = TestingSpec(
    name='Hybrid-2',
    build_model=build_model,
    crf=CRFParameters(spatial_weight=3.0, spatial_x_stddev=3.0, spatial_y_stddev=3.0,
                      color_weight=10.0, color_stddev=50.0, iterations=10),
    flag_options={name: name for name in (
        'decoder', 'use_deep_supervision', 'use_cbam', 'use_smart_skip', 'fusion_method', 'use_cross_attn',
        'use_multiscale_agg', 'use_detail_branch', 'use_groupnorm', 'use_pos_embed')},
)


def create_parser():
    parser = argparse.ArgumentParser(description='Test Hybrid-2 on historical document pages')
    add_common_arguments(parser)
    flags = parser.add_argument_group('architecture flags (optional, the checkpoint decides)')
    flags.add_argument('--decoder', choices=['simple', 'EfficientNet-B4', 'ResNet50'])
    flags.add_argument('--efficientnet_variant', choices=['b0', 'b4'])
    flags.add_argument('--use_deep_supervision', action='store_true', default=None)
    flags.add_argument('--use_cbam', action='store_true', default=None)
    flags.add_argument('--use_smart_skip', action='store_true', default=None)
    flags.add_argument('--fusion_method', choices=['simple', 'smart', 'fourier'])
    flags.add_argument('--use_cross_attn', action='store_true', default=None)
    flags.add_argument('--use_multiscale_agg', action='store_true', default=None)
    flags.add_argument('--use_detail_branch', action='store_true', default=None)
    flags.add_argument('--use_groupnorm', action='store_true', default=None)
    flags.add_argument('--use_batchnorm', dest='use_groupnorm', action='store_false')
    flags.add_argument('--use_pos_embed', action='store_true', default=None)
    flags.add_argument('--no_pos_embed', dest='use_pos_embed', action='store_false')
    return parser


if __name__ == '__main__':
    main(create_parser(), SPEC)

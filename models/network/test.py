#!/usr/bin/env python3
"""
Hybrid-1 test script: CNN encoder with Swin Transformer decoder.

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
    from vision_transformer_cnn import CNNTransformerUnet
    return CNNTransformerUnet(model_config=model_config)


SPEC = TestingSpec(
    name='Hybrid-1',
    build_model=build_model,
    crf=CRFParameters(spatial_weight=5.0, spatial_x_stddev=5.0, spatial_y_stddev=3.0,
                      color_weight=5.0, color_stddev=80.0, iterations=5),
    flag_options={
        'bottleneck': 'use_bottleneck',
        'adapter_mode': 'adapter_mode',
        'fusion_method': 'fusion_method',
        'deep_supervision': 'use_deep_supervision',
        'use_multiscale_agg': 'use_multiscale_agg',
        'use_groupnorm': 'use_groupnorm',
        'use_se_msfe': 'use_se_msfe',
        'use_msfa_mct_bottleneck': 'use_msfa_mct_bottleneck',
        'use_detail_branch': 'use_detail_branch',
        'encoder_type': 'encoder_type',
    },
)


def create_parser():
    parser = argparse.ArgumentParser(description='Test Hybrid-1 on historical document pages')
    add_common_arguments(parser)
    flags = parser.add_argument_group('architecture flags (optional, the checkpoint decides)')
    flags.add_argument('--bottleneck', action='store_true', default=None)
    flags.add_argument('--no_bottleneck', dest='bottleneck', action='store_false')
    flags.add_argument('--adapter_mode', choices=['external', 'streaming'])
    flags.add_argument('--fusion_method', choices=['simple', 'fourier', 'smart', 'gcff'])
    flags.add_argument('--deep_supervision', action='store_true', default=None)
    flags.add_argument('--use_multiscale_agg', action='store_true', default=None)
    flags.add_argument('--use_groupnorm', action='store_true', default=None)
    flags.add_argument('--no_groupnorm', dest='use_groupnorm', action='store_false')
    flags.add_argument('--use_se_msfe', action='store_true', default=None)
    flags.add_argument('--use_msfa_mct_bottleneck', action='store_true', default=None)
    flags.add_argument('--use_detail_branch', action='store_true', default=None)
    flags.add_argument('--encoder_type', choices=['efficientnet', 'resnet50'])
    flags.add_argument('--freeze_encoder', action='store_true')
    return parser


if __name__ == '__main__':
    main(create_parser(), SPEC)

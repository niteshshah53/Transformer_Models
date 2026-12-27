"""Training of Hybrid-1 (CNN encoder, Swin decoder).

The training loop is shared with Hybrid-2, see
``common/utils/segmentation_training.py``.
"""

import functools
import os
import sys
from dataclasses import replace

sys.path.append(os.path.join(os.path.dirname(__file__), '../../common'))

from utils.segmentation_training import TrainingSpec, create_balanced_sampler, run_training

__all__ = ['create_balanced_sampler', 'parameter_groups', 'trainer_synapse']


def parameter_groups(model, encoder_lr_factor=0.05):
    """Pretrained CNN encoder with a reduced rate, everything else with the full rate.

    SE-MSFE blocks sit inside the encoder but are randomly initialised, so they
    belong to the second group, as do the adapters.
    """
    encoder = model.model.pretrained_encoder_parameters()
    in_encoder = {id(p) for p in encoder}
    bottleneck, decoder = [], []
    for name, param in model.named_parameters():
        if id(param) not in in_encoder:
            (bottleneck if 'bottleneck' in name else decoder).append(param)
    groups = [
        {'name': 'encoder', 'params': encoder, 'lr_factor': encoder_lr_factor, 'weight_decay': 1e-4},
        {'name': 'bottleneck', 'params': bottleneck, 'lr_factor': 1.0, 'weight_decay': 5e-4},
        {'name': 'decoder', 'params': decoder, 'lr_factor': 1.0, 'weight_decay': 1e-3},
    ]
    return [group for group in groups if group['params']]


SPEC = TrainingSpec(
    name='Hybrid-1 (CNN encoder, Swin decoder)',
    parameter_groups=parameter_groups,
    ce_weight=0.3,
    focal_weight=0.2,
    dice_weight=0.5,
    default_focal_gamma=3.0,
)


def trainer_synapse(args, model, snapshot_path, train_dataset=None, val_dataset=None):
    groups = functools.partial(parameter_groups, encoder_lr_factor=args.encoder_lr_factor)
    return run_training(args, model, snapshot_path, train_dataset, val_dataset,
                        replace(SPEC, parameter_groups=groups))

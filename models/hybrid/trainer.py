"""Training of Hybrid-2 (Swin encoder, CNN decoder).

The training loop is shared with Hybrid-1, see
``common/utils/segmentation_training.py``.
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '../../common'))

from utils.segmentation_training import TrainingSpec, create_balanced_sampler, run_training

__all__ = ['create_balanced_sampler', 'parameter_groups', 'trainer_hybrid']


def parameter_groups(model):
    """Encoder, Swin bottleneck and CNN decoder.

    Only an encoder with pretrained weights is trained with a reduced rate.
    """
    encoder = list(model.encoder.parameters())
    in_encoder = {id(p) for p in encoder}
    bottleneck, decoder = [], []
    for name, param in model.named_parameters():
        if id(param) not in in_encoder:
            (bottleneck if 'bottleneck' in name else decoder).append(param)
    pretrained = getattr(model, 'encoder_is_pretrained', False)
    return [
        {'name': 'encoder', 'params': encoder, 'lr_factor': 0.1 if pretrained else 1.0, 'weight_decay': 1e-3},
        {'name': 'bottleneck', 'params': bottleneck, 'lr_factor': 0.5, 'weight_decay': 5e-3},
        {'name': 'decoder', 'params': decoder, 'lr_factor': 1.0, 'weight_decay': 1e-2},
    ]


SPEC = TrainingSpec(
    name='Hybrid-2 (Swin encoder, CNN decoder)',
    parameter_groups=parameter_groups,
    ce_weight=0.25,
    focal_weight=0.35,
    dice_weight=0.4,
    default_focal_gamma=2.0,
    onecycle_rise=0.3,
)


def trainer_hybrid(args, model, snapshot_path, train_dataset=None, val_dataset=None):
    return run_training(args, model, snapshot_path, train_dataset, val_dataset, SPEC)

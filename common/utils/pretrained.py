"""Read Swin Transformer weights from the checkpoint formats used in this project.

Supported are SimMIM pre-training checkpoints, official Swin checkpoints, and
checkpoints of SwinUnet or Hybrid-2 that were trained with this repository.
Whatever the format, the result uses the plain Swin encoder names
(``patch_embed.*``, ``layers.N.*``, ``norm.*``).
"""

import math
import os
import pickle

import torch
import torch.nn.functional as F

_CONTAINER_KEYS = ('model', 'model_state', 'model_state_dict', 'state_dict')
_PROBE = 'layers.0.blocks.0.norm1.weight'
# Derived from the window size and the resolution, so the model computes them itself.
_DERIVED_BUFFERS = ('relative_position_index', 'attn_mask')


def is_checkpoint_configured(path):
    """False for None, '' and 'none', the ways to train without a checkpoint."""
    return bool(path) and str(path).strip().lower() != 'none'


def resolve_checkpoint_path(path, *search_dirs):
    """Return the first existing location of ``path``, or raise FileNotFoundError."""
    candidates = [path] if os.path.isabs(path) else [path] + [os.path.join(d, path) for d in search_dirs]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.normpath(candidate)
    tried = '\n'.join(dict.fromkeys(f'  - {os.path.abspath(c)}' for c in candidates))
    raise FileNotFoundError(
        f"Pretrained checkpoint not found. Tried:\n{tried}\n"
        "Fix MODEL.PRETRAIN_CKPT in the config file, or train without it on purpose with "
        "'--opts MODEL.PRETRAIN_CKPT none'."
    )


def load_checkpoint_file(path, map_location='cpu'):
    """``torch.load`` that behaves the same before and after PyTorch 2.6.

    PyTorch 2.6 made ``weights_only=True`` the default. SimMIM checkpoints also
    contain their config object, which that mode rejects, so they need the full
    unpickler. Only load checkpoints from sources you trust.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError:
        return torch.load(path, map_location=map_location, weights_only=False)


def weights_of(checkpoint):
    """The state dict inside a loaded checkpoint, whatever key it is stored under."""
    for key in _CONTAINER_KEYS:
        if isinstance(checkpoint.get(key), dict):
            return checkpoint[key]
    return checkpoint


def swin_encoder_state(checkpoint, path):
    """The Swin encoder weights of a loaded checkpoint, with plain names. ``path`` is for messages."""
    checkpoint = weights_of(checkpoint)

    # The prefix ('encoder.', 'swin_unet.', 'module.encoder.', ...) is whatever
    # stands in front of the first block of the first stage.
    prefixes = [k[:-len(_PROBE)] for k in checkpoint if k == _PROBE or k.endswith('.' + _PROBE)]
    if not prefixes:
        raise RuntimeError(f"{path} contains no Swin encoder: no key ends in '{_PROBE}'")
    prefix = min(prefixes, key=len)

    return {
        key[len(prefix):]: value
        for key, value in checkpoint.items()
        if key.startswith(prefix)
        and key[len(prefix):].startswith(('patch_embed.', 'layers.', 'norm.'))
        and not key.endswith(_DERIVED_BUFFERS)
    }


def swin_geometry(state):
    """Read embed_dim, depths and num_heads from an encoder state dict."""
    depths, num_heads = [], []
    while f'layers.{len(depths)}.blocks.0.norm1.weight' in state:
        stage = len(depths)
        depth = 0
        while f'layers.{stage}.blocks.{depth}.norm1.weight' in state:
            depth += 1
        depths.append(depth)
        num_heads.append(state[f'layers.{stage}.blocks.0.attn.relative_position_bias_table'].shape[1])
    return {'embed_dim': state[_PROBE].shape[0], 'depths': depths, 'num_heads': num_heads}


def resize_relative_position_bias_table(table, new_length):
    """Bicubic resize of a bias table to ``new_length`` = (2 * window - 1) ** 2 entries.

    The old window size is read from the table itself, because the file or
    config name does not reliably tell it: a SimMIM checkpoint that was
    fine-tuned here already has window size 7 instead of 6.
    """
    old_length, num_heads = table.shape
    if old_length == new_length:
        return table
    old_size, new_size = math.isqrt(old_length), math.isqrt(new_length)
    if old_size ** 2 != old_length or new_size ** 2 != new_length:
        raise ValueError(f"Cannot resize a bias table with {old_length} entries to {new_length}")
    table = table.float().T.reshape(1, num_heads, old_size, old_size)
    table = F.interpolate(table, size=(new_size, new_size), mode='bicubic', align_corners=False)
    return table.reshape(num_heads, new_length).T.contiguous()


def load_transfer_weights(model, state, description):
    """Continue from a model of the same type that was trained on another dataset.

    Takes every tensor that has the same name and shape. The classifiers are
    left out by their shape when the number of classes differs, and so are the
    parts that belong to other architecture flags.
    """
    target = model.state_dict()
    matched = {k: v for k, v in state.items() if k in target and v.shape == target[k].shape}
    left_out = [k for k in target if k not in matched]
    if len(matched) < len(target) / 2:
        raise RuntimeError(f"The checkpoint does not fit the {description}: only {len(matched)} of "
                           f"{len(target)} tensors have the same name and shape")
    model.load_state_dict(matched, strict=False)
    print(f"  Continuing from a trained {description}: {len(matched)} of {len(target)} tensors loaded")
    if left_out:
        modules = sorted({'.'.join(k.split('.')[:3]) for k in left_out})
        print(f"  Not in the checkpoint, start fresh: {', '.join(modules[:8])}{' ...' if len(modules) > 8 else ''}")


def load_matching_weights(module, state, description):
    """Load ``state`` into ``module`` and report what was used.

    Bias tables are resized to the window size of the module. Returns the names
    of the loaded tensors. Raises when a tensor has the wrong shape or when
    nothing matches, since training would otherwise go on from random weights.
    """
    target = module.state_dict()
    matched, resized, unused, mismatched = {}, 0, [], []
    for key, value in state.items():
        if key not in target:
            unused.append(key)
            continue
        if key.endswith('relative_position_bias_table') and value.shape[0] != target[key].shape[0]:
            value = resize_relative_position_bias_table(value, target[key].shape[0])
            resized += 1
        if value.shape != target[key].shape:
            mismatched.append(f'{key}: checkpoint {tuple(value.shape)}, model {tuple(target[key].shape)}')
            continue
        matched[key] = value

    if mismatched or not matched:
        details = '\n'.join(f'  - {line}' for line in mismatched[:5]) or '  - no tensor name matches'
        raise RuntimeError(
            f"The pretrained checkpoint does not fit the {description}:\n{details}\n"
            "Check EMBED_DIM, DEPTHS and NUM_HEADS in the config file."
        )
    module.load_state_dict(matched, strict=False)
    print(f"  Loaded {len(matched)} pretrained tensors into the {description}"
          + (f", {resized} position bias tables resized" if resized else "")
          + (f", {len(unused)} checkpoint tensors not used" if unused else ""))
    return set(matched)

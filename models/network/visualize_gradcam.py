"""
Grad-CAM figures for trained Hybrid-1 models.

For one class, the figures show where in the patch the evidence for that class
comes from, at the last encoder stage and at the last decoder stage. For models
with smart or Fourier fusion, a second figure shows what the fusion does.

Seg-Grad-CAM (Vinogradova et al., 2020): the score that is differentiated is the
sum of the class logits over all pixels that are predicted as this class.

Example:
    python visualize_gradcam.py --dataset_root ../../U-DIADS-Bib-MS_patched --manuscript Latin2 \
        --baseline_dir ./Result/a1/Latin2 --smart_skip_dir ./Result/a2/Latin2 --target_class 3
"""

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../common'))

from cnn_transformer import FourierFeatureFusion, SmartSkipConnectionTransformer, tokens_to_map
from utils.pretrained import load_checkpoint_file
from utils.segmentation_testing import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, read_rgb
from utils.segmentation_training import BEST_CHECKPOINT, CLASS_COLORS
from vision_transformer_cnn import CNNTransformerUnet

FUSION_STAGES = ('H/16', 'H/8', 'H/4')


def load_model(model_dir, device):
    """Rebuild the trained model; its architecture is stored in the checkpoint."""
    path = os.path.join(model_dir, BEST_CHECKPOINT)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No checkpoint at {path}")
    checkpoint = load_checkpoint_file(path)
    if not checkpoint.get('model_config'):
        raise RuntimeError(f"{path} was saved before Hybrid-1 was corrected. Train the model again.")
    model = CNNTransformerUnet(model_config=checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state'])
    return model.to(device).eval()


def select_patches(dataset_root, manuscript, target_class, num_samples):
    """Test patches with the most pixels of the target class, at most one per page."""
    image_dir = os.path.join(dataset_root, manuscript, 'Image', 'test')
    mask_dir = os.path.join(dataset_root, manuscript, 'mask', 'test_labels')
    masks = sorted(glob.glob(os.path.join(glob.escape(mask_dir), '*_zones_NA.png')))
    if not masks:
        raise FileNotFoundError(f"No patch masks in {mask_dir}")
    # Syr341 uses the first five colours of the other manuscripts.
    color = CLASS_COLORS[4 if manuscript.startswith(('CB', 'CSG')) else 6][target_class]
    best = {}
    for mask_path in masks:
        name = os.path.basename(mask_path)[:-len('_zones_NA.png')]
        page = name.rsplit('_', 1)[0]
        pixels = int((read_rgb(mask_path) == color).all(axis=-1).sum())
        if pixels > best.get(page, (0, None))[0]:
            best[page] = (pixels, os.path.join(image_dir, name + '.png'))
    if not best:
        raise ValueError(f"Class {target_class} does not occur in the test patches of {manuscript}")
    return [path for _, path in sorted(best.values(), reverse=True)[:num_samples]]


def to_input(image, device):
    x = torch.from_numpy(image).to(device).permute(2, 0, 1)[None].float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def grad_cam(features, score, size):
    """Grad-CAM map in [0, 1]; ``features`` is (1, C, H, W) or (1, tokens, C)."""
    gradient = torch.autograd.grad(score, features, retain_graph=True)[0]
    if features.dim() == 3:
        features, gradient = tokens_to_map(features), tokens_to_map(gradient)
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * features).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=size, mode='bilinear', align_corners=False)[0, 0].detach()
    return (cam / cam.max().clamp(min=1e-12)).cpu().numpy()


def explain(model, x, target_class):
    """Return (encoder map, decoder map, predicted classes). Maps are None if the class is not predicted."""
    net = model.model
    with torch.enable_grad():
        stem, features = net.encode(x)
        tokens = net.adapt(features)
        decoded, _ = net.decode(net.bottleneck(tokens), tokens)
        logits = net.head(decoded, stem)
        prediction = logits.argmax(dim=1)[0]
        region = prediction == target_class
        if not region.any():
            return None, None, prediction.cpu().numpy()
        score = logits[0, target_class][region].sum()
        return (grad_cam(features[-1], score, x.shape[2:]), grad_cam(decoded, score, x.shape[2:]),
                prediction.cpu().numpy())


def overlay(image, cam):
    heat = plt.get_cmap('jet')(cam)[..., :3]
    return np.clip(0.5 * image / 255 + 0.5 * heat, 0, 1)


def show(axis, content, title, **kwargs):
    axis.set_title(title, fontsize=10)
    axis.axis('off')
    if content is None:
        axis.text(0.5, 0.5, 'class not predicted', ha='center', va='center', transform=axis.transAxes)
        return None
    return axis.imshow(content, **kwargs)


def save_comparison(models, image, name, target_class, output_dir, device):
    """One column per model: encoder map, decoder map and prediction."""
    figure, axes = plt.subplots(3, len(models) + 1, figsize=(3.2 * (len(models) + 1), 10), squeeze=False)
    show(axes[0, 0], image, 'Patch')
    axes[1, 0].axis('off')
    axes[2, 0].axis('off')
    x = to_input(image, device)
    for column, (label, model) in enumerate(models.items(), 1):
        encoder_cam, decoder_cam, prediction = explain(model, x, target_class)
        colors = np.array(CLASS_COLORS[model.num_classes], dtype=np.uint8)
        class_name = CLASS_NAMES[model.num_classes][target_class]
        show(axes[0, column], None if encoder_cam is None else overlay(image, encoder_cam),
             f'{label}\nencoder H/32, {class_name}')
        show(axes[1, column], None if decoder_cam is None else overlay(image, decoder_cam),
             f'decoder H/4, {class_name}')
        show(axes[2, column], colors[prediction], 'prediction')
    save_figure(figure, os.path.join(output_dir, f'gradcam_{name}.png'))


def fusion_inputs(model, x):
    """Inputs and output of every skip connection: [(encoder tokens, decoder tokens, fused tokens)]."""
    calls = []
    hooks = [skip.register_forward_hook(lambda module, inputs, output: calls.append((*inputs, output)))
             for skip in model.model.skip_connections]
    try:
        with torch.no_grad():
            model(x)
    finally:
        for hook in hooks:
            hook.remove()
    return calls


def save_attention(model, image, name, output_dir, device):
    """Smart fusion: how much attention each decoder position receives, averaged over queries and heads."""
    figure, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    show(axes[0], image, 'Patch')
    calls = fusion_inputs(model, to_input(image, device))
    for axis, stage, skip, (encoder_tokens, decoder_tokens, _) in zip(
            axes[1:], FUSION_STAGES, model.model.skip_connections, calls):
        with torch.no_grad():
            context = skip.norm_context(decoder_tokens)
            weights = skip.attention(skip.align(encoder_tokens), context, context, need_weights=True)[1]
        received = tokens_to_map(weights.mean(dim=1).unsqueeze(-1))[0, 0]
        # 1 = as much as with uniform attention
        plot = show(axis, (received * received.numel()).cpu().numpy(), f'attention received, {stage}', cmap='viridis')
        figure.colorbar(plot, ax=axis, fraction=0.046)
    save_figure(figure, os.path.join(output_dir, f'attention_{name}.png'))


def save_spectra(model, image, name, output_dir, device):
    """Fourier fusion: log magnitude of decoder, encoder and fused features, mean over channels."""
    calls = fusion_inputs(model, to_input(image, device))
    figure, axes = plt.subplots(3, 3, figsize=(10, 10))
    with torch.no_grad():
        for row, stage, skip, (encoder_tokens, decoder_tokens, _) in zip(
                axes, FUSION_STAGES, model.model.skip_connections, calls):
            decoder_map = tokens_to_map(skip.proj1(decoder_tokens)).float()
            encoder_map = tokens_to_map(skip.proj2(encoder_tokens)).float()
            maps = {'decoder': decoder_map, 'encoder': encoder_map,
                    'fused': skip.fuse_spectra(decoder_map, encoder_map)}
            for axis, (label, feature) in zip(row, maps.items()):
                spectrum = torch.view_as_real(torch.fft.fft2(feature, norm='ortho')).pow(2).sum(-1).sqrt()
                spectrum = torch.fft.fftshift(spectrum.mean(dim=1)[0])
                plot = show(axis, torch.log1p(spectrum).cpu().numpy(), f'{label}, {stage}', cmap='magma')
                figure.colorbar(plot, ax=axis, fraction=0.046)
    figure.suptitle('log(1 + magnitude), zero frequency in the centre')
    save_figure(figure, os.path.join(output_dir, f'spectra_{name}.png'))


def save_figure(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(figure)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description='Grad-CAM figures for trained Hybrid-1 models')
    parser.add_argument('--dataset_root', type=str, required=True,
                        help='Patched dataset, e.g. ../../U-DIADS-Bib-MS_patched')
    parser.add_argument('--manuscript', type=str, required=True, help='Manuscript name, e.g. Latin2')
    parser.add_argument('--output_dir', type=str, default='./gradcam_visualizations')
    parser.add_argument('--target_class', type=int, default=3, help='Class to explain (default: 3, main text)')
    parser.add_argument('--num_samples', type=int, default=5, help='Number of test patches')
    model_dirs = {
        'Baseline': '--baseline_dir',
        'Deep supervision': '--baseline_ds_dir',
        'Smart skip': '--smart_skip_dir',
        'Fourier': '--fourier_dir',
        'Multi-scale': '--msa_dir',
    }
    for label, flag in model_dirs.items():
        parser.add_argument(flag, type=str, help=f'Folder with the checkpoint of the "{label}" model')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    folders = {label: getattr(args, flag[2:]) for label, flag in model_dirs.items()}
    models = {label: load_model(folder, device) for label, folder in folders.items() if folder}
    if not models:
        parser.error(f"give at least one of {', '.join(model_dirs.values())}")
    num_classes = min(model.num_classes for model in models.values())
    if not 0 <= args.target_class < num_classes:
        parser.error(f"--target_class must be between 0 and {num_classes - 1}")

    os.makedirs(args.output_dir, exist_ok=True)
    for path in select_patches(args.dataset_root, args.manuscript, args.target_class, args.num_samples):
        name = os.path.splitext(os.path.basename(path))[0]
        image = read_rgb(path)
        save_comparison(models, image, name, args.target_class, args.output_dir, device)
        for label, model in models.items():
            tag = f"{label.lower().replace(' ', '_')}_{name}"
            fusion = model.model.skip_connections[0]
            if isinstance(fusion, SmartSkipConnectionTransformer):
                save_attention(model, image, tag, args.output_dir, device)
            elif isinstance(fusion, FourierFeatureFusion):
                save_spectra(model, image, tag, args.output_dir, device)


if __name__ == '__main__':
    main()

"""Training code shared by Hybrid-1 (``models/network``) and Hybrid-2 (``models/hybrid``).

Each model describes what is specific to it in a ``TrainingSpec`` and calls
``run_training``. Everything else (class weights, losses, learning-rate
schedule, epochs, validation metrics, checkpoints) is the same for both.
"""

import functools
import logging
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler

from .pretrained import load_checkpoint_file
from .utils import ClassBalancedLoss, DiceLoss

BEST_CHECKPOINT = 'best_model_latest.pth'

CLASS_COLORS = {
    # U-DIADS-Bib: background, paratext, decoration, main text, title, chapter headings
    6: [(0, 0, 0), (255, 255, 0), (0, 255, 255), (255, 0, 255), (255, 0, 0), (0, 255, 0)],
    # U-DIADS-Bib Syr341: no chapter headings
    5: [(0, 0, 0), (255, 255, 0), (0, 255, 255), (255, 0, 255), (255, 0, 0)],
    # DivaHisDB: background, comment, decoration, main text
    4: [(0, 0, 0), (0, 255, 0), (255, 0, 0), (0, 0, 255)],
}


@dataclass
class TrainingSpec:
    """What differs between the models."""
    name: str
    # model -> list of {'name', 'params', 'lr_factor', 'weight_decay'}
    parameter_groups: Callable
    ce_weight: float
    focal_weight: float
    dice_weight: float
    default_focal_gamma: float
    # Share of the training that OneCycleLR spends on the way up; None: use warmup_epochs
    onecycle_rise: float = None


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


# ----------------------------------------------------------------------
# Data: class statistics, sampler, loaders
# ----------------------------------------------------------------------
def count_class_pixels(dataset, num_classes):
    """Pixels per mask and class, shape (masks, classes). Unknown colours count as background."""
    if num_classes not in CLASS_COLORS:
        raise ValueError(f"Unsupported number of classes: {num_classes}")
    cached = getattr(dataset, '_class_pixel_counts', None)
    if cached is not None:
        return cached

    codes = [(r << 16) | (g << 8) | b for r, g, b in CLASS_COLORS[num_classes]]

    def count(path):
        with Image.open(path) as mask:
            rgb = np.asarray(mask.convert('RGB')).astype(np.uint32)
        values, pixels = np.unique((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2], return_counts=True)
        result = np.zeros(num_classes, dtype=np.int64)
        for value, n in zip(values.tolist(), pixels.tolist()):
            result[codes.index(value) if value in codes else 0] += n
        return result

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        counts = np.stack(list(pool.map(count, dataset.mask_paths)))
    dataset._class_pixel_counts = counts
    return counts


def compute_class_weights(train_dataset, num_classes, method='sqrt_inverse', beta=0.9999, max_ratio=10.0):
    """Class weights from the training masks, scaled to a mean of 1.

    ``sqrt_inverse``: 1 / sqrt(pixel frequency). A compromise between no
    weighting (rare classes ignored) and full inverse frequency (many false
    positives in rare classes).

    ``ens``: effective number of samples (Cui et al., 2019), with
    n = number of training patches that contain the class. Using pixel counts
    for n does not work: beta ** n is 0 for any class with more than about
    1e5 pixels, which makes all weights equal.

    No weight exceeds ``max_ratio`` times the smallest one. Classes that never
    occur get the smallest weight.
    """
    counts = count_class_pixels(train_dataset, num_classes)
    pixels = counts.sum(axis=0).astype(np.float64)
    patches = (counts > 0).sum(axis=0).astype(np.float64)
    present = pixels > 0

    weights = np.zeros(num_classes)
    if method == 'sqrt_inverse':
        weights[present] = 1.0 / np.sqrt(pixels[present] / pixels.sum())
    elif method == 'ens':
        weights[present] = (1.0 - beta) / (1.0 - np.power(beta, patches[present]))
    else:
        raise ValueError(f"Unknown class weight method '{method}'")
    smallest = weights[present].min()
    weights = np.clip(weights, smallest, smallest * max_ratio)
    weights /= weights.mean()

    print(f"\nClass weights ({method}):")
    print(f"  {'class':<6}{'pixels':>16}{'share':>11}{'patches':>9}{'weight':>9}")
    for i in range(num_classes):
        note = '' if present[i] else '  <- not in the training data'
        print(f"  {i:<6}{pixels[i]:>16,.0f}{100 * pixels[i] / pixels.sum():>10.3f}%"
              f"{patches[i]:>9.0f}{weights[i]:>9.3f}{note}")
    return torch.tensor(weights, dtype=torch.float32)


def create_balanced_sampler(train_dataset, num_classes, eps=1e-6):
    """Sampler that draws patches with rare classes more often.

    A patch is weighted by the sum of 1 / sqrt(frequency) over its classes.
    """
    if not getattr(train_dataset, 'mask_paths', None):
        return None
    counts = count_class_pixels(train_dataset, num_classes)
    if len(counts) != len(train_dataset):
        print("Balanced sampler needs pre-generated patches (--use_patched_data)")
        return None
    frequency = counts.sum(axis=0) / counts.sum()
    weights = ((counts > 0) / np.sqrt(frequency + eps)).sum(axis=1)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(weights), replacement=True)


def _seed_worker(worker_id):
    # torch.initial_seed() differs per worker and per epoch. A constant seed would
    # repeat the same augmentations in every epoch.
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def create_data_loaders(train_dataset, val_dataset, batch_size, num_workers, seed, sampler=None):
    for name, dataset in (('Training', train_dataset), ('Validation', val_dataset)):
        if dataset is None or len(dataset) == 0:
            raise ValueError(f"{name} dataset is empty. Check the dataset path and the manuscript name.")
    if os.name == 'nt' and num_workers > 2:
        num_workers = 2  # every worker is a new process on Windows

    generator = torch.Generator().manual_seed(seed)
    if sampler is not None:
        sampler.generator = generator
    shared = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                  worker_init_fn=_seed_worker, persistent_workers=num_workers > 0)
    # A last batch with very few patches gives a noisy step, and BatchNorm fails on a single one.
    train_loader = DataLoader(train_dataset, shuffle=sampler is None, sampler=sampler, generator=generator,
                              drop_last=len(train_dataset) > batch_size, **shared)
    val_loader = DataLoader(val_dataset, shuffle=False, **shared)
    return train_loader, val_loader


# ----------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------
class WeightedFocalLoss(nn.Module):
    """Focal loss with class weights: w_y * (1 - p_y) ** gamma * CE.

    p_y is the predicted probability of the true class, taken before the class
    weight is applied. ``utils.FocalLoss`` derives it from the weighted cross
    entropy, which gives p_y ** w_y and changes the focusing with the weight.
    """

    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer('weight', weight)

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, reduction='none')
        loss = (1 - torch.exp(-ce)) ** self.gamma * ce
        if self.weight is None:
            return loss.mean()
        weight = self.weight[target]
        return (weight * loss).sum() / weight.sum()


class SegmentationLoss(nn.Module):
    """Weighted sum of cross entropy, focal and Dice loss, with deep supervision.

    The auxiliary outputs come at H/16, H/8 and H/4. The labels are reduced to
    their resolution. Finer outputs get a larger weight because at H/16 one
    label stands for a 16x16 area, which is taller than a text line's strokes.
    """

    AUX_WEIGHTS = (0.1, 0.2, 0.3)

    def __init__(self, num_classes, class_weights, spec, focal_gamma, use_cb_loss=False):
        super().__init__()
        if use_cb_loss:
            self.ce = ClassBalancedLoss(class_weights, num_classes, label_smoothing=0.1)
        else:
            self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
        self.focal = WeightedFocalLoss(focal_gamma, class_weights)
        self.dice = DiceLoss(num_classes)
        self.weights = (spec.ce_weight, spec.focal_weight, spec.dice_weight)

    def _single(self, logits, labels):
        logits = logits.float()  # half precision is not enough for sums over a batch
        parts = {
            'ce': self.ce(logits, labels),
            'focal': self.focal(logits, labels),
            'dice': self.dice(logits, labels, softmax=True),
        }
        return sum(w * part for w, part in zip(self.weights, parts.values())), parts

    def forward(self, outputs, labels):
        """Return (loss to minimise, dict of detached parts). 'main' excludes the auxiliary part."""
        logits, aux_outputs = outputs if isinstance(outputs, (tuple, list)) else (outputs, [])
        loss, parts = self._single(logits, labels)
        parts = {'main': loss, **parts}
        for i, (weight, aux) in enumerate(zip(self.AUX_WEIGHTS, aux_outputs)):
            small = F.interpolate(labels.unsqueeze(1).float(), size=aux.shape[2:], mode='nearest-exact')
            aux_loss, _ = self._single(aux, small.squeeze(1).long())
            loss = loss + weight * aux_loss
            parts[f'aux_{i}'] = aux_loss
        parts['total'] = loss
        return loss, {name: value.detach() for name, value in parts.items()}


# ----------------------------------------------------------------------
# Optimizer and learning rate
# ----------------------------------------------------------------------
_NO_DECAY_NAMES = ('relative_position_bias_table', 'pos_embed', 'pos_embedding', 'cls_token', 'mix_logit')


def create_optimizer(model, base_lr, spec):
    """AdamW with one learning rate per part of the model.

    Norm layers, biases and position parameters get no weight decay. Frozen
    parameters are included: they have no gradient, so AdamW skips them until
    they are unfrozen.
    """
    names = {id(p): name for name, p in model.named_parameters()}
    groups, seen = [], set()
    for part in spec.parameter_groups(model):
        decay, no_decay = [], []
        for param in part['params']:
            seen.add(id(param))
            skip = param.ndim <= 1 or names[id(param)].split('.')[-1] in _NO_DECAY_NAMES
            (no_decay if skip else decay).append(param)
        lr = base_lr * part['lr_factor']
        for params, weight_decay in ((decay, part['weight_decay']), (no_decay, 0.0)):
            if params:
                groups.append({'params': params, 'lr': lr, 'base_lr': lr,
                               'weight_decay': weight_decay, 'name': part['name']})
        count = sum(p.numel() for p in decay + no_decay)
        print(f"  {part['name']:<12} lr {lr:.2e}, weight decay {part['weight_decay']:.0e}, {count / 1e6:.1f}M parameters")
    if seen != set(names):
        raise RuntimeError(f"{len(set(names) - seen)} parameters are in no parameter group")
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


class LearningRateSchedule:
    """Sets the learning rate before every optimizer step, relative to each group's base rate.

    The rate depends only on the step number (and, for ReduceLROnPlateau, on the
    validation history), so resuming a run or unfreezing the encoder needs no
    special treatment.
    """

    FLOOR = 1e-3            # smallest factor of the cosine schedules
    ONECYCLE_PEAK = 10.0    # OneCycleLR rises from 1x to 10x the base rate
    UNFREEZE_EPOCHS = 5     # linear ramp for an encoder that has just been unfrozen

    def __init__(self, optimizer, kind, max_epochs, steps_per_epoch, warmup_epochs=0, onecycle_rise=None):
        self.optimizer = optimizer
        self.kind = kind
        self.steps_per_epoch = max(1, steps_per_epoch)
        self.max_epochs = max_epochs
        # Short runs must not consist of warm-up only.
        self.warmup_epochs = min(warmup_epochs, max_epochs / 5)
        self.onecycle_rise = onecycle_rise or max(self.warmup_epochs / max_epochs, 0.01)
        self.plateau_factor, self.plateau_best, self.plateau_bad_epochs = 1.0, -math.inf, 0
        self.unfrozen_at = None

    @staticmethod
    def _cosine(progress, start, end):
        return end + (start - end) * 0.5 * (1 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    def factor(self, epoch):
        """Factor on the base rate at a (fractional) epoch."""
        if self.kind == 'OneCycleLR':
            progress = epoch / self.max_epochs
            if progress < self.onecycle_rise:
                return self._cosine(progress / self.onecycle_rise, 1.0, self.ONECYCLE_PEAK)
            return self._cosine((progress - self.onecycle_rise) / (1 - self.onecycle_rise), self.ONECYCLE_PEAK, 0.01)
        if epoch < self.warmup_epochs:
            return max(epoch / self.warmup_epochs, 0.01)
        epoch -= self.warmup_epochs
        if self.kind == 'CosineAnnealingLR':
            return self._cosine(epoch / (self.max_epochs - self.warmup_epochs), 1.0, self.FLOOR)
        if self.kind == 'CosineAnnealingWarmRestarts':
            period = 50
            while epoch >= period:
                epoch -= period
                period *= 2
            return self._cosine(epoch / period, 1.0, self.FLOOR)
        if self.kind == 'ReduceLROnPlateau':
            return self.plateau_factor
        raise ValueError(f"Unknown scheduler type '{self.kind}'")

    def set_step(self, step):
        epoch = step / self.steps_per_epoch
        factor = self.factor(epoch)
        for group in self.optimizer.param_groups:
            group['lr'] = group['base_lr'] * factor
            if group['name'] == 'encoder' and self.unfrozen_at is not None:
                group['lr'] *= min(1.0, max(0.01, (epoch - self.unfrozen_at) / self.UNFREEZE_EPOCHS))

    def on_validation(self, score, patience=20, reduction=0.7, floor=0.01):
        """ReduceLROnPlateau: lower the rate when ``score`` has stopped rising."""
        if self.kind != 'ReduceLROnPlateau':
            return
        if score > self.plateau_best:
            self.plateau_best, self.plateau_bad_epochs = score, 0
            return
        self.plateau_bad_epochs += 1
        if self.plateau_bad_epochs > patience:
            self.plateau_factor = max(floor, self.plateau_factor * reduction)
            self.plateau_bad_epochs = 0

    def state_dict(self):
        return {k: getattr(self, k) for k in
                ('kind', 'plateau_factor', 'plateau_best', 'plateau_bad_epochs', 'unfrozen_at')}

    def load_state_dict(self, state):
        for key, value in state.items():
            if key != 'kind':
                setattr(self, key, value)


# ----------------------------------------------------------------------
# Epochs
# ----------------------------------------------------------------------
class Average:
    """Mean of loss parts, kept on the device to avoid a GPU sync per batch."""

    def __init__(self):
        self.sums, self.count = defaultdict(float), 0

    def update(self, parts):
        for name, value in parts.items():
            self.sums[name] = self.sums[name] + value
        self.count += 1

    def result(self):
        return {name: float(value) / self.count for name, value in self.sums.items()} if self.count else {}


def _to_device(batch, device):
    return batch['image'].to(device, non_blocking=True), batch['label'].to(device, non_blocking=True)


def train_one_epoch(model, loader, criterion, optimizer, schedule, scaler, epoch, device, accumulation_steps=1,
                    max_grad_norm=1.0):
    """One epoch. Returns the average loss parts and the number of skipped updates."""
    model.train()
    average, skipped = Average(), 0
    steps = schedule.steps_per_epoch
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        step = i // accumulation_steps
        if step >= steps:
            break
        images, labels = _to_device(batch, device)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            outputs = model(images)
        loss, parts = criterion(outputs, labels)
        scaler.scale(loss / accumulation_steps).backward()
        if torch.isfinite(loss):
            average.update(parts)
        if (i + 1) % accumulation_steps:
            continue

        schedule.set_step(epoch * steps + step)
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        if torch.isfinite(grad_norm):
            scaler.step(optimizer)
        else:
            skipped += 1
        # Also lowers the loss scale after an overflow, so the next step can succeed.
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    return average.result(), skipped


def confusion_to_scores(confusion):
    """Per-class IoU, F1, precision and recall (NaN for classes without ground truth)."""
    confusion = confusion.double()
    tp = confusion.diag()
    fp, fn = confusion.sum(0) - tp, confusion.sum(1) - tp
    missing = confusion.sum(1) == 0
    scores = {
        'iou': tp / (tp + fp + fn).clamp(min=1),
        'f1': 2 * tp / (2 * tp + fp + fn).clamp(min=1),
        'precision': tp / (tp + fp).clamp(min=1),
        'recall': tp / (tp + fn).clamp(min=1),
    }
    return {name: value.masked_fill(missing, float('nan')) for name, value in scores.items()}


@torch.no_grad()
def validate(model, loader, criterion, num_classes, device, use_amp):
    """Return average loss parts plus the mean IoU and F1 over the whole validation set."""
    model.eval()
    average = Average()
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
    for batch in loader:
        images, labels = _to_device(batch, device)
        with torch.autocast(device.type, enabled=use_amp):
            outputs = model(images)
        average.update(criterion(outputs, labels)[1])
        logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        index = labels.flatten() * num_classes + logits.argmax(dim=1).flatten()
        confusion += torch.bincount(index, minlength=num_classes ** 2).view(num_classes, num_classes)
    scores = confusion_to_scores(confusion.cpu())
    result = average.result()
    result['miou'] = scores['iou'].nanmean().item()
    result['f1'] = scores['f1'].nanmean().item()
    return result, scores['iou'].tolist()


# ----------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------
def save_checkpoint(path, model, optimizer, schedule, scaler, state):
    """Write atomically, so that an interrupted job never leaves a broken file."""
    checkpoint = {
        'model_state': unwrap(model).state_dict(),
        # Lets test.py rebuild exactly this architecture
        'model_config': getattr(unwrap(model), 'model_config', None),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': schedule.state_dict(),
        'scaler_state': scaler.state_dict(),
        **state,
    }
    torch.save(checkpoint, path + '.tmp')
    os.replace(path + '.tmp', path)


def load_model_state(model, state, source):
    """Strict loading with a readable error."""
    try:
        unwrap(model).load_state_dict(state)
    except RuntimeError as error:
        raise RuntimeError(
            f"{source} was saved by a different architecture (other flags, another config, or a version from "
            "before the hybrid models were corrected).\nUse a new --output_dir, or --no_auto_resume to start "
            f"from scratch and overwrite it.\n{str(error)[:600]}"
        ) from None


def resume_training(args, output_dir, model, optimizer, schedule, scaler):
    """Load --resume, or the best checkpoint in ``output_dir``. Returns its training state."""
    path = getattr(args, 'resume', None)
    if path and not os.path.isfile(path):
        raise FileNotFoundError(f"--resume checkpoint not found: {path}")
    if not path:
        path = os.path.join(output_dir, BEST_CHECKPOINT)
        if getattr(args, 'no_auto_resume', False) or not os.path.isfile(path):
            return {}
    checkpoint = load_checkpoint_file(path)
    load_model_state(model, checkpoint['model_state'], path)
    base_lrs = [group['base_lr'] for group in optimizer.param_groups]
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group['base_lr'] = base_lr  # a changed --base_lr takes effect
    if checkpoint['scheduler_state'].get('kind') == schedule.kind:
        schedule.load_state_dict(checkpoint['scheduler_state'])
    if scaler.is_enabled() and checkpoint.get('scaler_state'):
        scaler.load_state_dict(checkpoint['scaler_state'])
    print(f"Resumed from {path} (epoch {checkpoint['epoch'] + 1})")
    return checkpoint


# ----------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------
def setup_logging(output_dir):
    logger = logging.getLogger('hybrid_training')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S')
    for handler in (logging.FileHandler(os.path.join(output_dir, 'training.log'), encoding='utf-8'),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def run_training(args, model, output_dir, train_dataset, val_dataset, spec):
    """Train ``model`` and keep the checkpoint with the best validation score."""
    from torch.utils.tensorboard import SummaryWriter

    os.makedirs(output_dir, exist_ok=True)
    log = setup_logging(output_dir).info
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda' and getattr(args, 'use_amp', True)
               and getattr(args, 'amp_opt_level', 'O1') != 'O0')
    n_gpu = max(1, getattr(args, 'n_gpu', 1) or 1)
    accumulation_steps = max(1, getattr(args, 'accumulation_steps', None) or 1)
    val_interval = max(1, getattr(args, 'val_interval', 1))
    metric = getattr(args, 'selection_metric', 'miou')
    model = model.to(device)

    train_loader, val_loader = create_data_loaders(
        train_dataset, val_dataset, args.batch_size * n_gpu, args.num_workers, args.seed,
        sampler=getattr(args, 'balanced_sampler', None))
    steps_per_epoch = max(1, len(train_loader) // accumulation_steps)

    use_cb_loss = getattr(args, 'use_cb_loss', False)
    class_weights = compute_class_weights(
        train_dataset, args.num_classes, method='ens' if use_cb_loss else 'sqrt_inverse',
        beta=getattr(args, 'cb_beta', 0.9999)).to(device)
    focal_gamma = getattr(args, 'focal_gamma', spec.default_focal_gamma)
    criterion = SegmentationLoss(args.num_classes, class_weights, spec, focal_gamma, use_cb_loss).to(device)

    print("\nOptimizer (AdamW):")
    optimizer = create_optimizer(model, args.base_lr, spec)
    schedule = LearningRateSchedule(
        optimizer, args.scheduler_type, args.max_epochs, steps_per_epoch,
        warmup_epochs=getattr(args, 'warmup_epochs', 0), onecycle_rise=spec.onecycle_rise)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    freeze_encoder = getattr(args, 'freeze_encoder', False)
    freeze_epochs = getattr(args, 'freeze_epochs', 0)

    resumed = resume_training(args, output_dir, model, optimizer, schedule, scaler)
    start_epoch = resumed.get('epoch', -1) + 1
    best = {'score': resumed.get('best_score', -math.inf), 'epoch': resumed.get('best_epoch', -1),
            'loss': resumed.get('best_val_loss', math.inf)}
    epochs_without_improvement = resumed.get('epochs_without_improvement', 0)

    if freeze_encoder and (freeze_epochs == 0 or start_epoch < freeze_epochs):
        model.freeze_encoder()
    parallel = nn.DataParallel(model) if n_gpu > 1 else model

    log(f"{spec.name}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
        f"{len(train_dataset)} training and {len(val_dataset)} validation patches")
    log(f"batch size {args.batch_size * n_gpu} x {accumulation_steps}, {steps_per_epoch} steps per epoch, "
        f"{args.scheduler_type}, warm-up {schedule.warmup_epochs:g} epochs, AMP {'on' if use_amp else 'off'}, "
        f"best model by validation {metric}")
    writer = SummaryWriter(os.path.join(output_dir, 'tensorboard_logs'))

    epoch = start_epoch - 1
    for epoch in range(start_epoch, args.max_epochs):
        started = time.time()
        if freeze_encoder and 0 < freeze_epochs == epoch:
            model.unfreeze_encoder()
            schedule.unfrozen_at = epoch

        losses, skipped = train_one_epoch(parallel, train_loader, criterion, optimizer, schedule, scaler, epoch,
                                          device, accumulation_steps)
        if not losses:
            raise RuntimeError(f"Every training loss in epoch {epoch + 1} was NaN or infinite. "
                               "Lower --base_lr or train with --amp_opt_level O0.")
        for name, value in losses.items():
            writer.add_scalar(f'Train/{name}', value, epoch)
        for group in optimizer.param_groups:
            writer.add_scalar(f"LR/{group['name']}", group['lr'], epoch)
        message = f"epoch {epoch + 1}/{args.max_epochs}  train {losses['total']:.4f}"
        # A few skipped steps at the start are normal while the AMP loss scale settles.
        if skipped > max(5, 0.05 * steps_per_epoch):
            message += f"  WARNING: {skipped}/{steps_per_epoch} updates skipped (gradient overflow)"

        if (epoch + 1) % val_interval and epoch + 1 < args.max_epochs:
            log(message)
            continue

        result, class_iou = validate(parallel, val_loader, criterion, args.num_classes, device, use_amp)
        for name, value in result.items():
            writer.add_scalar(f'Val/{name}', value, epoch)
        score = -result['main'] if metric == 'loss' else result[metric]
        improved = score > best['score']
        if improved:
            best = {'score': score, 'epoch': epoch, 'loss': result['main']}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += val_interval
        schedule.on_validation(score)

        ious = ' '.join('-' if math.isnan(v) else f'{v:.3f}' for v in class_iou)
        log(f"{message}  val {result['main']:.4f}  mIoU {result['miou']:.4f}  F1 {result['f1']:.4f}  "
            f"[{ious}]  {time.time() - started:.0f}s{'  *best*' if improved else ''}")

        state = {
            'epoch': epoch,
            'best_score': best['score'],
            'best_epoch': best['epoch'],
            'best_val_loss': best['loss'],
            'val_miou': result['miou'],
            'val_f1': result['f1'],
            'selection_metric': metric,
            'epochs_without_improvement': epochs_without_improvement,
        }
        save = functools.partial(save_checkpoint, model=model, optimizer=optimizer, schedule=schedule,
                                 scaler=scaler, state=state)
        if improved:
            save(os.path.join(output_dir, BEST_CHECKPOINT))
        if (epoch + 1) % 100 == 0:
            save(os.path.join(output_dir, f'epoch_{epoch + 1}.pth'))

        if epochs_without_improvement >= args.patience:
            log(f"Early stopping: no better validation {metric} for {epochs_without_improvement} epochs")
            break

    writer.close()
    shown = -best['score'] if metric == 'loss' else best['score']
    summary = f"Finished after epoch {epoch + 1}. Best validation {metric}: {shown:.4f} (epoch {best['epoch'] + 1})"
    log(summary)
    return summary

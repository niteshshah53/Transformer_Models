"""Test code shared by Hybrid-1 (``models/network``) and Hybrid-2 (``models/hybrid``).

A page is predicted patch by patch, stitched together and compared with the full
page ground truth. The architecture is read from the checkpoint, so it cannot
differ from the trained one.

Metrics: true/false positives are summed over all test pages, then precision,
recall, F1 and IoU are computed per class and averaged over all classes.
"""

import json
import logging
import os
import random
import re
import sys
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

# Read by CUDA when it starts, needed for deterministic matrix products
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from PIL import Image

from .pretrained import load_checkpoint_file
from .segmentation_training import BEST_CHECKPOINT, CLASS_COLORS

IMAGE_EXTENSIONS = ('.jpg', '.png', '.tif', '.tiff')
MASK_EXTENSIONS = ('.png', '.jpg', '.tif', '.tiff')
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CLASS_NAMES = {
    6: ['Background', 'Paratext', 'Decoration', 'Main Text', 'Title', 'Chapter Headings'],
    5: ['Background', 'Paratext', 'Decoration', 'Main Text', 'Title'],
    4: ['Background', 'Comment', 'Decoration', 'Main Text'],
}
# Manuscripts whose results are averaged together
MANUSCRIPT_GROUPS = (
    ('Latin2', 'Latin14396', 'Latin16746', 'Syr341'),
    ('Latin2FS', 'Latin14396FS', 'Latin16746FS', 'Syr341FS'),
    ('CB55', 'CSG18', 'CSG863'),
)


@dataclass
class CRFParameters:
    spatial_weight: float
    spatial_x_stddev: float
    spatial_y_stddev: float
    color_weight: float
    color_stddev: float
    iterations: int


@dataclass
class TestingSpec:
    """What differs between the models."""
    name: str
    build_model: Callable    # model_config from the checkpoint -> model
    crf: CRFParameters
    # Command line flag -> model option, to point out flags that contradict the checkpoint
    flag_options: dict = field(default_factory=dict)


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------
def add_common_arguments(parser):
    """Arguments of both test scripts. The architecture flags are added by each script."""
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory with the trained checkpoint (best_model_latest.pth)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Test this checkpoint file instead of the best one in --output_dir')
    parser.add_argument('--dataset', type=str, default='UDIADS_BIB', choices=['UDIADS_BIB', 'DIVAHISDB'],
                        help='Dataset to test on')
    parser.add_argument('--manuscript', type=str, required=True,
                        help='Manuscript to test, e.g. Latin2, Syr341FS or CB55')
    parser.add_argument('--udiadsbib_root', type=str, default='../../U-DIADS-Bib-MS_patched',
                        help='Patched U-DIADS-Bib folder. The full pages are read from the same path without "_patched"')
    parser.add_argument('--divahisdb_root', type=str, default='../../DivaHisDB_patched',
                        help='Patched DivaHisDB folder. The full pages are read from the same path without "_patched"')
    parser.add_argument('--use_patched_data', action='store_true',
                        help='Kept for existing scripts: testing always uses the pre-generated patches')
    parser.add_argument('--batch_size', type=int, default=24,
                        help='Patches per batch (with --use_tta, four times as many images)')
    parser.add_argument('--use_tta', action='store_true',
                        help='Average the predictions for the patch, its two mirror images and a 90 degree rotation')
    parser.add_argument('--use_crf', action='store_true',
                        help='Refine the predictions with a DenseCRF (needs pydensecrf2)')
    parser.add_argument('--is_savenii', action='store_true',
                        help='Save the predictions and a comparison with the ground truth')
    parser.add_argument('--deterministic', type=int, default=1, help='1: reproducible results, 0: faster')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed')
    parser.add_argument('--amp_opt_level', '--amp-opt-level', type=str, default='O1',
                        help='O0: full precision, otherwise mixed precision')

    unused = parser.add_argument_group('accepted for existing scripts, without effect on testing')
    unused.add_argument('--cfg', type=str)
    unused.add_argument('--yaml', type=str)
    unused.add_argument('--num_classes', type=int)
    unused.add_argument('--img_size', type=int)
    unused.add_argument('--test_save_dir', type=str)
    unused.add_argument('--use_baseline', action='store_true')
    unused.add_argument('--opts', nargs='*')
    unused.add_argument('--zip', action='store_true')
    unused.add_argument('--cache_mode', '--cache-mode', type=str)
    unused.add_argument('--resume', type=str)
    unused.add_argument('--accumulation_steps', '--accumulation-steps', type=int)
    unused.add_argument('--use_checkpoint', '--use-checkpoint', action='store_true')
    unused.add_argument('--tag', type=str)
    unused.add_argument('--eval', action='store_true')
    unused.add_argument('--throughput', action='store_true')


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
def load_trained_model(args, spec, num_classes, device, log):
    """Rebuild the trained model from its checkpoint."""
    if args.checkpoint:
        path = args.checkpoint
    else:
        path = os.path.join(args.output_dir, BEST_CHECKPOINT)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No checkpoint at {path}. Train the model first or pass --checkpoint.")

    checkpoint = load_checkpoint_file(path)
    options = checkpoint.get('model_config') if isinstance(checkpoint, dict) else None
    if not options:
        raise ValueError(
            f"{path} does not describe its architecture. It was saved before the hybrid models were corrected, "
            "and its weights do not fit the corrected models. Train the model again.")
    if options['num_classes'] != num_classes:
        raise ValueError(f"{path} was trained with {options['num_classes']} classes, "
                         f"but {args.manuscript} has {num_classes}")

    model = spec.build_model(options)
    model.load_state_dict(checkpoint['model_state'])
    log(f"{spec.name} from {path}, epoch {checkpoint.get('epoch', -1) + 1}, "
        f"validation mIoU {checkpoint.get('val_miou', float('nan')):.4f}")
    for flag, option in spec.flag_options.items():
        requested, trained = getattr(args, flag, None), options.get(option)
        if requested is not None and requested != trained:
            log(f"  Note: --{flag} is {requested} here, but the model was trained with {trained}. "
                "The checkpoint decides.")
    return model.to(device).eval(), options


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def dataset_paths(args):
    """Return (folder with test patches, folder with full pages, folder with full masks)."""
    name = args.manuscript
    if args.dataset == 'UDIADS_BIB':
        root = args.udiadsbib_root.rstrip('/\\')
        pages = root.replace('_patched', '')
        images, masks = f'{pages}/{name}/img-{name}/test', f'{pages}/{name}/pixel-level-gt-{name}/test'
    else:
        root = args.divahisdb_root.rstrip('/\\')
        pages = root.replace('_patched', '')
        images, masks = f'{pages}/img/{name}/test', f'{pages}/pixel-level-gt/{name}/test'
    return f'{root}/{name}/Image/test', images, masks


def group_patches(patch_dir):
    """Return {page name: [(patch number, path), ...]} for files named <page>_<number>.png."""
    if not os.path.isdir(patch_dir):
        raise FileNotFoundError(f"Patch folder not found: {patch_dir}\nThe dataset root must be the patched dataset, "
                                "e.g. ../../U-DIADS-Bib-MS_patched.")
    pages = defaultdict(list)
    for filename in os.listdir(patch_dir):
        match = re.fullmatch(r'(.+)_(\d+)\.png', filename)
        if match:
            pages[match.group(1)].append((int(match.group(2)), os.path.join(patch_dir, filename)))
    if not pages:
        raise FileNotFoundError(f"No patches named <page>_<number>.png in {patch_dir}")
    return {page: sorted(patches) for page, patches in sorted(pages.items())}


def find_file(folder, name, extensions):
    for extension in extensions:
        path = os.path.join(folder, name + extension)
        if os.path.exists(path):
            return path
    return None


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def mask_to_classes(rgb, dataset, num_classes):
    if dataset == 'UDIADS_BIB':
        from datasets.dataset_udiadsbib_2 import rgb_to_class
        return rgb_to_class(rgb, num_classes)
    from datasets.dataset_divahisdb import rgb_to_class
    return rgb_to_class(rgb)


def fit_to(array, shape, mode='constant'):
    """Crop or pad ``array`` at the right and bottom to (height, width)."""
    array = array[:shape[0], :shape[1]]
    padding = [(0, shape[0] - array.shape[0]), (0, shape[1] - array.shape[1])] + [(0, 0)] * (array.ndim - 2)
    return np.pad(array, padding, mode=mode)


# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
def _probabilities(model, images, use_amp):
    with torch.autocast(images.device.type, enabled=use_amp):
        outputs = model(images)
    logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
    return logits.float().softmax(dim=1)


def predict_batch(model, images, use_tta, use_amp):
    """Class probabilities (B, classes, H, W)."""
    if not use_tta:
        return _probabilities(model, images, use_amp)
    variants = torch.cat([images, images.flip(3), images.flip(2), images.rot90(1, dims=(2, 3))])
    plain, mirrored, flipped, rotated = _probabilities(model, variants, use_amp).chunk(4)
    return (plain + mirrored.flip(3) + flipped.flip(2) + rotated.rot90(-1, dims=(2, 3))) / 4


@torch.no_grad()
def predict_page(model, patches, page_size, patch_size, num_classes, batch_size, use_tta, use_amp, device):
    """Stitch the patches of one page.

    The patches are a grid without overlap that is numbered row by row. It
    leaves out the rest at the right and bottom if the page size is no multiple
    of the patch size.

    Returns:
        probabilities (H, W, classes) with H and W rounded up to whole patches, and
        a mask (H, W) of the area that is covered by patches
    """
    width, height = page_size
    columns, rows = max(width // patch_size, 1), max(height // patch_size, 1)
    if patches[-1][0] >= columns * rows:
        raise ValueError(f"Patch number {patches[-1][0]} does not fit a page with {columns} x {rows} patches. "
                         "The patches were cut from another version of the page.")
    shape = (-(-height // patch_size) * patch_size, -(-width // patch_size) * patch_size)
    page = np.zeros((*shape, num_classes), dtype=np.float32)
    covered = np.zeros(shape, dtype=bool)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    for start in range(0, len(patches), batch_size):
        batch = patches[start:start + batch_size]
        images = torch.from_numpy(np.stack([read_rgb(path) for _, path in batch])).to(device)
        images = (images.permute(0, 3, 1, 2).float() / 255 - mean) / std  # as in the training loaders
        probabilities = predict_batch(model, images, use_tta, use_amp).permute(0, 2, 3, 1).cpu().numpy()
        for (number, _), patch in zip(batch, probabilities):
            y, x = number // columns * patch_size, number % columns * patch_size
            page[y:y + patch_size, x:x + patch_size] = patch
            covered[y:y + patch_size, x:x + patch_size] = True
    return page, covered


def import_densecrf():
    try:
        import pydensecrf.densecrf as densecrf
        import pydensecrf.utils as utils
    except ImportError:
        try:
            import pydensecrf2.densecrf as densecrf
            import pydensecrf2.utils as utils
        except ImportError:
            raise ImportError("--use_crf needs pydensecrf2: pip install pydensecrf2") from None
    return densecrf, utils


def refine_with_crf(probabilities, image, parameters):
    """DenseCRF: neighbouring pixels, and nearby pixels of similar colour, prefer the same class."""
    densecrf, utils = import_densecrf()
    height, width, num_classes = probabilities.shape
    crf = densecrf.DenseCRF2D(width, height, num_classes)
    crf.setUnaryEnergy(utils.unary_from_softmax(np.ascontiguousarray(probabilities.transpose(2, 0, 1))))
    # Both functions expect the axes in the order (height, width).
    sdims = (parameters.spatial_y_stddev, parameters.spatial_x_stddev)
    crf.addPairwiseEnergy(utils.create_pairwise_gaussian(sdims=sdims, shape=(height, width)),
                          compat=parameters.spatial_weight)
    crf.addPairwiseEnergy(
        utils.create_pairwise_bilateral(sdims=sdims, schan=(parameters.color_stddev,) * 3,
                                        img=np.ascontiguousarray(image), chdim=2),
        compat=parameters.color_weight)
    return np.array(crf.inference(parameters.iterations)).reshape(num_classes, height, width).argmax(axis=0)


# ----------------------------------------------------------------------
# Metrics and output
# ----------------------------------------------------------------------
def confusion_matrix(truth, prediction, num_classes):
    """Pixel counts, rows: ground truth, columns: prediction."""
    index = truth.ravel().astype(np.int64) * num_classes + prediction.ravel()
    return np.bincount(index, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def compute_metrics(confusion):
    """Per-class arrays. A class that occurs in neither ground truth nor prediction counts as 0."""
    tp = np.diag(confusion).astype(np.float64)
    fp, fn = confusion.sum(axis=0) - tp, confusion.sum(axis=1) - tp
    eps = 1e-8
    precision, recall = tp / (tp + fp + eps), tp / (tp + fn + eps)
    return {
        'precision': precision,
        'recall': recall,
        'f1': 2 * precision * recall / (precision + recall + eps),
        'iou': tp / (tp + fp + fn + eps),
    }


def log_mean_metrics(log, precision, recall, f1, iou):
    # aggregate_results.py searches the logs for these lines.
    log(f"Mean Precision: {precision:.4f}")
    log(f"Mean Recall:    {recall:.4f}")
    log(f"Mean F1-Score:  {f1:.4f}")
    log(f"Mean IoU:       {iou:.4f}")


def save_prediction(folder, name, prediction, truth, image, num_classes):
    """Save the prediction in the dataset's colours and, with ground truth, a side-by-side comparison."""
    colors = np.array(CLASS_COLORS[num_classes], dtype=np.uint8)
    os.makedirs(os.path.join(folder, 'result'), exist_ok=True)
    Image.fromarray(colors[prediction]).save(os.path.join(folder, 'result', f'{name}.png'))
    if truth is None:
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(15, 8))
    panels = (('Original Image', image), ('Prediction', colors[prediction]), ('Ground Truth', colors[truth]))
    for axis, (title, content) in zip(axes, panels):
        axis.set_title(title)
        axis.axis('off')
        if content is not None:
            axis.imshow(content)
    os.makedirs(os.path.join(folder, 'compare'), exist_ok=True)
    figure.savefig(os.path.join(folder, 'compare', f'{name}_compare.png'), bbox_inches='tight', dpi=150)
    plt.close(figure)


def metrics_directory(args):
    """Folder that holds the results of all manuscripts: the parent of <output_dir> = .../<manuscript>."""
    output_dir = os.path.normpath(args.output_dir)
    return os.path.dirname(output_dir) or '.' if os.path.basename(output_dir) == args.manuscript else output_dir


def save_metrics(args, metrics, num_classes, num_pages):
    data = {
        'manuscript': args.manuscript,
        **{f'mean_{name}': float(values.mean()) for name, values in metrics.items()},
        'num_images': num_pages,
        'use_tta': args.use_tta,
        'use_crf': args.use_crf,
        'per_class': {name: {metric: float(values[i]) for metric, values in metrics.items()}
                      for i, name in enumerate(CLASS_NAMES[num_classes])},
    }
    path = os.path.join(metrics_directory(args), f'metrics_{args.manuscript}.json')
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2)
    return path


def log_average_over_manuscripts(args, log):
    """Average over all manuscripts of the dataset that have been tested so far."""
    group = next((g for g in MANUSCRIPT_GROUPS if args.manuscript in g), None)
    if group is None:
        return
    results = {}
    for manuscript in group:
        path = os.path.join(metrics_directory(args), f'metrics_{manuscript}.json')
        if os.path.exists(path):
            with open(path, encoding='utf-8') as file:
                results[manuscript] = json.load(file)
    if len(results) < 2:
        return
    log("=" * 80)
    log(f"AVERAGE OVER {len(results)} OF {len(group)} MANUSCRIPTS: {', '.join(results)}")
    missing = [m for m in group if m not in results]
    if missing:
        log(f"Not tested yet: {', '.join(missing)}")
    settings = {(r.get('use_tta'), r.get('use_crf')) for r in results.values()}
    if len(settings) > 1:
        log("WARNING: these results were produced with different --use_tta / --use_crf settings")
    # Not "Mean ...:", so that a log contains only one such value per manuscript.
    for label, key in (('Precision', 'mean_precision'), ('Recall', 'mean_recall'), ('F1-Score', 'mean_f1'),
                       ('IoU', 'mean_iou')):
        log(f"Average {label + ':':<11}{np.mean([r[key] for r in results.values()]):.4f}")
    log("=" * 80)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def setup_logging(output_dir):
    logger = logging.getLogger('hybrid_testing')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    for handler in (logging.FileHandler(os.path.join(output_dir, 'test_log.txt'), mode='w', encoding='utf-8'),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(handler)
    return logger


def make_reproducible(args):
    torch.backends.cudnn.benchmark = not args.deterministic
    torch.backends.cudnn.deterministic = bool(args.deterministic)
    torch.use_deterministic_algorithms(bool(args.deterministic), warn_only=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)


def run_testing(args, spec, log):
    """Predict and evaluate all test pages of one manuscript. Returns the per-class metrics."""
    make_reproducible(args)
    if args.use_crf:
        import_densecrf()  # fail before the predictions, not after
    if args.dataset == 'DIVAHISDB':
        num_classes = 4
    else:
        num_classes = 5 if args.manuscript in ('Syr341', 'Syr341FS') else 6
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda' and args.amp_opt_level != 'O0'

    patch_dir, image_dir, mask_dir = dataset_paths(args)
    pages = group_patches(patch_dir)
    model, options = load_trained_model(args, spec, num_classes, device, log)
    patch_size = options.get('img_size', 224)
    log(f"{args.dataset} {args.manuscript}: {len(pages)} test pages, {sum(map(len, pages.values()))} patches, "
        f"TTA {'on' if args.use_tta else 'off'}, CRF {'on' if args.use_crf else 'off'}, "
        f"AMP {'on' if use_amp else 'off'}")
    if args.use_crf:
        log(f"  {spec.crf}")

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    evaluated = 0
    for name, patches in pages.items():
        image_path = find_file(image_dir, name, IMAGE_EXTENSIONS)
        mask_path = find_file(mask_dir, name, MASK_EXTENSIONS)
        if image_path is None and mask_path is None:
            raise FileNotFoundError(f"Page {name} is neither in {image_dir} nor in {mask_dir}. "
                                    "Its size is needed to put the patches together.")
        with Image.open(image_path or mask_path) as page_image:
            page_size = page_image.size
        probabilities, covered = predict_page(model, patches, page_size, patch_size, num_classes, args.batch_size,
                                              args.use_tta, use_amp, device)
        image = None
        if image_path is not None and (args.use_crf or args.is_savenii):
            image = fit_to(read_rgb(image_path), covered.shape, mode='edge')

        if args.use_crf:
            if image is None:
                raise FileNotFoundError(f"The CRF needs the page image {name} in {image_dir}")
            probabilities[~covered] = 1 / num_classes
            prediction = refine_with_crf(probabilities, image, spec.crf)
        else:
            prediction = probabilities.argmax(axis=2)
        prediction = np.where(covered, prediction, 0).astype(np.uint8)

        truth = None
        if mask_path is not None:
            truth = fit_to(mask_to_classes(read_rgb(mask_path), args.dataset, num_classes), covered.shape)
            confusion += confusion_matrix(truth, prediction, num_classes)
            evaluated += 1
        log(f"  {name}: {len(patches)} patches" + ('' if truth is not None else ', NO GROUND TRUTH, not evaluated'))
        if args.is_savenii:
            save_prediction(os.path.join(args.output_dir, 'predictions'), name, prediction, truth, image, num_classes)

    if evaluated == 0:
        raise FileNotFoundError(f"No ground truth found in {mask_dir}, so there are no metrics")

    metrics = compute_metrics(confusion)
    log(f"\nMetrics over {evaluated} pages")
    log("-" * 80)
    for i, class_name in enumerate(CLASS_NAMES[num_classes]):
        note = '' if confusion[i].sum() else '  (not in the ground truth)'
        log(f"{class_name:<17} Precision={metrics['precision'][i]:.4f}  Recall={metrics['recall'][i]:.4f}  "
            f"F1={metrics['f1'][i]:.4f}  IoU={metrics['iou'][i]:.4f}{note}")
    log("-" * 80)
    log_mean_metrics(log, **{name: values.mean() for name, values in metrics.items()})
    log(f"Saved to {save_metrics(args, metrics, num_classes, evaluated)}\n")
    log_average_over_manuscripts(args, log)
    return metrics


def main(parser, spec):
    """Entry point of both test scripts. Exits with status 1 on any error."""
    args = parser.parse_args()
    if not os.path.isdir(args.output_dir):
        sys.exit(f"ERROR: output directory not found: {args.output_dir}")
    logger = setup_logging(args.output_dir)
    try:
        run_testing(args, spec, logger.info)
    except (FileNotFoundError, ValueError, ImportError) as error:
        logger.error(f"ERROR: {error}")
        sys.exit(1)
    except Exception:
        logger.error(f"ERROR: testing failed\n{traceback.format_exc()}")
        sys.exit(1)
    logger.info("=== TESTING COMPLETED SUCCESSFULLY ===")

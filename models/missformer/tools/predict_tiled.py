#!/usr/bin/env python3
"""
Tiled full-page inference for MissFormer.

This script keeps the original page resolution and runs inference tile-by-tile
to better match patch-based training/testing behavior.

Example:
python tools/predict_tiled.py \
  --input path/to/page.jpg \
  --output Results/predictions/page_mask.png \
  --checkpoint path/to/best_model_latest.pth \
  --num_classes 5 \
  --tile_size 224
"""

import argparse
import csv
import math
import os

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF

from predict import UDIADS_BIB_CLASS_COLORS, load_model, save_outputs


def get_args():
    parser = argparse.ArgumentParser(description="Tiled full-page inference for MissFormer")
    parser.add_argument("--input", type=str, required=True, help="Path to input image")
    parser.add_argument("--output", type=str, required=True, help="Path to output color mask PNG")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .pth")
    parser.add_argument("--num_classes", type=int, default=5, help="Number of classes")
    parser.add_argument("--tile_size", type=int, default=224, help="Tile size (and stride)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device: auto (prefer CUDA), cpu, or cuda",
    )
    parser.add_argument(
        "--save_resized_input",
        action="store_true",
        help="Save a resized preview image next to outputs (for consistency with predict.py)",
    )
    parser.add_argument(
        "--save_confidence_map",
        action="store_true",
        help="Save per-page uncertainty heatmap PNG next to output mask",
    )
    parser.add_argument(
        "--confidence_style",
        type=str,
        default="gray",
        choices=["gray", "red"],
        help="Visualization style for uncertainty heatmap",
    )
    parser.add_argument(
        "--confidence_csv",
        type=str,
        default=None,
        help="Optional CSV path to save per-page mean confidence",
    )
    return parser.parse_args()


def validate_args(args):
    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Input image not found: {args.input}")
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.num_classes < 1 or args.num_classes > len(UDIADS_BIB_CLASS_COLORS):
        raise ValueError(
            f"num_classes must be in [1, {len(UDIADS_BIB_CLASS_COLORS)}], got {args.num_classes}"
        )
    if args.tile_size < 1:
        raise ValueError(f"tile_size must be >= 1, got {args.tile_size}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested but CUDA is not available")


def resolve_device(device_arg):
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_and_pad_image(image_path, tile_size):
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    height, width = image_np.shape[:2]
    pad_h = (tile_size - (height % tile_size)) % tile_size
    pad_w = (tile_size - (width % tile_size)) % tile_size

    padded = np.pad(
        image_np,
        ((0, pad_h), (0, pad_w), (0, 0)),
        mode="constant",
        constant_values=0,
    )

    return image, image_np, padded, height, width, pad_h, pad_w


def uncertainty_to_rgb(uncertainty_map, style="gray"):
    uncertainty = np.clip(uncertainty_map, 0.0, 1.0)
    intensity = np.round(uncertainty * 255.0).astype(np.uint8)

    if style == "gray":
        return np.repeat(intensity[..., None], 3, axis=2)

    rgb = np.zeros((intensity.shape[0], intensity.shape[1], 3), dtype=np.uint8)
    rgb[..., 0] = intensity
    return rgb


def save_uncertainty_heatmap(confidence_map, output_path, style="gray"):
    uncertainty_map = 1.0 - np.clip(confidence_map, 0.0, 1.0)
    rgb_map = uncertainty_to_rgb(uncertainty_map, style=style)

    out_dir = os.path.dirname(output_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    stem, _ = os.path.splitext(output_path)

    heatmap_path = stem + "_uncertainty.png"
    Image.fromarray(rgb_map).save(heatmap_path)
    print(f"Saved uncertainty heatmap: {heatmap_path}")
    return heatmap_path


def write_mean_confidence_csv(csv_path, rows):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["filename", "mean_confidence"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


@torch.inference_mode()
def infer_tiled(model, padded_image_np, tile_size, device, return_confidence=False):
    padded_h, padded_w = padded_image_np.shape[:2]
    full_pred = np.zeros((padded_h, padded_w), dtype=np.uint8)
    full_confidence = np.zeros((padded_h, padded_w), dtype=np.float32) if return_confidence else None

    tiles_y = padded_h // tile_size
    tiles_x = padded_w // tile_size
    total_tiles = tiles_y * tiles_x
    processed = 0

    for y in range(0, padded_h, tile_size):
        for x in range(0, padded_w, tile_size):
            tile_np = padded_image_np[y:y + tile_size, x:x + tile_size]
            tile_pil = Image.fromarray(tile_np)
            tile_tensor = TF.to_tensor(tile_pil).unsqueeze(0).to(device)

            logits = model(tile_tensor)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            full_pred[y:y + tile_size, x:x + tile_size] = pred

            if return_confidence:
                confidence = torch.softmax(logits, dim=1).amax(dim=1).squeeze(0).cpu().numpy().astype(np.float32)
                full_confidence[y:y + tile_size, x:x + tile_size] = confidence

            processed += 1
            if processed % 100 == 0 or processed == total_tiles:
                print(f"Processed tiles: {processed}/{total_tiles}")

    if return_confidence:
        return full_pred, full_confidence
    return full_pred


def main():
    args = get_args()
    validate_args(args)

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    print("Loading model...")
    model = load_model(args.checkpoint, args.num_classes, device)

    print("Loading and padding image...")
    image_pil, image_np, padded_np, h, w, pad_h, pad_w = load_and_pad_image(args.input, args.tile_size)
    padded_h, padded_w = padded_np.shape[:2]

    print(f"Original size: {w}x{h}")
    print(f"Padding (bottom, right): ({pad_h}, {pad_w})")
    print(f"Padded size: {padded_w}x{padded_h}")
    print(f"Tile size/stride: {args.tile_size}")
    print(f"Total tiles: {math.ceil(padded_h / args.tile_size) * math.ceil(padded_w / args.tile_size)}")

    print("Running tiled inference...")
    need_confidence = args.save_confidence_map or (args.confidence_csv is not None)
    if need_confidence:
        full_pred_padded, full_confidence_padded = infer_tiled(
            model,
            padded_np,
            args.tile_size,
            device,
            return_confidence=True,
        )
    else:
        full_pred_padded = infer_tiled(model, padded_np, args.tile_size, device)
        full_confidence_padded = None

    # Crop back to original size.
    full_pred = full_pred_padded[:h, :w]
    full_confidence = full_confidence_padded[:h, :w] if full_confidence_padded is not None else None

    class_colors = UDIADS_BIB_CLASS_COLORS[:args.num_classes]

    # Optional preview image: keep original page if requested.
    preview_image = image_pil if args.save_resized_input else None

    print("Saving outputs...")
    save_outputs(full_pred, args.output, class_colors, resized_input=preview_image)

    if args.save_confidence_map and full_confidence is not None:
        save_uncertainty_heatmap(full_confidence, args.output, style=args.confidence_style)

    if args.confidence_csv is not None and full_confidence is not None:
        write_mean_confidence_csv(
            args.confidence_csv,
            [
                {
                    "filename": os.path.basename(args.input),
                    "mean_confidence": round(float(full_confidence.mean()), 6),
                }
            ],
        )
        print(f"Saved confidence CSV: {args.confidence_csv}")

    print("Done.")


if __name__ == "__main__":
    main()

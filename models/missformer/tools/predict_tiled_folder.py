#!/usr/bin/env python3
"""
Tiled batch inference for MissFormer on a folder of full-page images.

Example:
python tools/predict_tiled_folder.py \
  --input_dir path/to/images \
  --output_dir Results/predictions/tiled_batch \
  --checkpoint path/to/best_model_latest.pth \
  --num_classes 5 \
  --tile_size 224
"""

import argparse
import csv
import glob
import os
import time

import numpy as np
import torch

from predict import UDIADS_BIB_CLASS_COLORS, load_model, save_outputs
from predict_tiled import (
    infer_tiled,
    load_and_pad_image,
    save_uncertainty_heatmap,
    write_mean_confidence_csv,
)


SUPPORTED_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff", "*.bmp")


def get_args():
    parser = argparse.ArgumentParser(description="Tiled folder inference for MissFormer")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing input images")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save output masks")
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
        "--stats_csv",
        type=str,
        default=None,
        help="CSV file path for per-image stats (default: <output_dir>/stats.csv)",
    )
    parser.add_argument(
        "--save_resized_input",
        action="store_true",
        help="Also save original input image copy next to outputs",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=0,
        help="Process at most N images (0 means all)",
    )
    parser.add_argument(
        "--save_confidence_map",
        action="store_true",
        help="Save per-page uncertainty heatmap PNG next to each output mask",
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
        help="Optional CSV path for per-page mean confidence",
    )
    return parser.parse_args()


def validate_args(args):
    if not os.path.isdir(args.input_dir):
        raise NotADirectoryError(f"Input directory not found: {args.input_dir}")
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.num_classes < 1 or args.num_classes > len(UDIADS_BIB_CLASS_COLORS):
        raise ValueError(
            f"num_classes must be in [1, {len(UDIADS_BIB_CLASS_COLORS)}], got {args.num_classes}"
        )
    if args.tile_size < 1:
        raise ValueError(f"tile_size must be >= 1, got {args.tile_size}")
    if args.max_images < 0:
        raise ValueError(f"max_images must be >= 0, got {args.max_images}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested but CUDA is not available")


def resolve_device(device_arg):
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def collect_images(input_dir):
    image_paths = []
    for ext in SUPPORTED_EXTENSIONS:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
    return sorted(set(image_paths))


def compute_class_percentages(mask, num_classes):
    total = mask.size
    values, counts = np.unique(mask, return_counts=True)
    freq = {int(v): int(c) for v, c in zip(values, counts)}
    percentages = []
    for class_id in range(num_classes):
        pct = (100.0 * freq.get(class_id, 0)) / float(total)
        percentages.append(pct)
    return percentages


def write_stats_csv(stats_csv_path, rows, num_classes):
    fieldnames = [
        "filename",
        "height",
        "width",
        "pad_h",
        "pad_w",
        "tile_size",
        "tiles_total",
        "time_seconds",
    ]
    fieldnames.extend([f"class_{i}_pct" for i in range(num_classes)])

    os.makedirs(os.path.dirname(stats_csv_path) or ".", exist_ok=True)
    with open(stats_csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    args = get_args()
    validate_args(args)

    image_paths = collect_images(args.input_dir)
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in: {args.input_dir}")

    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]

    os.makedirs(args.output_dir, exist_ok=True)
    stats_csv_path = args.stats_csv or os.path.join(args.output_dir, "stats.csv")

    device = resolve_device(args.device)
    class_colors = UDIADS_BIB_CLASS_COLORS[:args.num_classes]

    print(f"Using device: {device}")
    print("Loading model...")
    model = load_model(args.checkpoint, args.num_classes, device)
    print(f"Processing {len(image_paths)} images")

    ok_count = 0
    fail_count = 0
    total_time = 0.0
    total_tiles = 0
    stats_rows = []
    confidence_rows = []
    need_confidence = args.save_confidence_map or (args.confidence_csv is not None)

    for idx, image_path in enumerate(image_paths, start=1):
        base_name = os.path.basename(image_path)
        stem, _ = os.path.splitext(base_name)
        output_path = os.path.join(args.output_dir, f"{stem}.png")

        try:
            start = time.perf_counter()

            image_pil, _, padded_np, height, width, pad_h, pad_w = load_and_pad_image(image_path, args.tile_size)
            padded_h, padded_w = padded_np.shape[:2]
            tiles_total = (padded_h // args.tile_size) * (padded_w // args.tile_size)

            if need_confidence:
                pred_padded, confidence_padded = infer_tiled(
                    model,
                    padded_np,
                    args.tile_size,
                    device,
                    return_confidence=True,
                )
            else:
                pred_padded = infer_tiled(model, padded_np, args.tile_size, device)
                confidence_padded = None
            pred = pred_padded[:height, :width]
            confidence = confidence_padded[:height, :width] if confidence_padded is not None else None

            elapsed = time.perf_counter() - start
            total_time += elapsed
            total_tiles += tiles_total
            ok_count += 1

            preview_image = image_pil if args.save_resized_input else None
            save_outputs(pred, output_path, class_colors, resized_input=preview_image)

            if args.save_confidence_map and confidence is not None:
                save_uncertainty_heatmap(confidence, output_path, style=args.confidence_style)

            if confidence is not None:
                confidence_rows.append(
                    {
                        "filename": base_name,
                        "mean_confidence": round(float(confidence.mean()), 6),
                    }
                )

            class_pcts = compute_class_percentages(pred, args.num_classes)
            row = {
                "filename": base_name,
                "height": height,
                "width": width,
                "pad_h": pad_h,
                "pad_w": pad_w,
                "tile_size": args.tile_size,
                "tiles_total": tiles_total,
                "time_seconds": round(elapsed, 6),
            }
            for class_id, pct in enumerate(class_pcts):
                row[f"class_{class_id}_pct"] = round(pct, 6)
            stats_rows.append(row)

            print(f"[{idx}/{len(image_paths)}] OK   {base_name} ({elapsed:.3f}s, {tiles_total} tiles)")

        except Exception as exc:
            fail_count += 1
            print(f"[{idx}/{len(image_paths)}] FAIL {base_name} ({exc})")

    write_stats_csv(stats_csv_path, stats_rows, args.num_classes)

    if args.confidence_csv is not None:
        write_mean_confidence_csv(args.confidence_csv, confidence_rows)

    print("\nTiled batch inference finished")
    print(f"Successful: {ok_count}")
    print(f"Failed: {fail_count}")
    print(f"Stats CSV: {stats_csv_path}")
    if args.confidence_csv is not None:
        print(f"Confidence CSV: {args.confidence_csv}")

    if ok_count > 0:
        avg_time = total_time / ok_count
        pages_per_min = 60.0 / avg_time
        tiles_per_sec = total_tiles / total_time if total_time > 0 else 0.0

        print(f"Average time per page: {avg_time:.3f}s")
        print(f"Pages per minute: {pages_per_min:.2f}")
        print(f"Tiles per second: {tiles_per_sec:.2f}")


if __name__ == "__main__":
    main()

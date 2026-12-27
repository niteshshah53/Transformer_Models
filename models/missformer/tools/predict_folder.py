#!/usr/bin/env python3
"""
Batch inference for MissFormer on a folder of images.

Example:
python tools/predict_folder.py \
  --input_dir path/to/images \
  --output_dir Results/predictions/batch \
  --checkpoint path/to/best_model_latest.pth \
  --num_classes 5 \
  --img_size 224
"""

import argparse
import glob
import os
import time

from PIL import Image
import torch

from predict import (
    UDIADS_BIB_CLASS_COLORS,
    load_model,
    preprocess_image,
    run_inference,
    save_outputs,
)


SUPPORTED_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff", "*.bmp")


def get_args():
    parser = argparse.ArgumentParser(description="Folder inference for MissFormer")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory of input images")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save outputs")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .pth")
    parser.add_argument("--img_size", type=int, default=224, help="Inference image size")
    parser.add_argument("--num_classes", type=int, default=5, help="Number of classes")
    parser.add_argument(
        "--save_resized_input",
        action="store_true",
        help="Also save resized model input image for each sample",
    )
    return parser.parse_args()


def collect_images(input_dir):
    image_paths = []
    for ext in SUPPORTED_EXTENSIONS:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
    image_paths = sorted(set(image_paths))
    return image_paths


def validate_args(args):
    if not os.path.isdir(args.input_dir):
        raise NotADirectoryError(f"Input directory not found: {args.input_dir}")
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.num_classes < 1 or args.num_classes > len(UDIADS_BIB_CLASS_COLORS):
        raise ValueError(
            f"num_classes must be in [1, {len(UDIADS_BIB_CLASS_COLORS)}], got {args.num_classes}"
        )


def main():
    args = get_args()
    validate_args(args)

    image_paths = collect_images(args.input_dir)
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in: {args.input_dir}")

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("Loading model...")
    model = load_model(args.checkpoint, args.num_classes, device)

    class_colors = UDIADS_BIB_CLASS_COLORS[:args.num_classes]

    total_time = 0.0
    num_ok = 0
    num_failed = 0

    print(f"Found {len(image_paths)} images")
    for idx, image_path in enumerate(image_paths, start=1):
        file_name = os.path.basename(image_path)
        stem, _ = os.path.splitext(file_name)
        output_path = os.path.join(args.output_dir, f"{stem}.png")

        try:
            start = time.perf_counter()
            _, resized, image_tensor = preprocess_image(image_path, args.img_size, device)
            pred_mask = run_inference(model, image_tensor)
            save_outputs(
                pred_mask,
                output_path,
                class_colors,
                resized_input=resized if args.save_resized_input else None,
            )
            elapsed = time.perf_counter() - start
            total_time += elapsed
            num_ok += 1
            print(f"[{idx}/{len(image_paths)}] OK   {file_name} ({elapsed:.3f}s)")
        except Exception as exc:
            num_failed += 1
            print(f"[{idx}/{len(image_paths)}] FAIL {file_name} ({exc})")

    print("\nBatch inference finished")
    print(f"Successful: {num_ok}")
    print(f"Failed: {num_failed}")
    if num_ok > 0:
        avg_time = total_time / num_ok
        print(f"Average time per image: {avg_time:.3f}s")
        print(f"Throughput: {1.0 / avg_time:.2f} images/s")


if __name__ == "__main__":
    main()

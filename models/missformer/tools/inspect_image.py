#!/usr/bin/env python3
"""
Quick helper to inspect one input image before running predict.py.

Example:
python tools/inspect_image.py --input sample.jpg
"""

import argparse
import os

import numpy as np
from PIL import Image


def get_args():
    parser = argparse.ArgumentParser(description="Inspect image for inference readiness")
    parser.add_argument("--input", type=str, required=True, help="Path to input image")
    return parser.parse_args()


def main():
    args = get_args()
    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Input image not found: {args.input}")

    image = Image.open(args.input)
    rgb = image.convert("RGB")
    arr = np.array(rgb)

    print(f"File: {args.input}")
    print(f"Original mode: {image.mode}")
    print(f"RGB size (W,H): {rgb.size}")
    print(f"Array shape: {arr.shape}")
    print(f"Dtype: {arr.dtype}")
    print(f"Min/Max pixel: {arr.min()}/{arr.max()}")


if __name__ == "__main__":
    main()

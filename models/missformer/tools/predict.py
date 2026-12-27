#!/usr/bin/env python3
"""
Standalone single-image inference for MissFormer.

Example:
python tools/predict.py --input sample.jpg --output Results/predictions/prediction.png --checkpoint best_model_latest.pth
"""

import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

# MISSFormer.py is in the parent folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from MISSFormer import MISSFormer


# U-DIADS-Bib class colors from test.py (Syr341 uses first 5 classes)
UDIADS_BIB_CLASS_COLORS = [
    (0, 0, 0),       # 0: Background
    (255, 255, 0),   # 1: Paratext
    (0, 255, 255),   # 2: Decoration
    (255, 0, 255),   # 3: Main Text
    (255, 0, 0),     # 4: Title
    (0, 255, 0),     # 5: Chapter Headings
]


def get_args():
    parser = argparse.ArgumentParser(description="Single-image inference for MissFormer")
    parser.add_argument("--input", type=str, required=True, help="Path to input image")
    parser.add_argument("--output", type=str, required=True, help="Path to output color mask PNG")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .pth")
    parser.add_argument("--img_size", type=int, default=224, help="Inference image size")
    parser.add_argument("--num_classes", type=int, default=5, help="Number of classes")
    parser.add_argument(
        "--save_resized_input",
        action="store_true",
        help="Also save the resized model input image next to outputs",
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


def load_model(checkpoint_path, num_classes, device):
    model = MISSFormer(num_classes=num_classes).to(device)
    try:
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location=device)

    # Handle DataParallel checkpoints if needed.
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_image(image_path, img_size, device):
    image = Image.open(image_path).convert("RGB")
    resized = image.resize((img_size, img_size), Image.BILINEAR)
    image_tensor = TF.to_tensor(resized).unsqueeze(0).to(device)
    return image, resized, image_tensor


@torch.inference_mode()
def run_inference(model, image_tensor):
    logits = model(image_tensor)
    pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    return pred


def class_map_to_rgb(pred_mask, class_colors):
    h, w = pred_mask.shape
    rgb_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in enumerate(class_colors):
        rgb_mask[pred_mask == class_id] = color
    return rgb_mask


def save_outputs(pred_mask, output_path, class_colors, resized_input=None):
    out_dir = os.path.dirname(output_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    stem, ext = os.path.splitext(output_path)
    if ext.lower() != ".png":
        output_path = stem + ".png"
        stem = os.path.splitext(output_path)[0]

    raw_output_path = stem + "_raw.png"
    color_output_path = output_path

    rgb_mask = class_map_to_rgb(pred_mask, class_colors)
    Image.fromarray(pred_mask).save(raw_output_path)
    Image.fromarray(rgb_mask).save(color_output_path)

    if resized_input is not None:
        resized_input_path = stem + "_input_resized.png"
        resized_input.save(resized_input_path)
        print(f"Saved resized input: {resized_input_path}")

    print(f"Saved raw mask:   {raw_output_path}")
    print(f"Saved color mask: {color_output_path}")


def main():
    args = get_args()
    validate_args(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("Loading model...")
    model = load_model(args.checkpoint, args.num_classes, device)

    print("Preprocessing image...")
    _, resized, image_tensor = preprocess_image(args.input, args.img_size, device)

    print("Running inference...")
    pred_mask = run_inference(model, image_tensor)

    class_colors = UDIADS_BIB_CLASS_COLORS[:args.num_classes]
    print("Saving outputs...")
    save_outputs(
        pred_mask,
        args.output,
        class_colors,
        resized_input=resized if args.save_resized_input else None,
    )

    print("Done.")


if __name__ == "__main__":
    main()

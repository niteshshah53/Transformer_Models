# Benchmarking State-of-the-Art Transformer Models for Handwritten Document Layout Analysis

Master's thesis, Pattern Recognition Lab (Informatik 5), Friedrich-Alexander-Universität Erlangen-Nürnberg. Advisors: Dr. Fei Wu, Prof. Dr.-Ing. Andreas Maier.

## Overview

Handwritten document layout analysis — segmenting a manuscript page into main text, titles, decorations, marginalia, etc. — is a prerequisite for OCR, transcription, and digital-humanities pipelines. CNN-based models (U-Net, DeepLab, HookNet) dominate the field, but no systematic benchmark existed for pure-transformer or transformer–CNN hybrid architectures on pixel-level handwritten layout tasks. This thesis fills that gap.

It benchmarks three transformer segmentation architectures — **Swin-Unet**, **MISSFormer**, and **SSTrans-Net** — against two novel Swin-based hybrids on two manuscript datasets (**U-DIADS-Bib**, full and few-shot, and **DIVA-HisDB**), and runs a controlled ablation study isolating the effect of SimMIM pretraining, deep supervision, attention-gated skip connections, multi-scale aggregation, Fourier feature fusion, and cross-dataset transfer learning.

## Key Results

| Dataset | Best model | Mean IoU | Mean F1 |
|---|---|---|---|
| U-DIADS-Bib (full) | Swin-Unet + SimMIM pretraining | **0.8172** | 0.8911 |
| U-DIADS-Bib (few-shot, 3 pages/manuscript) | SSTrans-Net | 0.6672 | 0.7609 |
| DIVA-HisDB | MISSFormer | **0.8932** | 0.9418 |

- **SimMIM self-supervised pretraining was the single most effective intervention** tested: it lifted Swin-Unet's mean IoU on U-DIADS-Bib from 0.7871 (from-scratch) to 0.8172, and outperformed supervised cross-dataset transfer from DIVA-HisDB (IoU 0.7571) — masked-image-modeling on the target domain beat pretraining on a related but structurally different manuscript collection.
- **Naive cross-dataset transfer (DIVA-HisDB → U-DIADS-Bib) did not help and sometimes hurt** — a three-stage transfer protocol (source training, weight transfer, target fine-tuning) still lagged behind training from scratch, indicating real domain shift between medieval Latin/German glosses and Latin/Syriac biblical layouts.
- **Deep supervision + attention-gated skip connections consistently improved both hybrid architectures** in ablation (Hybrid-1: IoU 0.6692 → 0.6913; Hybrid-2: IoU 0.6890 → 0.7156), but neither hybrid ever closed the gap to the best pure transformer.
- **Hybrid CNN-transformer architectures underperformed pure transformers on both datasets** — a naive encoder/decoder swap between Swin blocks and an EfficientNet-B4 backbone is not sufficient to combine their strengths; how local and global features are fused, supervised, and regularized turned out to matter more than which backbone did the fusing.
- Full per-class, per-manuscript results (precision / recall / F1 / IoU) and the complete ablation tables are in the [thesis PDF](#) (Chapter 4).

## Qualitative Results

**U-DIADS-Bib** — Latin and Syriac biblical manuscripts, 6 semantic classes (background, main text, paratext, title, decoration, chapter headings):

![Qualitative results on U-DIADS-Bib](fig_udiads_qualitative.png)

**DIVA-HisDB** — medieval manuscripts with dense marginal glosses, 4 semantic classes (background, main text, comment, decoration):

![Qualitative results on DIVA-HisDB](fig_diva_qualitative.png)

## Models

| Model | Type | Notes |
|---|---|---|
| Swin-Unet | Pure transformer | Hierarchical Swin encoder/decoder, ImageNet-pretrained, U-Net-style skip connections |
| MISSFormer | Pure transformer | Trains from scratch; Enhanced Transformer Blocks + Context Bridge for multi-scale fusion |
| SSTrans-Net | Pure transformer | Learnable channel-adaptive "Smart Mask" replacing fixed shifted-window attention |
| Hybrid-1 (this thesis) | Hybrid | CNN (EfficientNet-B4 / ResNet-50) encoder → Swin bottleneck + decoder |
| Hybrid-2 (this thesis) | Hybrid | Swin encoder + bottleneck → CNN (EfficientNet-B4 / ResNet-50) decoder |

Additional architectural components investigated in ablation: SimMIM pretraining, deep supervision, attention-gated skip connections (Attention U-Net style), multi-scale aggregation (SegFormer-style), Fourier feature fusion, and cross-dataset transfer learning.

## Datasets

- **[U-DIADS-Bib](https://link.springer.com/article/10.1007/s00521-023-08757-1)** — 200 high-resolution pages (1344×2016) from four Latin/Syriac biblical manuscripts, 6 classes, full and few-shot (3 pages/manuscript) splits.
- **[DIVA-HisDB](https://ieeexplore.ieee.org/document/8270253)** — 120 pages from three medieval manuscripts (up to 4872×6496), 4 classes, ICDAR 2017 layout analysis benchmark.

## Experimental Setup

- Patch-based training/inference at 224×224, AdamW optimizer, reduce-on-plateau LR schedule, combined weighted cross-entropy + Dice loss.
- Hardware: most experiments ran as Slurm jobs on FAU's HPC cluster (NVIDIA A100, V100 and RTX 3080), and a few on a laptop with an RTX 4070 (8 GB). The thesis text mentions only the laptop. Batch size 4–32 depending on model size.
- Evaluation: precision, recall, F1, IoU — macro-averaged per class then per manuscript, following the U-DIADS-Bib/DIVA-HisDB benchmark protocols.

## Repository Structure

```
Transformer_Models/
├── models/
│   ├── sstrans/          # SSTrans-Net (Smart Swin Transformer)
│   ├── swinunet/         # Swin-Unet
│   ├── missformer/       # MISSFormer
│   │   └── tools/        # Prediction for single images, whole pages and folders
│   ├── hybrid/           # Hybrid-2 (Swin encoder + CNN decoder)
│   └── network/          # Hybrid-1 (CNN encoder + Swin decoder)
├── common/               # Shared datasets, losses/metrics, config, hybrid training and testing
├── docs/                 # Script for moving old result folders
├── generate_patches.py   # Cuts the original pages into patches
├── requirements.txt
└── README.md
```

Each `models/<name>/` directory has its own `train.py`, `test.py`, `trainer.py` and launch scripts. Results go to `Results/` (`Result/` for the hybrids).

## Running the Code

```bash
pip install -r requirements.txt

# Any model, e.g. Swin-Unet
cd models/swinunet
./run_udiads_ms.sh

# Hybrid-2 with custom parameters
cd models/hybrid
python3 train.py \
    --use_baseline --decoder EfficientNet-B4 --use_smart_skip \
    --dataset UDIADS_BIB --udiadsbib_root "../../U-DIADS-Bib-MS_patched" \
    --manuscript Latin2 --use_patched_data \
    --batch_size 16 --max_epochs 300 --base_lr 0.0001 --patience 150 \
    --output_dir "./Result/a1/Latin2"
```

Dataset flags: `--dataset UDIADS_BIB --udiadsbib_root "../../U-DIADS-Bib-MS_patched"` or `--dataset DIVAHISDB --use_patched_data`.

### Run scripts

Scripts named `run_*` train and test, scripts named `test_*` only test:

| Model | Script | Dataset | Notes |
|---|---|---|---|
| sstrans | `run_udiads_ms.sh` | U-DIADS-Bib MS | |
| | `run_udiads_fs.sh` | U-DIADS-Bib FS | |
| | `run_divahisdb.sh` | DivaHisDB | |
| | `run_udiads_ms_latin2.sh`, `test_udiads_ms_latin2.sh` | U-DIADS-Bib MS | Latin2 only |
| swinunet | `run_udiads_ms.sh` | U-DIADS-Bib MS | Swin-Tiny |
| | `run_udiads_ms_simmim.sh` | U-DIADS-Bib MS | SimMIM Swin-Base config |
| | `run_udiads_ms_no_focal.sh` | U-DIADS-Bib MS | Swin-Tiny, CE + Dice loss (`--no_focal_loss`), `Results/no_focal_loss/` |
| | `run_syr341_no_focal.sh` | U-DIADS-Bib MS | Syr341 only, Swin-Tiny, CE + Dice loss (`--no_focal_loss`), `Results/no_focal_loss/` |
| | `run_udiads_fs.sh` | U-DIADS-Bib FS | Swin-Tiny |
| | `run_divahisdb.sh` | DivaHisDB | Swin-Tiny |
| | `test_divahisdb_simmim.sh` | DivaHisDB | CB55, SimMIM Swin-Base config |
| hybrid, network | `run.sh`, `run2.sh`, `run3.sh` | see the script | |
| missformer | `run_udiads_ms.sh` | U-DIADS-Bib MS | |
| | `run_udiads_fs.sh` | U-DIADS-Bib FS | |
| | `test_divahisdb.sh` | DivaHisDB | |

SLURM does not create the folder in `#SBATCH --output`. Run `bash docs/move_old_results.sh` once from the repository root: it creates these folders for sstrans, swinunet and missformer, and moves results from the old folder names (`All_Results_with_No_FocalLoss/`, `outputs/`).

### Notes on both hybrid models

- The hybrid results above were measured with the previous implementation (commit `1d76ce6`). The models have been revised since, so retraining gives different numbers.
- Training and testing share `common/utils/segmentation_training.py`, `segmentation_testing.py` and `pretrained.py`.
- `MODEL.PRETRAIN_CKPT` accepts SimMIM and Swin checkpoints, SwinUnet checkpoints, and hybrid checkpoints trained on another dataset. Embedding size and depths of the Hybrid-1 decoder are read from the file. A missing or incompatible file stops the training; use `--opts MODEL.PRETRAIN_CKPT none` to train without one.
- Checkpoints contain the model options, so `test.py` rebuilds the trained architecture by itself. Checkpoints from before this was introduced cannot be tested any more.
- `test.py` writes `metrics_<manuscript>.json` next to the manuscript folders; `models/hybrid/aggregate_results.py` averages them.

## Limitations

Patch-based inference limits long-range page context (reading order, cross-column decoration); cross-dataset transfer was evaluated in one direction only (DIVA-HisDB → U-DIADS-Bib); the architecture search stayed within Swin-based transformers and EfficientNet/ResNet CNN backbones; and rare classes (titles, chapter headings) remain hard to segment reliably despite class-aware augmentation, weighted losses, and deep supervision. Full discussion in Chapter 4.7 of the thesis.

## Citation

If you use this code, please cite the thesis:

```
Shah, N. K. (2026). Benchmarking State-of-the-Art Transformers for Handwritten
Document Layout Analysis. Master's Thesis, Friedrich-Alexander-Universität
Erlangen-Nürnberg.
```

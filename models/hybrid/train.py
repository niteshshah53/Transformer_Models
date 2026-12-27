#!/usr/bin/env python3
"""
Hybrid Model Training Script
Historical Document Segmentation using Hybrid EfficientNet-Swin Transformer
"""

import argparse
import os
import random
import sys
import warnings
import numpy as np
import torch
import torch.backends.cudnn as cudnn

# Add common directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../common'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Import training modules
from trainer import trainer_hybrid
from configs.config import get_config
from utils.pretrained import (
    is_checkpoint_configured,
    load_checkpoint_file,
    load_matching_weights,
    load_transfer_weights,
    resolve_checkpoint_path,
    swin_encoder_state,
    swin_geometry,
)

# Import dataset classes
from datasets.dataset_udiadsbib_2 import UDiadsBibDataset
try:
    from datasets.dataset_divahisdb import DivaHisDBDataset
    DIVAHISDB_AVAILABLE = True
except ImportError:
    DivaHisDBDataset = None
    DIVAHISDB_AVAILABLE = False


def load_pretrained_weights(model, config):
    """Load MODEL.PRETRAIN_CKPT.

    A Hybrid-2 checkpoint of the current version, trained on another dataset, is
    continued as a whole. From any other checkpoint with a Swin encoder (SimMIM,
    Swin, SwinUnet, older Hybrid-2) only the encoder is used.

    A checkpoint that is configured but missing or incompatible is an error:
    training would otherwise continue from random weights almost unnoticed.
    """
    path = config.MODEL.PRETRAIN_CKPT
    if not is_checkpoint_configured(path):
        print("No pretrained checkpoint configured: the Swin encoder starts from random weights")
        return False
    config_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../common/configs')
    path = resolve_checkpoint_path(path, config_dir)
    checkpoint = load_checkpoint_file(path)
    if 'encoder_embed_dim' in (checkpoint.get('model_config') or {}):
        print(f"Trained Hybrid-2 to continue from: {path}")
        load_transfer_weights(model, checkpoint['model_state'], 'Hybrid-2')
        return True

    print(f"Swin weights for the encoder: {path}")
    state = swin_encoder_state(checkpoint, path)
    geometry = swin_geometry(state)
    expected = {'embed_dim': config.MODEL.SWIN.EMBED_DIM, 'depths': list(config.MODEL.SWIN.DEPTHS),
                'num_heads': list(config.MODEL.SWIN.NUM_HEADS)}
    if geometry != expected:
        print(f"WARNING: the checkpoint has {geometry}, but the config asks for {expected}")
    load_matching_weights(model.encoder, state, 'Hybrid-2 encoder')
    return True


def get_model(args, config):
    """Create Hybrid-2 from the flags and the encoder settings in the config, with pretrained weights."""
    from hybrid2.model import create_hybrid2_baseline

    if not args.use_baseline:
        raise ValueError("--use_baseline is required. Usage: --use_baseline [--decoder simple|EfficientNet-B4|ResNet50]")

    swin = config.MODEL.SWIN
    model = create_hybrid2_baseline(
        num_classes=args.num_classes,
        img_size=config.DATA.IMG_SIZE,
        decoder=args.decoder,
        efficientnet_variant=args.efficientnet_variant,
        use_deep_supervision=args.use_deep_supervision,
        use_cbam=args.use_cbam,
        use_smart_skip=args.use_smart_skip,
        use_cross_attn=args.use_cross_attn,
        use_multiscale_agg=args.use_multiscale_agg,
        use_groupnorm=args.use_groupnorm and not args.use_batchnorm,
        use_pos_embed=args.use_pos_embed,
        use_detail_branch=args.use_detail_branch,
        fusion_method=args.fusion_method,
        encoder_embed_dim=swin.EMBED_DIM,
        encoder_depths=swin.DEPTHS,
        encoder_num_heads=swin.NUM_HEADS,
        encoder_window_size=swin.WINDOW_SIZE,
        encoder_drop_path_rate=config.MODEL.DROP_PATH_RATE,
        use_checkpoint=config.TRAIN.USE_CHECKPOINT,
    )
    print("Hybrid-2 model options:")
    for name, value in model.model_config.items():
        print(f"  {name}: {value}")

    model.encoder_is_pretrained = load_pretrained_weights(model, config)
    return model


def setup_datasets(args):
    """
    Create training and validation datasets based on the specified dataset type.
    
    Args:
        args: Command line arguments containing dataset configuration
        
    Returns:
        tuple: (train_dataset, val_dataset) - PyTorch datasets for training and validation
    """
    if args.dataset == 'UDIADS_BIB':
        print("Setting up U-DIADS-Bib dataset...")
        
        # Determine number of classes based on manuscript
        if args.manuscript in ['Syr341FS', 'Syr341']:
            num_classes = 5
            print("Detected Syriaque341 manuscript: using 5 classes (no Chapter Headings)")
        else:
            num_classes = 6
            print(f"Using 6 classes for manuscript: {args.manuscript}")
        
        # Update args with correct number of classes
        args.num_classes = num_classes
        
        # Create datasets
        use_class_aware_aug = getattr(args, 'use_class_aware_aug', False)
        if use_class_aware_aug:
            print("[OK] Class-aware augmentation enabled (stronger augmentation for rare classes)")
            if num_classes == 5:
                print("  Rare classes: Paratext, Decoration, Title")
            else:  # num_classes == 6
                print("  Rare classes: Paratext, Decoration, Title, Chapter Headings")
        
        train_dataset = UDiadsBibDataset(
            root_dir=args.udiadsbib_root,
            split='training',
            patch_size=args.img_size,
            use_patched_data=args.use_patched_data,
            manuscript=args.manuscript,
            model_type='hybrid2',  # Hardcoded since we only support hybrid2
            num_classes=num_classes,
            use_class_aware_aug=use_class_aware_aug
        )
        
        val_dataset = UDiadsBibDataset(
            root_dir=args.udiadsbib_root,
            split='validation',
            patch_size=args.img_size,
            use_patched_data=args.use_patched_data,
            manuscript=args.manuscript,
            model_type='hybrid2',  # Hardcoded since we only support hybrid2
            num_classes=num_classes,
            use_class_aware_aug=False  # Never use augmentation for validation
        )
        
    elif args.dataset == 'DIVAHISDB' and DIVAHISDB_AVAILABLE:
        print("Setting up DivaHisDB dataset...")
        args.num_classes = 4
        
        train_dataset = DivaHisDBDataset(
            root_dir=args.divahisdb_root,
            split='training',
            patch_size=args.img_size,
            use_patched_data=args.use_patched_data,
            manuscript=args.manuscript,
            model_type='hybrid2'  # Hardcoded since we only support hybrid2
        )
        
        val_dataset = DivaHisDBDataset(
            root_dir=args.divahisdb_root,
            split='validation',
            patch_size=args.img_size,
            use_patched_data=args.use_patched_data,
            manuscript=args.manuscript,
            model_type='hybrid2'  # Hardcoded since we only support hybrid2
        )
        
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    
    return train_dataset, val_dataset


def validate_arguments(args):
    """
    Validate command line arguments and check for required files.
    
    Args:
        args: Parsed command line arguments
        
    Raises:
        SystemExit: If validation fails
    """
    # Map the --yaml shortcut to an actual config file path FIRST
    # This must be done BEFORE checking if config exists
    base_config_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../common/configs'))
    
    if args.yaml == 'swintiny':
        default_cfg = os.path.join(base_config_dir, 'swin_tiny_patch4_window7_224_lite.yaml')
    elif args.yaml == 'simmim':
        default_cfg = os.path.join(base_config_dir, 'simmim_swin_base_patch4_window7_224.yaml')
    else:
        default_cfg = None
    
    # If user passed explicit --cfg, prefer that; otherwise use shorthand mapping
    if not args.cfg:
        if default_cfg and os.path.exists(default_cfg):
            args.cfg = default_cfg
        else:
            # If the chosen config file is missing, raise a helpful error
            raise FileNotFoundError(f"Config for --yaml {args.yaml} not found at {default_cfg}. Make sure the file exists.")
    
    # Check if config file exists (required for hybrid model)
    if not args.cfg:
        raise ValueError("Config file is required. Use --cfg <path> or --yaml <swintiny|simmim>")
    
    if not os.path.exists(args.cfg):
        print(f"ERROR: Config file not found: {args.cfg}")
        sys.exit(1)
    
    # Check if dataset root exists
    if args.dataset == 'UDIADS_BIB' and not os.path.exists(args.udiadsbib_root):
        print(f"ERROR: UDIADS_BIB root directory not found: {args.udiadsbib_root}")
        sys.exit(1)
    
    if args.dataset == 'DIVAHISDB' and not os.path.exists(args.divahisdb_root):
        print(f"ERROR: DIVAHISDB root directory not found: {args.divahisdb_root}")
        sys.exit(1)
    
    # Check if output directory is writable
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Validate decoder and use_baseline flag usage
    use_baseline = getattr(args, 'use_baseline', False)
    decoder_type = getattr(args, 'decoder', 'simple')
    
    # Rule 1: If decoder is specified (and not 'simple'), must use --use_baseline
    if decoder_type != 'simple' and not use_baseline:
        print(f"ERROR: --decoder {decoder_type} requires --use_baseline flag")
        print(f"Usage: --use_baseline --decoder {decoder_type}")
        sys.exit(1)
    
    # Rule 2: Enhancement flags can only be used with --use_baseline
    enhancement_flags = [
        ('use_deep_supervision', getattr(args, 'use_deep_supervision', False)),
        ('use_cbam', getattr(args, 'use_cbam', False)),
        ('use_smart_skip', getattr(args, 'use_smart_skip', False)),
        ('use_cross_attn', getattr(args, 'use_cross_attn', False)),
        ('use_multiscale_agg', getattr(args, 'use_multiscale_agg', False)),
    ]
    
    used_enhancement_flags = [name for name, used in enhancement_flags if used]
    if used_enhancement_flags and not use_baseline:
        print(f"ERROR: Enhancement flags {used_enhancement_flags} require --use_baseline flag")
        print(f"Usage: --use_baseline {' '.join([f'--{flag}' for flag in used_enhancement_flags])}")
        sys.exit(1)
    
    # Rule 3: If --use_baseline is used without --decoder, set decoder='simple' automatically
    if use_baseline and decoder_type == 'simple':
        # This is the default case - decoder='simple' is already set
        pass
    
    print("All arguments validated successfully!")
    print(f"Using config file: {args.cfg}")
    if args.yaml:
        print(f"Config preset: {args.yaml} (Hybrid model uses SwinUnet encoder)")


def parse_arguments():
    """
    Parse command line arguments for Hybrid model training.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(description='Hybrid2 Model Training for Historical Document Segmentation')
    
    # Model configuration
    # Config file support (required for hybrid model since it uses SwinUnet encoder)
    parser.add_argument('--cfg', type=str, required=False, 
                       help='Path to config file (optional when using --yaml)')
    parser.add_argument('--yaml', type=str, default='swintiny',
                       choices=['swintiny', 'simmim'],
                       help="Choose which preset YAML to use from common/configs. Default: 'swintiny'. Options: 'swintiny' or 'simmim'. If provided, --cfg is optional and will be overridden.")
    
    # Hybrid2 model variants
    parser.add_argument('--use_baseline', action='store_true', default=False,
                       help='Use baseline Hybrid2 (required). If used alone, defaults to simple decoder. Must be used with --decoder for other decoders.')
    parser.add_argument('--decoder', type=str, default='simple',
                       choices=['simple', 'EfficientNet-B4', 'ResNet50'],
                       help='Decoder type: simple (default when --use_baseline is used alone), EfficientNet-B4, or ResNet50 (requires --use_baseline)')
    parser.add_argument('--efficientnet_variant', type=str, default='b4', choices=['b0', 'b4'],
                       help='EfficientNet variant for simple decoder (b0, b4). Only used when --decoder simple')
    
    # Hybrid2 baseline enhancement flags (only used with --use_baseline)
    parser.add_argument('--use_deep_supervision', action='store_true', default=False,
                       help='Enable deep supervision (auxiliary outputs)')
    parser.add_argument('--use_cbam', action='store_true', default=False,
                       help='Enable CBAM attention modules')
    parser.add_argument('--use_smart_skip', action='store_true', default=False,
                       help='Use smart skip connections (attention-based) instead of simple concatenation')
    parser.add_argument('--fusion_method', type=str, default='simple',
                       choices=['simple', 'smart', 'fourier'],
                       help='Feature fusion method: simple (concat), smart (CBAM attention), or fourier (FFT-based)')
    parser.add_argument('--use_cross_attn', action='store_true', default=False,
                       help='Enable cross-attention bottleneck')
    parser.add_argument('--use_multiscale_agg', action='store_true', default=False,
                       help='Enable multi-scale aggregation')
    parser.add_argument('--use_detail_branch', action='store_true', default=False,
                       help='Add half-resolution image features to the last decoder stage to recover thin strokes')
    parser.add_argument('--use_groupnorm', action='store_true', default=True,
                       help='Use GroupNorm instead of BatchNorm (default: True)')
    parser.add_argument('--use_batchnorm', action='store_true', default=False,
                       help='Use BatchNorm instead of GroupNorm (overrides --use_groupnorm)')
    parser.add_argument('--use_pos_embed', action='store_true', default=True,
                       help='Enable positional embeddings (default: True, matching SwinUnet pattern)')
    parser.add_argument('--no_pos_embed', dest='use_pos_embed', action='store_false',
                       help='Disable positional embeddings')
    parser.add_argument('--img_size', type=int, default=224, help='Input image size')
    parser.add_argument('--num_classes', type=int, default=5, help='Number of classes')
    
    # Training enhancements (matching Network model)
    parser.add_argument('--use_balanced_sampler', action='store_true', default=False,
                       help='Use balanced sampler to oversample images containing rare classes')
    parser.add_argument('--use_class_aware_aug', action='store_true', default=False,
                       help='Use class-aware augmentation (stronger augmentation for rare classes)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                       help='Focal loss gamma parameter (default: 2.0, Network model uses 3.0)')
    
    # Dataset configuration
    parser.add_argument('--dataset', type=str, default='UDIADS_BIB', 
                       choices=['UDIADS_BIB', 'DIVAHISDB'], help='Dataset to use')
    parser.add_argument('--udiadsbib_root', type=str, default='U-DIADS-Bib-FS_patched',
                       help='Root directory for UDIADS_BIB dataset')
    parser.add_argument('--divahisdb_root', type=str, default='DIVAHISDB',
                       help='Root directory for DIVAHISDB dataset')
    parser.add_argument('--manuscript', type=str, default='Syr341FS',
                       help='Manuscript to train on')
    parser.add_argument('--use_patched_data', action='store_true', default=True,
                       help='Use pre-generated patches')
    
    # Training configuration
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--max_epochs', type=int, default=300, help='Maximum number of epochs')
    parser.add_argument('--base_lr', type=float, default=0.0001, help='Base learning rate')
    parser.add_argument('--patience', type=int, default=70, help='Early stopping patience')
    parser.add_argument('--scheduler_type', type=str, default='OneCycleLR',
                       choices=['CosineAnnealingWarmRestarts', 'OneCycleLR', 'ReduceLROnPlateau', 'CosineAnnealingLR'],
                       help='Learning rate scheduler type')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                       help='Linear learning-rate warm-up (not used by OneCycleLR, which has its own)')
    parser.add_argument('--val_interval', type=int, default=1, help='Validate every N epochs')
    parser.add_argument('--selection_metric', type=str, default='miou', choices=['miou', 'f1', 'loss'],
                       help='Validation score that decides which model is kept (default: miou)')
    parser.add_argument('--n_gpu', type=int, default=1, help='Number of GPUs')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed')
    
    # Output configuration
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for results')
    
    # Additional options for config override
    parser.add_argument('--opts', nargs='*', default=None, help='Additional options to override config')
    parser.add_argument('--zip', action='store_true', help='Use zipped dataset instead of folder dataset')
    parser.add_argument('--cache_mode', type=str, default='part', choices=['no', 'full', 'part'], help='Cache mode')
    parser.add_argument('--resume', type=str, help='Checkpoint to resume from (default: best_model_latest.pth in output_dir, if any)')
    parser.add_argument('--no_auto_resume', action='store_true', help='Start from scratch even if output_dir holds a checkpoint')
    parser.add_argument('--accumulation_steps', type=int, help='Gradient accumulation steps')
    parser.add_argument('--use_checkpoint', action='store_true', help='Whether to use gradient checkpointing to save memory')
    parser.add_argument('--amp_opt_level', type=str, default='O1', choices=['O0', 'O1', 'O2'], help='O0 trains in full precision, O1 and O2 use automatic mixed precision')
    parser.add_argument('--tag', type=str, help='Tag of experiment')
    parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
    parser.add_argument('--throughput', action='store_true', help='Test throughput only')
    
    return parser.parse_args()


def main():
    """
    Main training function for Hybrid model.
    """
    # Parse arguments
    args = parse_arguments()
    
    # Validate arguments
    validate_arguments(args)
    
    # Set random seed for reproducibility
    print(f"Setting random seed to {args.seed} for reproducible training...")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    # Load configuration (required for hybrid model to load pretrained encoder weights)
    print("Loading configuration for Hybrid2 (SwinUnet encoder)...")
    print(f"  Config file: {args.cfg}")
    config = get_config(args)
    print(f"  Config name: {config.MODEL.NAME if hasattr(config.MODEL, 'NAME') else 'Unknown'}")
    if hasattr(config.MODEL, 'PRETRAIN_CKPT') and config.MODEL.PRETRAIN_CKPT:
        print(f"  Pretrained checkpoint: {config.MODEL.PRETRAIN_CKPT}")
    
    # Set up datasets
    train_dataset, val_dataset = setup_datasets(args)
    
    # Create balanced sampler if requested
    if getattr(args, 'use_balanced_sampler', False):
        from trainer import create_balanced_sampler
        balanced_sampler = create_balanced_sampler(train_dataset, args.num_classes)
        args.balanced_sampler = balanced_sampler
        if balanced_sampler is not None:
            print("[OK] Balanced sampler enabled (oversampling rare classes)")
        else:
            print("WARNING: Balanced sampler requested but could not be created (using default shuffling)")
            args.balanced_sampler = None
    else:
        args.balanced_sampler = None
    
    # Create model (now requires config for pretrained encoder weights)
    model = get_model(args, config)
    print("Model created successfully with {} classes".format(args.num_classes))
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Start training
    print("\n=== Starting Training ===")
    print("Dataset: {}".format(args.dataset))
    print("Model: Hybrid2 (SwinUnet Encoder + {} Decoder)".format(getattr(args, 'decoder', 'simple')))
    print("Batch size: {}".format(args.batch_size))
    print("Max epochs: {}".format(args.max_epochs))
    print("Learning rate: {}".format(args.base_lr))
    print()
    
    result = trainer_hybrid(args, model, args.output_dir, train_dataset, val_dataset)
    
    print("\n=== TRAINING COMPLETED SUCCESSFULLY ===")
    print(result)


if __name__ == '__main__':
    main()
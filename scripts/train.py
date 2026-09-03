"""
Training script for patch-level correspondence transformer.

This script trains a transformer model to predict patch-to-patch correspondences
using a classification approach with cross-entropy loss.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Any, List
import numpy as np
import random

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from pnp_transformer.models.pose_pipeline_lightning import PosePipelineLightning
from pnp_transformer.data.megapose_datamodule import MegaPoseDataModule


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variables for additional determinism
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    # Enable deterministic algorithms in PyTorch
    torch.use_deterministic_algorithms(True, warn_only=True)


def format_number(num: float, precision: int = 2) -> str:
    """
    Format large numbers with K/M/B suffixes.
    
    Args:
        num: Number to format
        precision: Decimal precision
        
    Returns:
        Formatted string
    """
    if num >= 1e9:
        return f"{num/1e9:.{precision}f}B"
    elif num >= 1e6:
        return f"{num/1e6:.{precision}f}M"
    elif num >= 1e3:
        return f"{num/1e3:.{precision}f}K"
    else:
        return f"{num:.{precision}f}"


def build_lightning_module(training_stage: str, config: Dict) -> pl.LightningModule:
    """Instantiate the LightningModule and print model statistics."""
    model = PosePipelineLightning(
        stage=training_stage,
        model_config=config["model"],
        loss_config=config["loss"],
        optimizer_config=config["optimizer"],
        training_config=config["training"],
    )

    n_total_params = sum(p.numel() for p in model.parameters())
    n_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\nModel initialized:")
    print(f"  Total parameters: {format_number(n_total_params)}")
    print(f"  Trainable parameters: {format_number(n_trainable_params)}")

    return model


def build_datamodule(config: Dict) -> pl.LightningDataModule:
    """Instantiate the LightningDataModule for correspondence training."""
    data_config = config["data"]
    dataset_type = data_config.get("dataset_type", "megapose")

    if dataset_type == "megapose":
        # --- Parse enabled splits ---
        raw_splits = data_config.get("splits", [])
        if not raw_splits:
            raise ValueError(
                "data.splits is empty or missing in the config. "
                "Provide at least one split entry with 'enabled: true'."
            )

        splits = []
        for s in raw_splits:
            if not s.get("enabled", True):
                print(f"[train] Skipping disabled split: {s.get('name', '?')}")
                continue
            splits.append({
                "name": s["name"],
                "webdataset_dir": s["webdataset_dir"],
                "template_dir": s["template_dir"],
                "models_json": s["models_json"],
            })

        if not splits:
            raise ValueError(
                "All entries in data.splits are disabled. "
                "Enable at least one split to start training."
            )

        # --- BOP validation config ---
        bop_val_cfg = data_config.get("bop_val", {})
        bop_val_enabled = bop_val_cfg.get("enabled", False)

        # When using BOP val, all shards go to training
        shard_ratio = 1.0 if bop_val_enabled else data_config.get("train_shard_ratio", 0.8)

        dm = MegaPoseDataModule(
            splits=splits,
            batch_size=data_config.get("batch_size", 32),
            num_workers=data_config.get("num_workers", 4),
            crop_size=data_config.get("crop_size", 224),
            patch_size=config["model"].get("patch_size", 16),
            min_visib_fract=data_config.get("min_visib_fract", 0.1),
            seed=config.get("seed", 42),
            train_shard_ratio=shard_ratio,
            apply_rgb_augmentation=data_config.get("apply_rgb_augmentation", True),
            apply_depth_augmentation=data_config.get("apply_depth_augmentation", False),
            bop_val_source=bop_val_cfg.get("dataset_root") if bop_val_enabled else None,
            bop_val_config=bop_val_cfg if bop_val_enabled else None,
            models_info_path=data_config.get("models_info_path"),
            apply_jitter_augmentation=data_config.get("apply_jitter_augmentation", False),
            jitter_sigma_px=data_config.get("jitter_sigma_px", 4.0),
            jitter_fraction=data_config.get("jitter_fraction", 0.4),
            cache_size=data_config.get("template_cache_size", 300),
            shuffle_buffer_size=data_config.get("shuffle_buffer_size", 1000),
            calc_gt_corres=data_config.get("calc_gt_corres", True),
        )
        return dm
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")


def build_trainer(config: Dict, resume_ckpt: Optional[str] = None, resume_session: bool = False) -> pl.Trainer:
    """
    Constructs a PyTorch Lightning Trainer instance based on a configuration dictionary.

    Args:
        config: The main configuration dictionary, expected to contain 'experiment_name',
                and a 'training' sub-dictionary for trainer arguments.
        resume_ckpt: Path to checkpoint to resume from.
        resume_session: If true, reuse the old log folder instead of incrementing version.

    Returns:
        A fully configured pl.Trainer object.
    """
    training_cfg  = config.get("training", {})
    devices = training_cfg.get("devices", "auto")
    accelerator = training_cfg.get("accelerator", "auto")

    # --- 1. Logger Setup ---
    log_dir = Path(config.get("log_dir", "experiments"))
    logger_version = None # Default behavior: Let Lightning auto-increment versions
    
    # Only lock into the old folder if the user explicitly asked to resume the session
    if resume_ckpt and resume_session:
        resume_path = Path(resume_ckpt)
        if len(resume_path.parts) >= 3:
            logger_version = resume_path.parent.parent.name # Extracts 'version_10'
            print(f"[INFO] Resuming session. Locking TensorBoard logger to: {logger_version}")

    logger = TensorBoardLogger(
        save_dir=log_dir,
        name=config["experiment_name"],
        version=logger_version, 
    )

    # --- 2. Callbacks Setup ---
    monitor = training_cfg.get("monitor", "total_loss")
    
    checkpoint_cb = ModelCheckpoint(
        monitor=f"val/{monitor}",
        mode="min",
        save_top_k=training_cfg.get("save_top_k", 3),
        save_last=True,
        every_n_train_steps=training_cfg.get("val_check_interval", 2000),
        save_weights_only=False, # Stores full checkpoint including optimizer state which is required for resuming training
        filename=f"best-step{{step:07d}}-val-{monitor}{{val/{monitor}:.4f}}",
        auto_insert_metric_name=False,
        verbose=True,
    )

    lr_monitor_cb = LearningRateMonitor(logging_interval="step")

    callbacks: List[pl.Callback] = [checkpoint_cb, lr_monitor_cb]

    default_checkpoint_interval = training_cfg.get("default_checkpoint_interval", 50000)
    if default_checkpoint_interval > 0:
        checkpoint_default_cb = ModelCheckpoint(
            save_top_k=-1,
            every_n_train_steps=default_checkpoint_interval,
            save_weights_only=False,
            filename=f"default-step{{step:07d}}-val-{monitor}{{val/{monitor}:.4f}}",
            auto_insert_metric_name=False,
            verbose=False,
        )
        callbacks.append(checkpoint_default_cb)

    # --- 3. Strategy Determination ---
    strategy = training_cfg.get("strategy")
    
    # If no explicit strategy, apply DDP default for multi-GPU
    if strategy is None:
        is_multi_gpu: bool = (
            accelerator == "gpu"
            and isinstance(devices, int)
            and devices > 1
        )
        if is_multi_gpu:
            strategy = "ddp"

    # --- 4. Trainer Arguments ---
    trainer_kwargs = {
        # Hardware
        "accelerator": accelerator,
        "devices": devices,
        "strategy": strategy,

        # Optimization & Checkpointing
        "max_epochs": training_cfg.get("num_epochs", 100),
        "precision": training_cfg.get("precision", 32),
        "gradient_clip_val": training_cfg.get("gradient_clip", 0.0),
        "accumulate_grad_batches": training_cfg.get("accumulate_grad_batches", 1),

        # Validation frequency and size — keep validation fast
        "val_check_interval": training_cfg.get("val_check_interval", 500),
        "limit_val_batches": training_cfg.get("limit_val_batches", 100),

        # Logging & Callbacks
        "logger": logger,
        "callbacks": callbacks,
        "log_every_n_steps": training_cfg.get("log_interval", 10),

        # Other Flags
        # "deterministic": True,

        # Synchronized BatchNorm (optional flag)
        "sync_batchnorm": training_cfg.get("sync_batchnorm", False),
    }

    # Remove None values for cleaner Trainer instantiation
    trainer_kwargs = {k: v for k, v in trainer_kwargs.items() if v is not None}
    
    return pl.Trainer(**trainer_kwargs)

def main():
    """Main entry point to train the correspondence transformer with Lightning."""
    parser = argparse.ArgumentParser(description="Train correspondence transformer (PyTorch Lightning)")
    parser.add_argument("--config", type=str, default="configs/training.yaml", help="Path to config file")
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["1a", "1b", "2"],
        help="Training stage: '1a' (CT only), '1b' (PnP with GT correspondences), '2' (PnP with frozen CT)",
    )
    parser.add_argument("--ct-ckpt", type=str, default=None,
                        help="Path to Stage 1a checkpoint.")
    parser.add_argument("--pnp-ckpt", type=str, default=None,
                        help="Path to Stage 1b checkpoint.")
    parser.add_argument("--croco-ckpt", type=str, default=None,
                        help="Path to a Stage 1a CroCo Lightning checkpoint for cross-stage weight "
                             "bootstrapping (loads croco_estimator weights). "
                             "Only used when correspondence_estimator: croco in training.yaml.")
    parser.add_argument("--resume", type=str, help="Path to checkpoint to resume within the same stage")
    parser.add_argument("--resume-session", action="store_true", help="If true, reuse the old log folder instead of incrementing version")

    args = parser.parse_args()

    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Stage validation (fail fast before GPU allocation)
    if args.stage == "2" and not args.resume:
        if not args.ct_ckpt and not args.croco_ckpt:
            raise ValueError(
                "--ct-ckpt or --croco-ckpt is required for Stage 2 training. "
                "Provide the Stage 1a checkpoint path."
            )
        if not args.pnp_ckpt:
            raise ValueError(
                "--pnp-ckpt is required for Stage 2 training. "
                "Provide the Stage 1b checkpoint path."
            )

    # Deterministic behavior
    set_seed(config.get("seed", 42))

    # Build Lightning components
    lightning_module = build_lightning_module(args.stage, config)
    datamodule = build_datamodule(config)
    trainer = build_trainer(config, resume_ckpt=args.resume, resume_session=args.resume_session)

    # Load prior-stage weights for cross-stage bootstrapping.
    # This is a weight-only transfer; the optimizer always starts fresh.
    # For Stage 2: ct_ckpt=Stage1a path, pnp_ckpt=Stage1b path.
    # For other stages: both are None and the call is a no-op.
    
    if args.resume is None:
        lightning_module.load_stage_weights(
            ct_checkpoint_path=args.ct_ckpt,
            pnp_checkpoint_path=args.pnp_ckpt,
            croco_checkpoint_path=args.croco_ckpt,
        )
    else:
        print("\nSkipping stage weight loading because we are resuming from a checkpoint.")
        
    print("\nStarting training with PyTorch Lightning...")
    # ckpt_path resumes within the same stage (restores optimizer + scheduler).
    # For a fresh stage start, pass None so the optimizer initialises from scratch.
    trainer.fit(lightning_module, datamodule=datamodule, ckpt_path=args.resume or None)


if __name__ == "__main__":
    main()


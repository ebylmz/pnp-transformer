"""
Visualize ground truth patch correspondences from MegaPose dataset.
"""

import numpy as np
import torch
import cv2
from torch.utils.data import DataLoader
from pathlib import Path
import argparse

from pnp_transformer.data.megapose_scene_dataset import MegaPoseSceneDataset, megapose_collate_fn
from pnp_transformer.data.bop_val_dataset import BOPValDataset
from pnp_transformer.utils.visualization import plot_correspondences


def compute_patch_centers_from_image(height: int, width: int, patch_size: int = 14):
    """Compute patch centers for an image."""
    h_patches = height // patch_size
    w_patches = width // patch_size
    
    x = torch.arange(0, width, patch_size, dtype=torch.float32) + patch_size / 2
    y = torch.arange(0, height, patch_size, dtype=torch.float32) + patch_size / 2
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    
    patch_centers = torch.stack([xx.flatten(), yy.flatten()], dim=1)  # (P, 2) in (x, y)
    return patch_centers


def visualize_gt_correspondences(dataset):
    """Visualize GT correspondences for a batch of samples."""    
    # Create dataloader (IterableDataset doesn't support shuffle)
    dataloader = DataLoader(
        dataset,
        batch_size=64,
        collate_fn=megapose_collate_fn,
        num_workers=0,
    )
    
    # Get one batch
    batch = next(iter(dataloader))
    
    print(f"\nBatch info:")
    print(f"  - Batch size: {batch['query_rgb'].shape[0]}")
    print(f"  - Patch labels shape: {batch['gt_patch_idx'].shape}")
    
    # Analyze correspondences
    B, P = batch['gt_patch_idx'].shape
    total_valid = 0
    for b in range(B):
        num_valid = (batch['gt_patch_idx'][b] < P).sum().item()
        num_no_match = (batch['gt_patch_idx'][b] == P).sum().item()
        total_valid += num_valid
        print(f"\nSample {b}:")
        print(f"  - Valid correspondences: {num_valid}/{P} ({100*num_valid/P:.1f}%)")
        print(f"  - No-match: {num_no_match}/{P} ({100*num_no_match/P:.1f}%)")
    
    # Convert GT labels to 2D correspondences for visualization
    patch_centers = compute_patch_centers_from_image(224, 224, patch_size=16)  # (P, 2)
    
    # Visualize correspondences using plot_correspondences
    print("\nGenerating correspondence visualizations...")
        
    # Create output directory
    output_dir = Path("visualizations/gt_correspondences")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for b in range(B):
        labels = batch['gt_patch_idx'][b]  # (P,)
        
        # Find valid correspondences
        valid_mask = labels < P
        
        # Get query and template points
        query_pts = patch_centers[valid_mask].numpy()  # (N, 2)
        template_pts = patch_centers[labels[valid_mask]].numpy()  # (N, 2)
        
        # Get images (H, W, 3) uint8
        # megapose_collate_fn returns (C, H, W) float [0, 1] — permute and scale
        query_img    = (batch['query_rgb'][b].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        template_img = (batch['template_rgb'][b].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        
        # Plot correspondences
        vis_img = plot_correspondences(
            src_img=query_img,
            src_pts=query_pts,
            tar_img=template_img,
            tar_pts=template_pts,
            concate_input=True,
            write_num_matches=True,
            max_num_matches=None,
        )
        
        # Save
        output_path = output_dir / f"sample_{b:02d}.png"
        cv2.imwrite(str(output_path), cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
        
        num_matches = len(query_pts)
        print(f"  Saved: {output_path} ({num_matches} matches)")
    
    print(f"\n✓ Correspondence visualizations saved to {output_dir}/")
    print(f"✓ Average valid correspondences: {total_valid/(B*P)*100:.1f}%")


if __name__ == "__main__":
    # Add argument parser
    parser = argparse.ArgumentParser(description="Generate templates for GSO objects")
    parser.add_argument(
        "--dataset",
        type=str,
        default="gso",
        help="Dataset to use: gso, shapenet, ycbv, lmo"
    )
    args = parser.parse_args()

    dataset_name = args.dataset

    # Create dataset
    if dataset_name == "gso":
        dataset = MegaPoseSceneDataset(
            webdataset_dir='data/MegaPose-GSO',
            template_dir='data/onboarding/gso',
            models_json='data/MegaPose-GSO/gso_models.json',
            crop_size=224,
            apply_rgb_augmentation=False,
            min_visib_fract=0.1,
            shard_ids=[0],
        )
    elif dataset_name == "shapenet":
        dataset = MegaPoseSceneDataset(
            webdataset_dir='data/MegaPose-ShapeNet',
            template_dir='data/onboarding/shapenet',
            models_json='data/MegaPose-ShapeNet/shapenet_models.json',
            crop_size=224,
            apply_rgb_augmentation=False,
            min_visib_fract=0.1,
            shard_ids=[0],
        )
    elif dataset_name == "ycbv":
        dataset = BOPValDataset(
            dataset_root='data/bop_datasets/ycbv',
            template_dir='data/onboarding/ycbv',
            split="test",
            crop_size=224,
            min_visib_fract=0.1,
            max_samples=1024,
            seed=42
        )
    elif dataset_name == "lmo":
        dataset = BOPValDataset(
            dataset_root='data/bop_datasets/lmo',
            template_dir='data/onboarding/lmo',
            split="test",
            crop_size=224,
            min_visib_fract=0.1,
            max_samples=1024,
            # seed=42
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    print(f"Visualizing GT patch correspondences for {args.dataset}...\n")
    visualize_gt_correspondences(dataset)

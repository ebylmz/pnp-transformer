#!/usr/bin/env python3
"""
Generate templates for BOP datasets (LM-O, YCB-V, T-LESS, etc.).

This script generates template views for BOP objects and extracts:
- Template images (RGB, depth, mask)
- Encoder features (DINO or CroCo) using same preprocessing as training
- 3D points (using same methodology as training)

Supported encoders
------------------
  dino   : DINOv2 / DINOv3 (HuggingFace).  Specify the HF model name via
           --dino-model.  Pass --checkpoint to load a fine-tuned DINO ckpt.
  croco  : CroCoV2.  --checkpoint is **required** (path to the .pth file).

Output is ready for inference without additional preprocessing.

Usage examples
--------------
# DINO (default, pretrained from HF):
python scripts/onboard_bop_models.py --dataset-name lmo --encoder dino

# DINO with a fine-tuned PosePipeline checkpoint:
python scripts/onboard_bop_models.py --dataset-name lmo --encoder dino \
    --checkpoint experiments/stage1/best.ckpt

# CroCo:
python scripts/onboard_bop_models.py --dataset-name lmo --encoder croco \
    --checkpoint external/croco/pretrained_models/CroCo_V2_ViTLarge_BaseDecoder.pth
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional, List
from tqdm import tqdm
import numpy as np
import cv2
import torch
import torchvision.transforms.functional as F

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pnp_transformer.data.template_generator import TemplateGenerator
from pnp_transformer.models.backbone.dinov2_extractor import DINOv2Extractor
from pnp_transformer.models.backbone.dinov3_extractor import DINOv3Extractor
from pnp_transformer.models.backbone.croco_correspondence import CroCoCorrespondence
from pnp_transformer.utils.data_utils import preprocess_rgb
from pnp_transformer.utils.transforms import compute_3d_points_from_depth


def discover_bop_models(dataset_dir: Path) -> list:
    """
    Discover BOP models from standardized structure.
    
    Args:
        dataset_dir: Path to BOP dataset directory (e.g., data/bop/lmo)
    
    Returns:
        List of dicts with object_id, model_path, diameter
    """
    models_dir = dataset_dir / "models"
    models_info_path = models_dir / "models_info.json"
    
    if not models_dir.exists():
        raise ValueError(f"Models directory not found: {models_dir}")
    
    if not models_info_path.exists():
        raise ValueError(f"models_info.json not found: {models_info_path}")
    
    # Load models_info.json
    with open(models_info_path) as f:
        models_info = json.load(f)
    
    models = []
    for obj_id_str, info in models_info.items():
        obj_id = int(obj_id_str)
        model_path = models_dir / f"obj_{obj_id:06d}.ply"
        
        if not model_path.exists():
            print(f"Warning: Model file not found: {model_path}")
            continue
        
        models.append({
            'object_id': obj_id,
            'model_path': str(model_path),
            'diameter': info['diameter'],  # in mm
        })
    
    return sorted(models, key=lambda x: x['object_id'])


# TODO: bbox includes padding, is this desired?
def compute_bbox_from_mask(mask: np.ndarray, padding: int = 10) -> list:
    """
    Compute bounding box from binary mask.
    
    Args:
        mask: Binary mask (H, W)
        padding: Padding around bbox
    
    Returns:
        [x, y, w, h] bounding box
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    
    if not rows.any() or not cols.any():
        # Empty mask, return full image bbox
        h, w = mask.shape
        return [0, 0, w, h]
    
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    
    # Add padding
    h, w = mask.shape
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(w - 1, x_max + padding)
    y_max = min(h - 1, y_max + padding)
    
    return [x_min, y_min, x_max - x_min + 1, y_max - y_min + 1]


def build_encoder(
    encoder_type: str,
    dino_model: str,
    extract_from_layer: int,
    checkpoint: Optional[str],
    device: str,
):
    """
    Build and return the feature encoder.

    Supported ``encoder_type`` values:

    - ``"dino"``   - DINOv2 or DINOv3 (auto-detected from ``dino_model``).
                     ``checkpoint`` may point to a PosePipelineLightning ``.ckpt``
                     file that contains a fine-tuned DINO encoder; its weights
                     are loaded with ``strict=False`` so unrelated keys are
                     silently ignored.
    - ``"croco"``  - CroCoV2.  ``checkpoint`` **must** be the path to the
                     ``.pth`` file (raw CroCo checkpoint, not PosePipeline ckpt).

    Returns:
        encoder  (nn.Module, eval + frozen)
        patch_size (int)
    """
    encoder_type = encoder_type.lower()

    if encoder_type == "croco":
        if not checkpoint:
            raise ValueError(
                "--checkpoint is required when --encoder croco. "
                "Provide the path to a CroCo .pth checkpoint."
            )
        print(f"Building CroCoCorrespondence from checkpoint: {checkpoint}")
        encoder = CroCoCorrespondence.from_pretrained(
            checkpoint_path=checkpoint,
            freeze_encoder=True,
            freeze_decoder=True,
        )
        # CroCo patch size lives in the patch_embed conv
        patch_size = encoder.patch_embed.proj.kernel_size[0]

    elif encoder_type == "dino":
        if dino_model.startswith("dinov2"):
            encoder = DINOv2Extractor(
                model_name=dino_model,
                patch_size=14,
                device=device,
            )
        else:
            encoder = DINOv3Extractor(
                model_name=dino_model,
                layer_index=extract_from_layer if extract_from_layer >= 0 else None,
                device=device,
            )
        patch_size = encoder.patch_size

        # Optionally load fine-tuned DINO weights from an XPose Lightning ckpt.
        if checkpoint:
            print(f"Loading fine-tuned DINO weights from PosePipeline checkpoint: {checkpoint}")
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
            raw_sd = ckpt.get("state_dict", ckpt)
            # Extract the dino_extractor sub-module weights (new layout: model.dino_extractor.*)
            dino_sd = {}
            for k, v in raw_sd.items():
                if k.startswith("model.dino_extractor."):
                    dino_sd[k[len("model.dino_extractor."):]] = v
                elif k.startswith("dino_extractor."):
                    dino_sd[k[len("dino_extractor."):]] = v
            if dino_sd:
                missing, unexpected = encoder.load_state_dict(dino_sd, strict=False)
                print(f"  Loaded fine-tuned DINO weights: "
                      f"{len(dino_sd)} keys, {len(missing)} missing, {len(unexpected)} unexpected")
            else:
                print("  Warning: no 'dino_extractor' keys found in checkpoint — "
                      "using pre-trained HuggingFace weights.")

    else:
        raise ValueError(
            f"Unknown encoder type '{encoder_type}'. Choose 'dino' or 'croco'."
        )

    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()
    encoder.to(device)

    return encoder, patch_size


def extract_features_and_points(
    object_dir: Path,
    encoder,
    encoder_type: str,
    camera_K: np.ndarray,
    patch_size: int = 16,
    device: str = "cuda",
    diameter_mm: Optional[float] = None,
):
    """
    Extract encoder features and 3D points from rendered templates.

    Supports both DINO and CroCo encoders:

    - **CroCo** (has an ``encode()`` method): normalises with
      ``encoder.mean / encoder.std``, calls ``encoder.encode()`` which
      returns ``(features, pos)``.  Both arrays are saved to ``features.npz``.
    - **DINO** (has ``extract_features()``): normalises with the same
      ``encoder.mean / encoder.std`` buffers, calls
      ``encoder.extract_features()``.  Only ``features`` is saved (no ``pos``).

    Args:
        object_dir: Object directory containing rgb/, depth/, mask/
        encoder: Feature extractor (DINOv3Extractor or CroCoCorrespondence).
        encoder_type: Type of encoder ('dino' or 'croco').
        camera_K: Camera intrinsics (3, 3)
        patch_size: Patch size for 3D point computation.
        device: Device for computation.
        diameter_mm: Object diameter in millimetres (written to metadata).
    """
    rgb_dir = object_dir / "rgb"
    depth_dir = object_dir / "depth"
    mask_dir = object_dir / "mask"

    # Detect encoder type once
    is_croco = encoder_type == 'croco'

    # Get list of template images
    rgb_files = sorted(rgb_dir.glob("*.png"))
    num_templates = len(rgb_files)

    all_features: List[np.ndarray] = []
    all_pos: List[np.ndarray] = []      # only populated for CroCo
    all_points: List[np.ndarray] = []
    all_affine_M: List[np.ndarray] = []

    for idx in tqdm(range(num_templates), desc="Extracting features", leave=False):
        # Load images
        rgb = cv2.imread(str(rgb_dir / f"{idx:04d}.png"))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

        depth = cv2.imread(str(depth_dir / f"{idx:04d}.png"), cv2.IMREAD_UNCHANGED)
        depth = depth.astype(np.float32) / 1000.0  # mm to metres

        mask = cv2.imread(str(mask_dir / f"{idx:04d}.png"), cv2.IMREAD_GRAYSCALE)
        mask = mask > 0

        # Compute bbox and preprocess
        bbox = compute_bbox_from_mask(mask)

        try:
            # Crop, resize and pad
            preprocessed = preprocess_rgb(
                rgb=rgb,
                mask=mask,
                bbox=bbox,
                crop_size=224
            )

            # Convert cropped RGB (H, W, 3) uint8 → float32 [0, 1] (1, 3, H, W) on device.
            rgb_tensor = (
                torch.from_numpy(preprocessed["cropped_rgb"])
                .permute(2, 0, 1)
                .to(device, dtype=torch.float32)
                .div(255.0)
                .unsqueeze(0)
            )  # (1, 3, H, W)

            with torch.no_grad():
                if is_croco:
                    # CroCo path: apply normalisation here (encode() expects pre-normalised input).
                    norm_t = (rgb_tensor - encoder.mean) / encoder.std
                    feat, pos = encoder.encode(norm_t)   # (1, P, D_enc), (1, P, 2)
                    all_features.append(feat.squeeze(0).cpu().numpy())   # (P, D)
                    all_pos.append(pos.squeeze(0).cpu().numpy())          # (P, 2)
                else:
                    # DINO path: apply normalisation then extract patch features.
                    norm_t = (rgb_tensor - encoder.mean) / encoder.std
                    feat = encoder.extract_features(norm_t).squeeze(0)   # (P, D)
                    all_features.append(feat.cpu().numpy())

            # Compute 3D points
            points_3d = compute_3d_points_from_depth(
                depth_full=torch.from_numpy(depth).float(),
                mask_cropped=torch.from_numpy(preprocessed['cropped_mask']).float(),
                camera_K=torch.from_numpy(camera_K).float(),
                affine_M=torch.from_numpy(preprocessed['affine_M']).float(),
                crop_size=224,
                patch_size=patch_size
            )  # (P, 3)

            all_points.append(points_3d.cpu().numpy())
            all_affine_M.append(preprocessed['affine_M'])

        except Exception as e:
            print(f"Warning: Failed to process template {idx}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Check if we have any valid templates
    if len(all_features) == 0:
        raise ValueError(f"No valid templates found in {object_dir}")

    # Stack arrays
    all_features_np = np.stack(all_features)    # (N, P, D)
    all_points_np = np.stack(all_points)        # (N, P, 3)
    all_affine_M_np = np.stack(all_affine_M)    # (N, 3, 3)

    # Build save dict — pos is only included for CroCo
    save_dict = dict(
        features=all_features_np,
        points_3d=all_points_np,
        affine_M=all_affine_M_np,
    )
    if all_pos:
        save_dict['pos'] = np.stack(all_pos).astype(np.float32)  # (N, P, 2)

    np.savez_compressed(object_dir / "features.npz", **save_dict)

    # Save metadata
    metadata = {
        'num_templates': int(all_features_np.shape[0]),
        'encoder': 'croco' if is_croco else 'dino',
        'features_shape': list(all_features_np.shape),
        'points_shape': list(all_points_np.shape),
    }
    if all_pos:
        metadata['pos_shape'] = list(save_dict['pos'].shape)
    if diameter_mm is not None:
        metadata['diameter_mm'] = float(diameter_mm)
        metadata['diameter_m'] = float(diameter_mm) / 1000.0

    with open(object_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"  Features: {all_features_np.shape}  "
          f"{'| Pos: ' + str(save_dict['pos'].shape) + '  ' if all_pos else ''}"
          f"| 3D pts: {all_points_np.shape}")


def main():
    # TODO: read the arguments from a config file
    parser = argparse.ArgumentParser(description="Generate templates for BOP datasets")
    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help="BOP dataset name (lmo, ycbv, tless, etc.)"
    )
    parser.add_argument(
        "--bop-dir",
        type=str,
        default="data/bop_datasets",
        help="Path to BOP datasets root directory"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: data/onboarding/{dataset_name})"
    )

    # ── Encoder selection ─────────────────────────────────────────────────────
    parser.add_argument(
        "--encoder",
        type=str,
        default="dino",
        choices=["dino", "croco"],
        help=(
            "Feature encoder to use for template onboarding. "
            "'dino' uses DINOv2/DINOv3 (default). "
            "'croco' uses CroCoV2 and requires --checkpoint."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Encoder checkpoint path. "
            "For --encoder croco : path to the CroCo .pth file (required). "
            "For --encoder dino  : optional path to a PosePipeline Lightning .ckpt "
            "that contains fine-tuned DINO weights."
        ),
    )

    # ── DINO-specific options ─────────────────────────────────────────────────
    parser.add_argument(
        "--dino-model",
        type=str,
        default="facebook/dinov3-vitb16-pretrain-lvd1689m",
        help="DINOv2/DINOv3 HuggingFace model name (used when --encoder dino)"
    )
    parser.add_argument(
        "--extract-from-layer",
        type=int,
        default=18,
        help=(
            "Feature extraction layer from DINOv2/DINOv3. "
            "Use -1 to use the last layer. Default is 18 for ViT-L/16 DINO variants. "
            "Ignored when --encoder croco."
        )
    )

    # ── Template generation ───────────────────────────────────────────────────
    parser.add_argument(
        "--num-subdiv",
        type=int,
        default=0,
        help="Icosphere subdivision level (0=42 templates, 1=162 templates)"  # TODO: 1=42 and 2=162 but the implementation takes one less.
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use for rendering and feature extraction"
    )
    parser.add_argument(
        "--n-surface-points",
        type=int,
        default=1024,
        help="Number of surface points to sample uniformly per object (saved as surface_points.npy)"
    )
    parser.add_argument(
        "--object-ids",
        type=str,
        default=None,
        help="Comma-separated object IDs to process (default: all)"
    )

    args = parser.parse_args()

    # Setup paths
    dataset_dir = Path(args.bop_dir) / args.dataset_name
    output_dir = Path(args.output_dir) if args.output_dir else Path(f"data/onboarding/{args.dataset_name}")
    encoder_type = args.encoder

    if not dataset_dir.exists():
        raise ValueError(f"Dataset not found: {dataset_dir}")

    print(f"\n{'='*80}")
    print(f"BOP Template Generation")
    print(f"{'='*80}")
    print(f"Dataset:          {args.dataset_name}")
    print(f"Dataset directory:{dataset_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Subdivision level:{args.num_subdiv} ({42 * (4 ** args.num_subdiv)} templates)")
    print(f"Encoder:          {args.encoder}")
    if args.checkpoint:
        print(f"Checkpoint:       {args.checkpoint}")
    print(f"Device:           {args.device}")

    # Discover models
    print(f"\nDiscovering models...")
    models = discover_bop_models(dataset_dir)
    print(f"Found {len(models)} objects")

    models_info_path = dataset_dir / "models" / "models_info.json"
    with open(models_info_path) as f:
        models_info = json.load(f)

    # Filter by object IDs if specified
    if args.object_ids:
        requested_ids = set(map(int, args.object_ids.split(',')))
        models = [m for m in models if m['object_id'] in requested_ids]
        print(f"Processing {len(models)} objects: {sorted([m['object_id'] for m in models])}")

    # TODO: Implement model based zoom, because size of each model is different
    # But they are normalized actually, so they should fit without model specific zoom?
    dataset_name = args.dataset_name
    if dataset_name == 'tless':
        zoom = 0.2
    elif dataset_name in ['itodd', 'icbin', 'lmo']:
        zoom = 0.3
    elif dataset_name == 'tudl':
        zoom = 0.5
    elif dataset_name == 'ycbv':
        zoom = 0.3
    else:
        zoom = 0.4

    # Initialize template generator
    print(f"\nInitializing components...")
    generator = TemplateGenerator(
        output_dir=str(output_dir),
        num_subdiv=args.num_subdiv,
        zoom=zoom,
        device=args.device,
        n_surface_points=args.n_surface_points,
    )

    # Build encoder
    encoder, patch_size = build_encoder(
        encoder_type=args.encoder,
        dino_model=args.dino_model,
        extract_from_layer=args.extract_from_layer,
        checkpoint=args.checkpoint,
        device=args.device,
    )
    print(f"Encoder ready — patch_size={patch_size}")

    # Process each object
    print(f"\nProcessing objects...")
    for model in tqdm(models, desc="Objects"):
        object_id = model['object_id']
        object_output_dir = output_dir / f"obj_{object_id:06d}"

        try:
            # Step 1: Generate templates using TemplateGenerator
            print(f"\nObject {object_id:06d}: Generating templates...")

            # BOP models are in millimeters, no additional scaling needed
            generator.generate_templates_for_model(
                model_path=model['model_path'],
                object_id=object_id,
                mesh_units="mm",       # BOP models are in millimeters
                scaling_factor=1.0,    # No additional scaling needed
                models_info=models_info,
            )

            # Step 2: Extract features and 3D points
            print(f"Object {object_id:06d}: Extracting features and 3D points...")
            extract_features_and_points(
                object_dir=object_output_dir,
                encoder=encoder,
                encoder_type=encoder_type,
                patch_size=patch_size,
                camera_K=generator.camera_intrinsics.K,
                device=args.device,
                diameter_mm=model['diameter'],
            )

        except Exception as e:
            print(f"\nFailed to process object {object_id:06d}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'='*80}")
    print(f"Template generation complete!")
    print(f"Output directory: {output_dir}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

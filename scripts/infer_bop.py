#!/usr/bin/env python3
"""
BOP Inference Script for PosePipeline.

Run PosePipeline inference on BOP datasets with CNOS detections and export results
in BOP format for evaluation with bop_toolkit.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pnp_transformer.models.pose_pipeline import PosePipeline
from pnp_transformer.data.onboarded_model import OnboardedModel
from pnp_transformer.data.bop_dataset import BOPDataset, load_test_targets
from pnp_transformer.utils.data_utils import export_bop_csv, load_mesh
from pnp_transformer.utils.visualization import (
    compute_patch_centers_from_image,
    create_combined_pipeline_visualization,
)
from pnp_transformer.utils.data_utils import crop_resize_pad, preprocess_rgb, compute_patch_centers


def load_pretrained_model(
    checkpoint_path: str,
    device: str = "cuda",
) -> PosePipeline:
    """
    Load PosePipeline model weights.

    Accepts either:
      - A standalone .pt inference bundle (produced by scripts/convert_checkpoint.py).
      - A PyTorch Lightning .ckpt file (e.g. for direct inference from a training checkpoint).

    The format is auto-detected by PosePipeline.from_pretrained().

    Args:
        checkpoint_path: Path to a .pt bundle or Lightning .ckpt file.
        device: Device to load model on.

    Returns:
        PosePipeline model in eval mode.
    """
    print(f"Loading PosePipeline model weights from: {checkpoint_path}")
    model = PosePipeline.from_pretrained(
        checkpoint_path=checkpoint_path,
        device=device,
    )
    model.eval()

    return model


def filter_detections(
    detections: List[Dict],
    targets: Optional[List[Dict]] = None,
    top_k: int = 0,
) -> Tuple[List[Dict], int]:
    """
    Filter CNOS detections for BOP 6D Localization (Task 4).

    Args:
        detections: List of CNOS detection dicts.
        targets: Optional list of BOP target dicts (from test_targets_bop19.json).
        top_k: Multiplier for hypotheses per expected instance when > 0.
               - If top_k <= 0: take all available proposals per (scene, image, object)
                 that appear in the test targets.
               - If top_k > 0: take up to inst_count * top_k proposals per target entry.

    Returns:
        Tuple of (filtered list of detection dicts, number of proposals removed).
    """
    # top_k <= 0 is treated as "no limit" (all proposals for a target)
    unlimited = top_k is None or top_k <= 0
    if not unlimited:
        top_k = max(1, int(top_k))

    # Index detections by (scene_id, image_id, category_id) for fast lookup
    grouped_by_key = defaultdict(list)
    for det in detections:
        key = (int(det["scene_id"]), int(det["image_id"]), int(det["category_id"]))
        grouped_by_key[key].append(det)

    filtered = []
    if not targets:
        # Fallback: take top 5 detections per object type per image
        for key, group in grouped_by_key.items():
            top_5_dets = sorted(group, key=lambda d: d["score"], reverse=True)[:5]
            filtered.extend(top_5_dets)
        return filtered, len(detections) - len(filtered)
    
    # TODO: Process targets list first, and include the detections of each object in the targets list
    # Process each target entry - targets already contain (scene, im, obj) triplets
    for t in targets:
        s_id, i_id, o_id = int(t["scene_id"]), int(t["im_id"]), int(t["obj_id"])
        inst_count = t.get("inst_count", 1)  # How many instances BOP expects

        key = (s_id, i_id, o_id)
        group = grouped_by_key[key]

        # Sort by CNOS confidence score
        group_sorted = sorted(group, key=lambda d: d["score"], reverse=True)

        # Determine how many proposals to take:
        # - If unlimited: take all proposals for this (scene, image, object).
        # - Else: take up to inst_count * top_k proposals for internal re-ranking.
        if unlimited:
            num_to_take = len(group_sorted)
        else:
            num_to_take = min(inst_count * top_k, len(group_sorted))

        for det in group_sorted[:num_to_take]:
            filtered.append(det)

    return filtered, len(detections) - len(filtered)


def _load_template_rgb_cropped(
    template_dir: Path,
    obj_id: int,
    tmpl_idx: int,
    crop_size: int,
) -> Optional[np.ndarray]:
    """
    Load a template RGB and apply the same CropResizePad used at training time.

    Mirrors ``MegaPoseSceneDataset._load_template`` +
    ``_create_pair_from_data`` (dataset.py L407-L410)::

        template_rgb, _ = crop_resize_pad(raw_rgb, mask_bbox, crop_size)

    Returns uint8 RGB (crop_size, crop_size, 3) or None if the file is missing.
    """
    obj_dir = template_dir / f"obj_{obj_id:06d}"
    rgb_path  = obj_dir / "rgb"  / f"{tmpl_idx:04d}.png"
    mask_path = obj_dir / "mask" / f"{tmpl_idx:04d}.png"

    if not rgb_path.exists():
        return None

    raw_bgr = cv2.imread(str(rgb_path))
    if raw_bgr is None:
        return None
    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)

    # Derive bbox from mask (same as _load_template in the dataset)
    bbox = None
    if mask_path.exists():
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            ys, xs = np.where(mask > 0)
            if len(xs) > 0:
                bbox = [int(xs.min()), int(ys.min()),
                        int(xs.max() - xs.min() + 1),
                        int(ys.max() - ys.min() + 1)]
    if bbox is None:
        bbox = [0, 0, raw_rgb.shape[1], raw_rgb.shape[0]]

    cropped, _ = crop_resize_pad(raw_rgb, bbox, crop_size)
    return cropped.astype(np.uint8)


def save_visualization(
    result: Dict,
    query_cropped_rgb: np.ndarray,  # (H, W, 3) uint8, already cropped
    query_mask_cropped: np.ndarray, # (H, W) bool/uint8, cropped to query crop
    template_dir: str,
    obj_id: int,
    crop_size: int,
    patch_size: int,
    camera_K_full: np.ndarray,      # (3, 3) full-image camera intrinsics
    affine_M: np.ndarray,           # (3, 3) affine full-image -> crop
    full_hw: Tuple[int, int],       # (H_full, W_full)
    obj_mesh,                       # trimesh.Trimesh in metres, or None
    vis_dir: str,
    scene_id: int,
    im_id: int,
    obj_id_for_name: int,
    detection_idx: int,
    top_k: int = 5,
) -> None:
    """
    Save a 3-row publication-quality composite visualisation via
    ``create_combined_pipeline_visualization``:

      Row 1 : query + CNOS mask  |  query + rendered pose contour
      Row 2 : top-5 template thumbnails
      Row 3 : query <-> template correspondences
    """
    P = (crop_size // patch_size) ** 2
    query_pts_2d = result.get("query_pts_2d")   # (P, 2)
    match_probs  = result.get("match_probs")     # (P, P+1)
    best_idx     = int(result["best_template_idx"])
    pose_m2c     = result["pose"]                # (4, 4) metres
    top_k_idxs   = result.get("all_template_idxs", [best_idx])[:top_k]
    tmpl_dir     = Path(template_dir)

    # ── Correspondence source / target points (weighted-2D expectation) ────
    src_pts = np.zeros((0, 2), dtype=np.float32)
    tar_pts = np.zeros((0, 2), dtype=np.float32)
    if match_probs is not None and query_pts_2d is not None:
        centers       = compute_patch_centers_from_image(crop_size, crop_size, patch_size)
        match_probs_t = match_probs[:, :P]
        expected_2d   = match_probs_t @ centers
        pred_labels   = np.argmax(match_probs, axis=1)
        valid         = pred_labels < P
        src_pts = query_pts_2d[valid]
        tar_pts = expected_2d[valid]

    # ── Best-template RGB (properly preprocessed) ──────────────────────────
    best_tmpl_rgb = _load_template_rgb_cropped(tmpl_dir, obj_id, best_idx, crop_size)
    if best_tmpl_rgb is None:
        best_tmpl_rgb = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)

    # ── Top-K template RGBs ────────────────────────────────────────────────
    top5_rgbs = []
    for t_idx in top_k_idxs:
        t_img = _load_template_rgb_cropped(tmpl_dir, obj_id, t_idx, crop_size)
        if t_img is None:
            t_img = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
        top5_rgbs.append(t_img)

    best_in_top5 = 0  # best is always first since all_template_idxs is ranked

    # ── Assemble via shared utility ────────────────────────────────────────
    out_name = (
        f"scene{scene_id:06d}_im{im_id:06d}"
        f"_obj{obj_id_for_name:06d}_det{detection_idx:05d}.png"
    )
    save_path = str(Path(vis_dir) / out_name)
    os.makedirs(vis_dir, exist_ok=True)

    create_combined_pipeline_visualization(
        query_rgb=query_cropped_rgb,
        query_mask=query_mask_cropped.astype(np.uint8),
        pose_m2c=pose_m2c,
        camera_K_full=camera_K_full,
        top5_template_rgbs=top5_rgbs,
        best_template_idx_in_top5=best_in_top5,
        corr_src_pts=src_pts,
        corr_tar_pts=tar_pts,
        corr_template_rgb=best_tmpl_rgb,
        obj_mesh=obj_mesh,
        affine_M=affine_M,
        full_hw=full_hw,
        save_path=save_path,
    )



def run_inference(
    dataset_root: str,
    detections_path: str,
    checkpoint_path: str,
    template_dir: str,
    output_dir: str,
    dataset_name: str = "lmo",
    device: str = "cuda",
    detections_top_k: int = 1,
    use_gt_mask: bool = False,
    save_visualizations: bool = False,
    vis_dir: Optional[str] = None,
    models_dir: Optional[str] = None,
    pose_solver: str = "transformer",
):
    """
    Run PosePipeline inference on BOP dataset with CNOS detections or GT masks.

    Args:
        dataset_root: Path to BOP dataset (e.g., 'data/bop_datasets/lmo')
        detections_path: Path to CNOS detection JSON (ignored when use_gt_mask=True)
        checkpoint_path: Path to trained PosePipeline checkpoint
        template_dir: Template database directory containing all models
        output_dir: Output directory for BOP predictions
        dataset_name: Dataset name for output files.
        device: Device to run on.
        detections_top_k: Max proposals per target when > 0. Set to 0 or negative
               to use all CNOS proposals per (scene, image, object).
               Has no effect when use_gt_mask=True.
        save_visualizations: If True, save composite visualisations per detection.
        vis_dir: Output directory for visualisation images.
        models_dir: Directory with BOP object meshes (obj_XXXXXX.ply) for the
                    pose-contour overlay. When None, the pose panel is skipped.
        pose_solver: Pose estimation method — 'transformer' (learned PnP Transformer,
                     default) or 'ransac' (OpenCV RANSAC w/ EPnP).
    """
    if save_visualizations and vis_dir is None:
        vis_dir = os.path.join(output_dir, "vis")
    # Mesh cache: obj_id -> trimesh.Trimesh (metres) or None
    mesh_cache: Dict[int, object] = {}
    # Load model
    pose_pipeline = load_pretrained_model(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    patch_size = pose_pipeline._patch_size # TODO: not a good idea to access private member
    targets = load_test_targets(dataset_root)

    # Determine file extension for the dataset
    if dataset_name == "itodd":
        file_ext = "tif"
    else:
        file_ext = "png"
    
    inst_counts: Dict[Tuple[int, int, int], int] = {}
    if targets:
        for t in targets:
            key = (int(t["scene_id"]), int(t["im_id"]), int(t["obj_id"]))
            inst_counts[key] = int(t.get("inst_count", 1))

    if use_gt_mask:
        # GT-mask mode: skip CNOS entirely, build dataset from scene_gt.json
        print("\nuse_gt_mask=True: skipping CNOS detections, using GT masks from mask_visib/")
        dataset = BOPDataset(
            dataset_root=dataset_root,
            detections_path="",  # unused in GT mode
            split="test",
            load_gt=False,
            use_gt_mask=True,
            file_ext=file_ext,
        )

        if targets:
            # Filter GT samples to only those present in test_targets_bop19.json.
            # BOP excludes instances with <10% visibility (dataset-dependent),
            # and test_targets encodes exactly which (scene, image, object) triplets
            # are valid for evaluation.
            target_keys = {
                (int(t["scene_id"]), int(t["im_id"]), int(t["obj_id"]))
                for t in targets
            }
            n_before = len(dataset.detections)
            dataset.detections = [
                s for s in dataset.detections
                if (s["scene_id"], s["im_id"], s["obj_id"]) in target_keys
            ]
            n_removed = n_before - len(dataset.detections)
            print(
                f"Filtered GT samples: {len(dataset.detections)} kept, "
                f"{n_removed} removed (not in test_targets_bop19.json / below visibility threshold)"
            )
        else:
            print(
                "Warning: no test_targets_bop19.json found; running on ALL GT instances "
                "(may include low-visibility objects excluded by BOP evaluation)."
            )
    else:
        # CNOS mode: load and filter detections
        print(f"\nLoading CNOS detections from {detections_path}")
        with open(detections_path, 'r') as f:
            raw_detections = json.load(f)
        print(f"Loaded {len(raw_detections)} raw detection proposals")

        if targets:
            print(f"Loaded {len(targets)} targets from test_targets_bop19.json (target-based filtering, top_k={detections_top_k})")
            filtered_detections, num_duplicates = filter_detections(
                raw_detections, targets=targets, top_k=detections_top_k
            )
        else:
            print("No test_targets_bop19.json found; using fallback (highest-scoring proposal per scene/image/object)")
            filtered_detections, num_duplicates = filter_detections(raw_detections)
        print(f"Filtered to {len(filtered_detections)} detections")
        print(f"Removed {num_duplicates} proposals")

        # Create dataset with filtered detections
        print(f"\nLoading BOP dataset from {dataset_root}")
        dataset = BOPDataset(
            dataset_root=dataset_root,
            detections_path=detections_path,  # Path still needed for metadata
            split="test",
            load_gt=False,
            preloaded_detections=filtered_detections,  # Pass filtered detections
            use_gt_mask=False,
            file_ext=file_ext,
        )

    # Cache for onboarded models (one per object)
    onboarded_model_cache = {}

    # Collect candidate predictions per (scene_id, im_id, obj_id)
    candidates_by_key: Dict[Tuple[int, int, int], List[Dict]] = {}
    failed_count = 0
    
    # Track time per image (scene_id, im_id) as required by BOP
    # BOP spec: "all estimates with the same scene_id and im_id must have the same value of time"
    image_times = defaultdict(float)  # {(scene_id, im_id): total_time_seconds}
        
    # Run inference on each detection
    print("\nRunning inference...")
    for idx in tqdm(range(len(dataset)), desc="Processing detections"):
        try:
            sample = dataset[idx]
            
            obj_id = sample['obj_id']
            scene_id = sample['scene_id']
            im_id = sample['im_id']
            image_key = (scene_id, im_id)
            
            # Load onboarded model for this object if not cached
            if obj_id not in onboarded_model_cache:
                try:
                    # Load onboarded model for this object
                    onboarded_model_cache[obj_id] = OnboardedModel(template_dir, obj_id, device)
                except Exception as e:
                    print(f"\nError loading onboarded model for object {obj_id}: {e}")
                    onboarded_model_cache[obj_id] = None
                    continue
            
            # Skip if onboarded model loading failed for this object
            if onboarded_model_cache[obj_id] is None:
                print(f"Skipping object {obj_id} (onboarded model could not be loaded)")
                continue
            
            # Get template data for this object
            onboarded_model = onboarded_model_cache[obj_id]
            template_enc_feats, template_pos = onboarded_model.get_all_encoded_features()          # (N, P, D)
            template_camera_w2c = onboarded_model.get_all_template_poses()          # (N, 4, 4)
            template_depths = onboarded_model.get_all_depths()
            template_M = onboarded_model.get_all_affine_M()
            template_K = onboarded_model.get_all_K()

            N, P = template_enc_feats.shape[:2]

            # Run inference and measure time
            start_time = time.time()

            with torch.no_grad():
                result = pose_pipeline.forward(
                    query_rgb=sample['rgb'],
                    query_mask=sample['mask'],
                    query_bbox=sample['bbox'],
                    query_K=sample['camera_K'],
                    template_enc_feats=template_enc_feats,
                    template_pos=template_pos,
                    template_depth=template_depths,
                    template_M=template_M,
                    template_K=template_K,
                    template_camera_w2c=template_camera_w2c,
                    return_visualization_data=save_visualizations,
                    pose_solver=pose_solver,
                )

            if save_visualizations and vis_dir:
                try:
                    query_cropped = result["query_cropped_rgb"]
                    if query_cropped.max() <= 1.0:
                        query_cropped = (query_cropped * 255).clip(0, 255).astype(np.uint8)

                    # Re-derive affine_M and crop the CNOS mask to crop space
                    prep = preprocess_rgb(
                        rgb=sample['rgb'],
                        mask=sample.get('mask', np.ones(sample['rgb'].shape[:2], np.uint8)),
                        bbox=sample['bbox'],
                        crop_size=pose_pipeline._crop_size,
                    )
                    # Crop query mask to match query crop
                    raw_mask = sample.get('mask', np.zeros(sample['rgb'].shape[:2], np.uint8))
                    mask_cropped, _ = crop_resize_pad(
                        raw_mask.astype(np.uint8), sample['bbox'], pose_pipeline._crop_size
                    )

                    # Load mesh (cached per obj_id)
                    if obj_id not in mesh_cache:
                        mesh_cache[obj_id] = None
                        if models_dir:
                            mesh_path = Path(models_dir) / f"obj_{obj_id:06d}.ply"
                            if mesh_path.exists():
                                try:
                                    mesh_cache[obj_id] = load_mesh(
                                        str(mesh_path), mesh_units="mm"
                                    )
                                except Exception:
                                    pass

                    save_visualization(
                        result=result,
                        query_cropped_rgb=query_cropped,
                        query_mask_cropped=mask_cropped,
                        template_dir=template_dir,
                        obj_id=obj_id,
                        crop_size=pose_pipeline._crop_size,
                        patch_size=pose_pipeline._patch_size,
                        camera_K_full=sample['camera_K'],
                        affine_M=prep['affine_M'],
                        full_hw=(sample['rgb'].shape[0], sample['rgb'].shape[1]),
                        obj_mesh=mesh_cache.get(obj_id),
                        vis_dir=vis_dir,
                        scene_id=scene_id,
                        im_id=im_id,
                        obj_id_for_name=obj_id,
                        detection_idx=idx,
                        top_k=5,
                    )
                except Exception as e:
                    import traceback
                    print(f"\nWarning: visualization failed for det {idx}: {e}")
                    traceback.print_exc()
            
            inference_time = time.time() - start_time
            # Accumulate time for this image
            image_times[image_key] += inference_time
            
            # Extract pose
            pose_matrix = result['pose']  # (4, 4) numpy array, translation is in meters
            R = pose_matrix[:3, :3]
            t = pose_matrix[:3, 3]
            
            # BOP expects translation in millimeters
            t_mm = t * 1000.0
            
            # Store candidate prediction; time will be assigned later per image
            key = (scene_id, im_id, obj_id)
            candidate = {
                'scene_id': scene_id,
                'im_id': im_id,
                'obj_id': obj_id,
                'score': result['score'],
                'R': R,
                't': t_mm,  # BOP format uses millimeters
                'time': None,  # Will be set later based on image_times
            }
            if key not in candidates_by_key:
                candidates_by_key[key] = []
            candidates_by_key[key].append(candidate)
            
        except Exception as e:
            print(f"\nError processing detection {idx}: {e}")
            import traceback
            traceback.print_exc()
            failed_count += 1
            continue
    
    # Re-rank candidates per (scene_id, im_id, obj_id) using coarse pose score
    predictions: List[Dict] = []
    # TODO: This may totally miss some of the object instances
    # Consider the case the obj instance is occludeded, then it's score might be low
    # So, I think we shouldn't sort or do any kind of filtering here. They should be done in the inference
    # But thing is that CNOS doesn't know how many instance exist in the image. 
    for key, cand_list in candidates_by_key.items():
        # Sort by score descending
        sorted_cands = sorted(cand_list, key=lambda c: c['score'], reverse=True)

        # Determine how many instances to keep for this key
        if inst_counts and key in inst_counts:
            num_keep = min(inst_counts[key], len(sorted_cands))
        else:
            # Fallback: keep a single best pose per (scene, image, object)
            num_keep = 1

        # Add the best predictions based on the instance counts in the scene 
        for cand in sorted_cands[:num_keep]:
            # Assign per-image time to all predictions
            # BOP spec requires all predictions from same image to have same time value
            cand['time'] = image_times.get((cand['scene_id'], cand['im_id']), -1.0)
            predictions.append(cand)

    
    # Calculate total inference time
    total_inference_time = sum(image_times.values())
    
    # Print statistics
    print("\n" + "="*60)
    print("INFERENCE STATISTICS")
    print("="*60)
    print(f"Unique images processed: {len(image_times)}")
    print(f"Total detections processed: {len(dataset)}")
    print(f"Successful predictions: {len(predictions)}")
    print(f"Failed predictions: {failed_count}")
    print(f"Total inference time: {total_inference_time:.2f}s")
    if len(predictions) > 0:
        print(f"Average time per image: {total_inference_time/len(image_times):.3f}s")
        print(f"Average time per detection: {total_inference_time/len(predictions):.3f}s")
    print("="*60)
    
    # Export predictions in BOP format
    if len(predictions) > 0:
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nExporting {len(predictions)} predictions to BOP format...")
        
        # Export CSV (required for BOP evaluation)
        csv_path = export_bop_csv(
            pose_predictions=predictions,
            method_name="pnptransformer",
            dataset=dataset_name,
            output_dir=output_dir,
            append=False
        )
        print(f"CSV results saved to: {csv_path}")
        
    else:
        print("\nNo predictions to export!")


def _find_detections(dataset_name: str, detections_root: str = "data/default_detections") -> str:
    """
    Auto-discover a CNOS detection JSON for `dataset_name` inside `detections_root`.

    Looks for any file matching ``cnos-fastsam_{dataset_name}-test*.json``.
    Returns the path of the first match, or an empty string when none is found.
    """
    import glob
    pattern = os.path.join(detections_root, f"cnos-fastsam_{dataset_name}-test*.json")
    matches = sorted(glob.glob(pattern))
    if matches:
        return matches[0]
    return ""


def main():
    parser = argparse.ArgumentParser(
        description="Run PosePipeline inference on BOP dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Core inputs (required) ────────────────────────────────────────────────
    parser.add_argument(
        "--dataset-root",
        type=str,
        required=True,
        help="Root directory containing all BOP datasets (e.g. data/bop_datasets).",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help="BOP dataset name (e.g. lmo, ycbv, tless).",
    )
    parser.add_argument(
        "--templates-root",
        type=str,
        required=True,
        help=(
            "Root directory that holds per-dataset onboarding outputs "
            "(e.g. data/onboarding). The template directory for the current "
            "dataset is resolved as <templates-root>/<dataset-name>."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help=(
            "Path to PosePipeline model weights. Accepts:\n"
            "  .pt   — standalone inference bundle (see scripts/convert_checkpoint.py)\n"
            "  .ckpt — PyTorch Lightning training checkpoint (auto-detected)"
        ),
    )

    # ── Optional overrides ────────────────────────────────────────────────────
    parser.add_argument(
        "--detections-path",
        type=str,
        default=None,
        help=(
            "Path to CNOS detection JSON. When omitted the script auto-discovers "
            "data/default_detections/cnos-fastsam_<dataset-name>-test*.json. "
            "Ignored when --use-gt-mask is set."
        ),
    )
    parser.add_argument(
        "--detections-top-k",
        type=int,
        default=1,
        help=(
            "Max CNOS proposals per BOP target. "
            "Set to 0 or negative to use all proposals."
        ),
    )
    parser.add_argument(
        "--use-gt-mask",
        action="store_true",
        default=False,
        help=(
            "Use ground-truth masks from mask_visib/ instead of CNOS detections "
            "to measure raw pose estimation accuracy."
        ),
    ),
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for BOP predictions.",
    ),
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on.",
    ),
    parser.add_argument(
        "--save-visualizations",
        action="store_true",
        help=(
            "Save composite visualisations (mask | pose contour, top-5 templates, "
            "correspondences) for each detection. Written to visualizations/<dataset-name>/."
        ),
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=None,
        help=(
            "Directory containing BOP object meshes (obj_XXXXXX.ply) used for the "
            "rendered pose-contour overlay. When omitted the pose panel is blank."
        ),
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="croco",
        choices=["croco", "dino"],
    )
    parser.add_argument(
        "--pose-solver",
        type=str,
        choices=["transformer", "ransac"],
        default="transformer",
        help=(
            "Pose recovery backend. "
            "'transformer' uses the learned PnP Transformer (default). "
            "'ransac' uses OpenCV RANSAC w/ EPnP for ablation studies."
        ),
    )

    args = parser.parse_args()

    # Derive paths automatically
    dataset_name   = args.dataset_name
    datasets_root  = args.dataset_root.rstrip("/")
    templates_root = args.templates_root.rstrip("/")

    dataset_dir  = os.path.join(datasets_root, dataset_name)
    template_dir = os.path.join(templates_root, f"{dataset_name}_{args.encoder}")
    vis_dir      = os.path.join("visualizations", dataset_name)

    if args.output_dir is None:
        output_dir = os.path.join(f"results", args.pose_solver, dataset_name)
    else:
        output_dir = args.output_dir

    detections_path = args.detections_path
    if not detections_path and not args.use_gt_mask:
        detections_path = _find_detections(dataset_name)
        if detections_path:
            print(f"Auto-discovered detections: {detections_path}")
        else:
            parser.error(
                f"No detections file found for '{dataset_name}' in data/default_detections/. "
                "Provide --detections-path explicitly or use --use-gt-mask."
            )

    print(f"Dataset name : {dataset_name}")
    print(f"Dataset dir  : {dataset_dir}")
    print(f"Template dir : {template_dir}")
    print(f"Output dir   : {output_dir}")
    if args.save_visualizations:
        print(f"Vis dir      : {vis_dir}")
    if not args.use_gt_mask:
        print(f"Detections   : {detections_path}")

    run_inference(
        dataset_root=dataset_dir,
        detections_path=detections_path or "",
        checkpoint_path=args.checkpoint,
        template_dir=template_dir,
        output_dir=output_dir,
        dataset_name=dataset_name,
        device=args.device,
        detections_top_k=args.detections_top_k,
        use_gt_mask=args.use_gt_mask,
        save_visualizations=args.save_visualizations,
        vis_dir=vis_dir if args.save_visualizations else None,
        models_dir=args.models_dir,
        pose_solver=args.pose_solver,
    )



if __name__ == "__main__":
    main()

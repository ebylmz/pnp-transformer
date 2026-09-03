import torch
import torch.utils.data as data
import numpy as np
import cv2
import json
import os
import logging
from typing import Dict, List, Tuple, Optional, Union, Any
from PIL import Image
from pathlib import Path
import yaml
import trimesh


def crop_resize_pad(
    image: np.ndarray,
    bbox: List[int],
    target_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Crop image to bbox, resize preserving aspect ratio, and pad to square.
    
    Args:
        image: Input image (H, W) or (H, W, C)
        bbox: Bounding box [x, y, w, h]
        target_size: Target size for output (e.g., 224)
    
    Returns:
        Tuple of (processed_image, affine_matrix_M)
        affine_matrix_M: 3x3 matrix mapping from full (original) space to cropped space.
    """
    x, y, w, h = bbox
    x, y, w, h = int(x), int(y), int(w), int(h)
    
    # Ensure bbox is within image bounds
    h_img, w_img = image.shape[:2]
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    w = min(w, w_img - x)
    h = min(h, h_img - y)
    
    # Build affine transformation matrix
    # 2D shift that moves the top left coordinate (x, y) to (0, 0) in cropped space
    # in other words the coordinate in cropped space (x', y') corresponds to (x + x', y + y') in full space
    M_crop = np.eye(3, dtype=np.float32)
    M_crop[:2, 2] = [-x, -y]
    
    # Crop
    cropped = image[y:y+h, x:x+w]
    
    # Compute scale based on max dimension (preserves aspect ratio)
    scale = target_size / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize with preserved aspect ratio
    if len(cropped.shape) == 3:
        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    
    M_resize = np.eye(3, dtype=np.float32)
    M_resize[:2, :2] *= scale
    
    # Pad to square
    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left
    
    padded = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=0
    )
    
    M_pad = np.eye(3, dtype=np.float32)
    M_pad[:2, 2] = [pad_left, pad_top]
    
    # Combine transformations: M maps from original to cropped
    M = M_pad @ M_resize @ M_crop
    
    return padded, M


# TODO: This function is not needed use crop_resize_pad function instead.
def preprocess_rgb(
    rgb: np.ndarray,           # (H, W, 3)
    mask: np.ndarray,          # (H, W)
    bbox: List[int],           # [x, y, w, h]
    crop_size: int = 224
) -> Dict[str, np.ndarray]:
    """
    Preprocess an RGB query image for XPose inference.

    Applies crop/resize/pad while preserving the affine transform so that
    patch coordinates can be mapped back to the original image space for
    depth sampling and K-normalisation.

    Args:
        rgb:       (H, W, 3) uint8 RGB image.
        mask:      (H, W) binary mask.
        bbox:      [x, y, w, h] bounding box.
        crop_size: Target square crop size (default: 224).

    Returns:
        Dictionary with keys:
            cropped_rgb:  (crop_size, crop_size, 3) uint8
            cropped_mask: (crop_size, crop_size) bool
            affine_M:     (3, 3) float32 — maps full-image → crop coordinates
    """
    cropped_rgb, affine_M = crop_resize_pad(rgb, bbox, crop_size)
    cropped_mask, _ = crop_resize_pad(mask.astype(np.uint8), bbox, crop_size)
    cropped_mask = cropped_mask > 0
    return {
        'cropped_rgb': cropped_rgb,
        'cropped_mask': cropped_mask,
        'affine_M': affine_M,
    }

def compute_patch_centers(crop_size: int, patch_size: int) -> torch.Tensor:
    """
    Compute patch center coordinates in cropped image.
    
    Args:
        crop_size: Size of cropped image (e.g., 224)
        patch_size: Size of patches (e.g., 14)
    
    Returns:
        centers: (P, 2) patch centers in (x, y) format
    """
    x = torch.arange(0, crop_size, patch_size, dtype=torch.float32) + patch_size / 2
    y = torch.arange(0, crop_size, patch_size, dtype=torch.float32) + patch_size / 2
    
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    centers = torch.stack([xx.flatten(), yy.flatten()], dim=1)  # (P, 2) in (x, y)
    
    return centers


def load_mesh(
    mesh_path: str,
    mesh_units: str = "m",
    scaling_factor: float = 1.0,
) -> trimesh.Trimesh:
    """
    Load a 3D mesh with proper unit conversion and scaling.
    
    All internal pose calculations in XPose use meters convention.
    This function ensures meshes are properly scaled to meters by:
    1. Converting from mesh_units (m or mm) to meters
    2. Applying additional scaling_factor if needed
    
    Args:
        mesh_path: Path to mesh file (supports .obj, .ply, etc.)
        mesh_units: Units of mesh vertices ('m' or 'mm'). Defaults to 'm'.
        scaling_factor: Additional scaling factor applied after unit conversion.
            Defaults to 1.0 (no additional scaling).
            
    Returns:
        Trimesh mesh with vertices in meters
        
    Raises:
        ValueError: If mesh_units is not 'm' or 'mm'
        FileNotFoundError: If mesh file doesn't exist        
    """
    if mesh_units not in ["m", "mm"]:
        raise ValueError(f"mesh_units must be 'm' or 'mm', got '{mesh_units}'")
    
    mesh_path = Path(mesh_path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")
    
    # Compute unit conversion factor
    unit_conversion = {
        "m": 1.0,
        "mm": 0.001,
    }[mesh_units]
    
    # Load mesh
    mesh = trimesh.load(str(mesh_path), force='mesh', process=False)
    
    # Apply total scaling (unit conversion x additional scaling)
    total_scale = unit_conversion * scaling_factor
    if total_scale != 1.0:
        mesh.apply_scale(total_scale)
    
    return mesh


def sample_surface_points(
    mesh: trimesh.Trimesh,
    n_points: int = 1024,
    seed: int = 42,
) -> np.ndarray:
    """
    Uniformly sample points from the surface of a 3D mesh.

    Uses barycentric interpolation over triangles (trimesh.sample.sample_surface)
    which respects triangle area so all parts of the surface are sampled with
    equal density regardless of mesh tessellation.

    Args:
        mesh: Trimesh mesh (vertices should already be in metres).
        n_points: Number of surface points to sample.
        seed: Random seed for reproducibility.

    Returns:
        Float32 array of shape (n_points, 3) with point coordinates in the
        same units as the mesh (metres after load_mesh unit conversion).
    """
    pts, _ = trimesh.sample.sample_surface(mesh, n_points, seed=seed)
    return pts.astype(np.float32)


def export_bop_csv(
    pose_predictions: List[Dict[str, Any]],
    method_name: str,
    dataset: str,
    output_dir: str = "bop_results",
    append: bool = False,
) -> str:
    """
    Export pose predictions to BOP CSV format for evaluation with bop_toolkit_lib.

    Args:
        pose_predictions: List of dicts, each with keys:
            - scene_id (int)
            - im_id (int)
            - obj_id (int)
            - R (np.ndarray, shape (3,3))
            - t (np.ndarray, shape (3,)) in meters
            - score (float)
            - time (float, optional)
        method_name: Name of the method (used as subdir)
        dataset: Dataset name (e.g., 'lmo')
        output_dir: Base output directory
        append: If True, append to existing file
    Returns:
        Path to the saved .csv file
    """
    save_dir = os.path.join(output_dir, method_name)
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"{method_name}_{dataset}-test.csv")
    mode = "a" if append else "w"
    logging.info(f"Saving {len(pose_predictions)} predictions to {out_path} (append={append})")
    
    with open(out_path, mode, encoding="utf-8") as f:
        for pred in pose_predictions:
            # Convert rotation matrix to row-wise format
            R = np.asarray(pred["R"])
            R_flat = R.flatten()  # Flatten to 1D array
            
            t = np.asarray(pred["t"]) # already in mm
            t_flat = t.flatten()
            
            # Format: scene_id,im_id,obj_id,score,R,t,time
            # R is 3x3 matrix flattened row-wise: r11 r12 r13 r21 r22 r23 r31 r32 r33
            # t is 3x1 vector: t1 t2 t3
            line_parts = [
                str(int(pred["scene_id"])),
                str(int(pred["im_id"])),
                str(int(pred["obj_id"])),
                str(float(pred["score"])),
                " ".join([f"{val:.6f}" for val in R_flat]),  # R matrix row-wise
                " ".join([f"{val:.6f}" for val in t_flat]),  # t vector
                str(float(pred.get("time", -1.0)))  # time, -1 if not available
            ]
            f.write(",".join(line_parts) + "\n")
    
    logging.info(f"Saved BOP CSV results to {out_path}")
    return out_path


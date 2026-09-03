"""
Transformation utilities for SE(3) operations.

Provides proper SO(3) operations for rotation matrices instead of using np.linalg.inv().
"""

import numpy as np
import torch
from typing import Union
import torch.nn.functional as F

from pnp_transformer.utils.data_utils import compute_patch_centers

def apply_affine(points_2d: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """
    Apply affine transform to 2D points.
    
    Args:
        points_2d: (B, N, 2) or (N, 2) 2D points
        M: (B, 3, 3) or (3, 3) affine transformation matrix
    
    Returns:
        transformed_points: (B, N, 2) or (N, 2) transformed points
    """
    if points_2d.dim() == 2:
        # Single batch: (N, 2)
        points_hom = torch.cat([points_2d, torch.ones(points_2d.shape[0], 1, device=points_2d.device)], dim=1)  # (N, 3)
        transformed = (M @ points_hom.T).T  # (N, 3)
        return transformed[:, :2] / transformed[:, 2:3]  # (N, 2)
    else:
        # Batch: (B, N, 2)
        B, N = points_2d.shape[:2]
        points_hom = torch.cat([points_2d, torch.ones(B, N, 1, device=points_2d.device)], dim=2)  # (B, N, 3)
        transformed = torch.bmm(M, points_hom.permute(0, 2, 1)).permute(0, 2, 1)  # (B, N, 3)
        return transformed[:, :, :2] / transformed[:, :, 2:3]  # (B, N, 2)


def apply_affine_inverse(points_2d: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """
    Apply inverse affine transform to 2D points.

    Args:
        points_2d: (B, N, 2) 2D points in cropped space
        M: (B, 3, 3) affine transformation matrix

    Returns:
        transformed_points: (B, N, 2) points in full image space
    """
    M_inv = torch.inverse(M)  # (B, 3, 3)
    return apply_affine(points_2d, M_inv)


def unproject_points_2d(points_2d: torch.Tensor, depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    Unproject 2D points to 3D using depth and intrinsics.
    
    Args:
        points_2d: (N, 2) 2D pixel coordinates
        depth: (N,) depth values at those coordinates
        K: (3, 3) camera intrinsics
    
    Returns:
        points_3d: (N, 3) 3D points in camera space
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    
    x = (points_2d[:, 0] - cx) * depth / fx
    y = (points_2d[:, 1] - cy) * depth / fy
    z = depth
    
    return torch.stack([x, y, z], dim=1)


def unproject_points_2d_batched(
    points_2d: torch.Tensor,  # (B, N, 2)
    depth: torch.Tensor,       # (B, N)
    K: torch.Tensor            # (B, 3, 3)
) -> torch.Tensor:
    """
    Batched unprojection of 2D points to 3D using depth and intrinsics.
    
    Args:
        points_2d: (B, N, 2) 2D pixel coordinates
        depth: (B, N) depth values at those coordinates
        K: (B, 3, 3) camera intrinsics
    
    Returns:
        points_3d: (B, N, 3) 3D points in camera space
    """
    fx = K[:, 0, 0].unsqueeze(1)  # (B, 1)
    fy = K[:, 1, 1].unsqueeze(1)  # (B, 1)
    cx = K[:, 0, 2].unsqueeze(1)  # (B, 1)
    cy = K[:, 1, 2].unsqueeze(1)  # (B, 1)
    
    x = (points_2d[:, :, 0] - cx) * depth / fx
    y = (points_2d[:, :, 1] - cy) * depth / fy
    z = depth
    
    return torch.stack([x, y, z], dim=2)  # (B, N, 3)


def sample_depth_at_points(depth_map: torch.Tensor, points_2d: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """
    Sample depth values at 2D point locations using nearest neighbor interpolation.
    
    Args:
        depth_map: (H, W) depth map
        points_2d: (N, 2) 2D coordinates (x, y)
        H, W: Height and width of depth map
    
    Returns:
        depths: (N,) sampled depth values
    """
    # Clamp coordinates to valid range
    x = points_2d[:, 0].clamp(0, W - 1)
    y = points_2d[:, 1].clamp(0, H - 1)
    
    # Convert to integer indices
    x_int = x.long()
    y_int = y.long()
    
    # TODO: Implement bilinear interpolation
    # Sample depth (simple nearest neighbor for now)
    return depth_map[y_int, x_int]


def sample_depth_at_points_batched(
    maps: torch.Tensor,  # (B, H, W) or (B, C, H, W)
    points_2d: torch.Tensor,  # (B, N, 2) in (x, y) format
    mode='bilinear',  # 'bilinear' or 'nearest'
) -> torch.Tensor:
    """
    Batched sampling at 2D point locations using grid_sample.
    
    Args:
        maps: (B, H, W) or (B, C, H, W) maps to sample from
        points_2d: (B, N, 2) 2D coordinates in (x, y) pixel coordinates
    
    Returns:
        sampled: (B, N) or (B, C, N) sampled values
    """
    B, H, W = maps.shape[:3] if maps.dim() == 3 else (maps.shape[0], maps.shape[2], maps.shape[3])
    N = points_2d.shape[1]
    
    # Add channel dim if needed
    if maps.dim() == 3:
        maps = maps.unsqueeze(1)  # (B, 1, H, W)
        squeeze_output = True
    else:
        squeeze_output = False
    
    # Normalize coordinates to [-1, 1] for grid_sample
    # grid_sample expects (x, y) in range [-1, 1] where (-1, -1) is top-left
    x_norm = 2.0 * points_2d[:, :, 0] / (W - 1) - 1.0  # (B, N)
    y_norm = 2.0 * points_2d[:, :, 1] / (H - 1) - 1.0  # (B, N)
    
    # Stack to create grid: (B, N, 2)
    grid = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(1)  # (B, 1, N, 2)
    
    # Sample using grid_sample (bilinear interpolation)
    # Note: grid_sample returns the interpolated VALUES from the map,
    # not coordinates, so no denormalization is needed
    sampled = torch.nn.functional.grid_sample(
        maps.float(),
        grid,
        mode=mode,
        padding_mode='border',
        align_corners=True
    )  # (B, C, 1, N)
    
    sampled = sampled.squeeze(2)  # (B, C, N)
    
    if squeeze_output:
        sampled = sampled.squeeze(1)  # (B, N)
    
    return sampled


def compute_3d_points_from_depth(
    depth_full: torch.Tensor,      # (H, W) full resolution
    mask_cropped: torch.Tensor,    # (crop_size, crop_size)
    camera_K: torch.Tensor,        # (3, 3)
    affine_M: torch.Tensor,        # (3, 3)
    crop_size: int = 224,
    patch_size: int = 14
) -> torch.Tensor:
    """
    Compute 3D points for patches using full depth map.
    
    Follows the same methodology as training (correspondence.py):
    1. Compute patch centers in cropped space
    2. Apply inverse affine to get full image coordinates
    3. Sample depth from full resolution depth map
    4. Unproject to 3D using original camera intrinsics
    
    Args:
        depth_full: Full resolution depth map (H, W) in meters
        mask_cropped: Cropped mask (crop_size, crop_size)
        camera_K: Original camera intrinsics (3, 3)
        affine_M: Affine transform from full to cropped (3, 3)
        crop_size: Cropped image size (default: 224)
        patch_size: DINO patch size (default: 14)
    
    Returns:
        points_3d: (P, 3) 3D points in camera space
    """    
    device = depth_full.device
    
    # 1. Compute patch centers in cropped space
    patch_centers = compute_patch_centers(crop_size, patch_size).to(device)  # (P, 2)
    
    # 2. Transform to full image coordinates
    points_full = apply_affine_inverse(patch_centers, affine_M)  # (P, 2)
    
    # 3. Sample depth from full resolution depth map
    H, W = depth_full.shape
    depths = sample_depth_at_points(depth_full, points_full, H, W)  # (P,)
    
    # 4. Unproject to 3D using original camera intrinsics
    points_3d = unproject_points_2d(points_full, depths, camera_K)  # (P, 3)
    
    return points_3d


def invert_transform_matrix(T: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """
    Invert a 4x4 SE(3) transformation matrix using proper SO(3) operations.
    
    For a transformation matrix T = [R t; 0 1]:
    - R_inv = R^T (transpose for rotation matrices)
    - t_inv = -R^T @ t
    - T_inv = [R^T, -R^T @ t; 0, 1]
    
    This is more numerically stable and correct than np.linalg.inv() for SE(3).
    
    Args:
        T: (4, 4) transformation matrix or (..., 4, 4) batch of matrices
    
    Returns:
        T_inv: Inverted transformation matrix(ces)
    """
    if isinstance(T, torch.Tensor):
        return _invert_transform_torch(T)
    else:
        return _invert_transform_numpy(T)


def _invert_transform_numpy(T: np.ndarray) -> np.ndarray:
    """NumPy implementation of SE(3) inverse."""
    if T.ndim == 2:
        # Single matrix
        assert T.shape == (4, 4), f"Expected (4, 4), got {T.shape}"
        R = T[:3, :3]
        t = T[:3, 3:4]  # Keep as column vector
        
        R_inv = R.T
        t_inv = -R_inv @ t
        
        T_inv = np.eye(4, dtype=T.dtype)
        T_inv[:3, :3] = R_inv
        T_inv[:3, 3:4] = t_inv
        return T_inv
    else:
        # Batch of matrices
        R = T[..., :3, :3]
        t = T[..., :3, 3:4]  # Keep as column vector
        
        R_inv = np.transpose(R, axes=tuple(range(R.ndim - 2)) + (-1, -2))
        t_inv = -R_inv @ t
        
        T_inv = np.tile(np.eye(4, dtype=T.dtype), T.shape[:-2] + (1, 1))
        T_inv[..., :3, :3] = R_inv
        T_inv[..., :3, 3:4] = t_inv
        return T_inv


def _invert_transform_torch(T: torch.Tensor) -> torch.Tensor:
    """PyTorch implementation of SE(3) inverse."""
    if T.ndim == 2:
        # Single matrix
        assert T.shape == (4, 4), f"Expected (4, 4), got {T.shape}"
        R = T[:3, :3]
        t = T[:3, 3:4]  # Keep as column vector
        
        R_inv = R.transpose(-2, -1)
        t_inv = -R_inv @ t
        
        T_inv = torch.eye(4, dtype=T.dtype, device=T.device)
        T_inv[:3, :3] = R_inv
        T_inv[:3, 3:4] = t_inv
        return T_inv
    else:
        # Batch of matrices
        R = T[..., :3, :3]
        t = T[..., :3, 3:4]  # Keep as column vector
        
        R_inv = R.transpose(-2, -1)
        t_inv = -R_inv @ t
        
        T_inv = T.clone()
        T_inv[..., :3, :3] = R_inv
        T_inv[..., :3, 3:4] = t_inv
        return T_inv


def convert_camera_convention(
    matrix: np.ndarray, 
    is_c2w: bool
) -> np.ndarray:
    """
    Converts rotation/pose matrices between OpenCV and OpenGL conventions.
    Symmetric operation (OpenCV -> OpenGL is identical to OpenGL -> OpenCV).

    Args:
        matrix: np.ndarray of shape (..., 3, 3) or (..., 4, 4).
        is_c2w: True if matrix is Camera-to-World (pose). Multiplies on the Right.
                False if matrix is World-to-Camera (extrinsics). Multiplies on the Left.

    Returns:
        Converted matrix with identical shape and dtype.
    """
    out = matrix.copy()
    
    if is_c2w:
        # Camera-to-World: Flip columns 1 and 2 (Y and Z in camera frame)
        # multiply on the right, since camera coordinate frame change (opengl to opencv) 
        # should be applied on the local coordinate frame, before the C2W transformation.
        out[..., :, 1:3] *= -1  # Formula: M @ C 
    else:
        # World-to-Camera: Flip rows 1 and 2 (Y and Z in camera frame)
        # multiply on the left, since camera coordinate frame change (opengl to opencv) 
        # should be applied on the camera coordinate frame, after the W2C transformation.
        out[..., 1:3, :] *= -1  # Formula: C @ M
        
    return out
    

def rotation_matrix_to_6d_torch(R: torch.Tensor) -> torch.Tensor:
    """
    Convert a 3x3 rotation matrix to a continuous 6D representation.
    
    Based on Zhou et al. (CVPR 2019) "On the Continuity of Rotation 
    Representations in Neural Networks". This takes the first two columns 
    of the rotation matrix, which is more suitable for neural network 
    optimization than quaternions or Euler angles.

    Mathematically:
    If $R = [c_1, c_2, c_3]$, returns $[c_1^T, c_2^T]^T$.

    Args:
        R: (3, 3) Rotation matrix.
        
    Returns:
        (6,) Vector containing the flattened first two columns.
    """
    return R[:, :2].reshape(-1)  # row-major flatten

def transform_to_9d_torch(T: torch.Tensor) -> torch.Tensor:
    """
    Convert a 4x4 transformation matrix to a 9D representation (6D Rotation + 3D Translation).
    
    Uses the Zhou et al. 6D convention for the rotation component and appends 
    the translation vector. Useful for predicting pose regressions in deep learning.

    Structure of the output vector:
    $$v = [r_{11}, r_{21}, r_{31}, r_{12}, r_{22}, r_{32}, t_x, t_y, t_z]$$

    Args:
        T: (4, 4) Rigid transformation matrix.
        
    Returns:
        (9,) Vector concatenating the 6D rotation and 3D translation.
    """
    R = T[:3, :3]
    t = T[:3, 3]
    r_6d = rotation_matrix_to_6d_torch(R)
    return torch.cat([r_6d, t], dim=0)

def transform_to_9d_torch_batched(T: torch.Tensor) -> torch.Tensor:
    """
    Convert a batch of 4x4 transformation matrices to 9D representation.
    
    Uses the Zhou et al. 6D convention for the rotation component and appends
    the translation vector.

    Args:
        T: (B, 4, 4) Batch of rigid transformation matrices.
        
    Returns:
        (B, 9) Batch of vectors concatenating 6D rotation and 3D translation.
    """
    R = T[:, :3, :3]  # (B, 3, 3)
    t = T[:, :3, 3]   # (B, 3)
    # First two columns of R, flattened: (B, 3, 2) -> (B, 6)
    r_6d = R[:, :, :2].reshape(T.shape[0], -1)
    return torch.cat([r_6d, t], dim=-1)  # (B, 9)


def rotation_matrix_to_6d(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to 6D representation (first two columns)."""
    return R[:, :2].flatten()  # (6,)

def transform_to_9d(T: np.ndarray) -> np.ndarray:
    """Convert 4x4 transform to 9D (6D rotation + 3D translation)."""
    R = T[:3, :3]
    t = T[:3, 3]
    r_6d = rotation_matrix_to_6d(R)
    return np.concatenate([r_6d, t])  # (9,)


def assemble_pose_matrix(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """``(B,3,3), (B,3)`` → ``(B,4,4)`` rigid transform."""
    B = R.shape[0]
    pose = torch.eye(4, device=R.device, dtype=R.dtype).unsqueeze(0).expand(B, -1, -1).clone()
    pose[:, :3, :3] = R
    pose[:, :3, 3] = t
    return pose


def rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """6-D continuous rotation → SO(3) via Gram-Schmidt

    Args:
        x: ``(B, 6)``
    Returns:
        ``(B, 3, 3)`` rotation matrices with ``det = +1``.
    """
    a1, a2 = x[:, :3], x[:, 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (a2 * b1).sum(dim=-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)

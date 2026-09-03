"""
Ground truth patch correspondence computation for patch-based matching.
"""

import torch
import torch.nn.functional as F
from pnp_transformer.utils.data_utils import compute_patch_centers
from pnp_transformer.utils.transforms import (
    apply_affine, apply_affine_inverse, unproject_points_2d, unproject_points_2d_batched,
    invert_transform_matrix, sample_depth_at_points, sample_depth_at_points_batched
)


def compute_correspondences(
    # Query data
    query_depth_full: torch.Tensor,  # (B, H_full, W_full) - FULL depth
    query_K: torch.Tensor,           # (B, 3, 3) - Original K
    query_M: torch.Tensor,           # (B, 3, 3) - Affine transform
    query_mask_cropped: torch.Tensor,  # (B, H_crop, W_crop)
    query_camera_w2c: torch.Tensor,  # (B, 4, 4) Camera W2C from camera.json
    query_object_m2c: torch.Tensor,  # (B, 4, 4) Object M2C from gt.json
    
    # Template data  
    template_depth_full: torch.Tensor,  # (B, H_full, W_full) - FULL depth
    template_K: torch.Tensor,
    template_M: torch.Tensor,
    template_mask_cropped: torch.Tensor,
    template_camera_w2c: torch.Tensor,  # (B, 4, 4) Template camera W2C (= M2C for templates)
    
    # Config
    crop_size: int = 224,
    patch_size: int = 16,
    depth_threshold: float = 0.05,  # 5% relative depth difference threshold
    mask_sampling_threshold: float = 0.25, # Minimum visible fraction required to keep a patch in mask
) -> torch.Tensor:
    """
    Compute GT patch correspondences following GigaPose's approach.
    
    This matches gigapose/src/dataloader/keypoints.py:sample_pts()
    
    Workflow:
    1. Sample 2D patch centers in CROPPED space
    2. Transform to FULL image coordinates using inverse affine
    3. Unproject using FULL depth maps
    4. Transform query points to template space
    5. Project to template image (full coords)
    6. Transform back to CROPPED coordinates
    7. Distance-based matching (no depth consistency check)
    
    Args:
        query_depth_full: Full resolution query depth maps
        query_K: Query intrinsics
        query_M: Affine transform (full -> crop)
        query_mask_cropped: Query masks in cropped space
        query_camera_w2c: Query camera world-to-camera poses (from camera.json)
        query_object_m2c: Query object model-to-camera poses (from gt.json)
        template_depth_full: Full resolution template depth maps
        template_K: Template intrinsics
        template_M: Affine transform (full -> crop)
        template_mask_cropped: Template masks in cropped space
        template_camera_w2c: Template camera world-to-camera poses (M2C = W2C for templates since templates are rendered with model at world origin)
        crop_size: Size of cropped images
        patch_size: DINO patch size
        depth_threshold: Relative depth difference threshold for visibility check (default: 0.05 = 5%)
        mask_sampling_threshold: Minimum visible fraction required to keep a patch in mask (default: 0.25 = 25%)

    Returns:
        patch_labels: (B, P) correspondence labels
                     patch_labels[b, i] = j means query patch i corresponds to template patch j
                     patch_labels[b, i] = P means no match
        gt_2d_in_template: (B, P, 2) 2D coordinates of matched template patches in cropped template imagespace
        gt_3d_in_template: (B, P, 3) 3D coordinates of matched template patches in template camera space
    """
    B = query_depth_full.shape[0]
    num_patches = (crop_size // patch_size) ** 2
    P = num_patches # P is the no-match class
    device = query_depth_full.device
    
    # Compute patch centers in cropped space (P, 2)
    patch_centers_cropped = compute_patch_centers(crop_size, patch_size).to(device)
    
    # Expand to batch
    patch_centers_batch = patch_centers_cropped.unsqueeze(0).expand(B, P, 2) # (B, P, 2)
    
    # Initialize patch labels as no-match 
    patch_labels = torch.full((B, P), P, dtype=torch.long, device=device)
    
    # Ensure consistent dtypes for all inputs (float32 for GPU efficiency)
    query_M = query_M.float()
    template_M = template_M.float()
    query_K = query_K.float()
    template_K = template_K.float()
    
    # 1. Transform query patch centers from CROPPED to FULL image coordinates
    query_pts_full = apply_affine_inverse(patch_centers_batch, query_M)  # (B, P, 2)
    
    # 2. Sample depth at full image coordinates using grid_sample
    query_depths = sample_depth_at_points_batched(query_depth_full, query_pts_full, mode='bilinear')  # (B, P)
    
    # 3. Check which query patches are within the object mask (in cropped space)
    query_mask_values = sample_depth_at_points_batched(
        query_mask_cropped.float(), patch_centers_batch, mode='bilinear'
    )  # (B, P)
    query_in_mask = query_mask_values >= mask_sampling_threshold  # (B, P) boolean
    
    # 4. Unproject to 3D using FULL depth
    query_pts_3d = unproject_points_2d_batched(
        query_pts_full, query_depths, query_K
    )  # (B, P, 3)
    
    # 5. Transform query 3D points to template camera space
    # Ensure consistent dtypes (cast to float32 for GPU efficiency)
    query_object_m2c = query_object_m2c.float()
    template_camera_w2c = template_camera_w2c.float()
    
    # Compute inverse: camera-to-model transformation using proper SE(3) inverse
    query_camera_c2m = invert_transform_matrix(query_object_m2c)  # (B, 4, 4)
    
    # Combined transformation: query camera -> object -> template camera
    T_query_to_template = torch.bmm(
        template_camera_w2c, query_camera_c2m
    )  # (B, 4, 4)
    
    # Transform points (batched)
    query_pts_3d_hom = torch.cat([
        query_pts_3d,
        torch.ones(B, P, 1, device=device, dtype=query_pts_3d.dtype)
    ], dim=2)  # (B, P, 4)
    
    query_pts_3d_in_template = torch.bmm(
        T_query_to_template, query_pts_3d_hom.transpose(1, 2)
    ).transpose(1, 2)[:, :, :3]  # (B, P, 3)
    
    # 6. Project to template image (FULL coordinates)
    fx = template_K[:, 0, 0].unsqueeze(1)  # (B, 1)
    fy = template_K[:, 1, 1].unsqueeze(1)  # (B, 1)
    cx = template_K[:, 0, 2].unsqueeze(1)  # (B, 1)
    cy = template_K[:, 1, 2].unsqueeze(1)  # (B, 1)
    
    z = query_pts_3d_in_template[:, :, 2]  # (B, P)
    z = torch.where(torch.abs(z) < 1e-6, torch.tensor(1e-6, device=device), z)
    
    x_proj = fx * (query_pts_3d_in_template[:, :, 0] / z) + cx  # (B, P)
    y_proj = fy * (query_pts_3d_in_template[:, :, 1] / z) + cy  # (B, P)
    query_pts_2d_in_template_full = torch.stack([x_proj, y_proj], dim=2)  # (B, P, 2)
    
    # 7. Transform to CROPPED coordinates
    query_pts_2d_in_template_cropped = apply_affine(
        query_pts_2d_in_template_full, template_M
    )  # (B, P, 2)
    
    # 8. Check validity (bounds + positive depth) - vectorized
    valid_bounds = (
        (query_pts_2d_in_template_cropped[:, :, 0] >= 0) &
        (query_pts_2d_in_template_cropped[:, :, 0] < crop_size) &
        (query_pts_2d_in_template_cropped[:, :, 1] >= 0) &
        (query_pts_2d_in_template_cropped[:, :, 1] < crop_size)
    )  # (B, P)
    
    valid_depth = z > 0  # (B, P)
    valid = valid_bounds & valid_depth & query_in_mask  # (B, P)
    
    # 9. Sample template depth and mask at reprojected locations
    template_depths_at_points = sample_depth_at_points_batched(
        template_depth_full, query_pts_2d_in_template_full, mode='bilinear'
    )  # (B, P)
    
    template_mask_at_points = sample_depth_at_points_batched(
        template_mask_cropped.float(), query_pts_2d_in_template_cropped, mode='bilinear'
    )  # (B, P)
    
    in_template_mask = template_mask_at_points >= mask_sampling_threshold  # (B, P)
    
    # 10. Check depth consistency - vectorized
    valid_template_depth = template_depths_at_points > 1e-6
    relative_depth_diff = torch.abs(z - template_depths_at_points) / (template_depths_at_points + 1e-6)
    depth_consistent = (relative_depth_diff <= depth_threshold) & valid_template_depth
    
    # Combined validity: in mask AND depth consistent AND bounds valid
    valid_matches = valid & in_template_mask & depth_consistent  # (B, P)
    
    # 11. For each valid match, find nearest template patch center
    # This part needs to be per-batch due to varying numbers of matches
    for b in range(B):
        if valid_matches[b].sum() == 0:
            continue
        
        # Get valid matched points for this batch
        matched_points = query_pts_2d_in_template_cropped[b][valid_matches[b]]  # (N_matched, 2)
        
        # Compute distances to all template patch centers
        distances = torch.cdist(
            matched_points.float(),
            patch_centers_cropped.float()
        )  # (N_matched, P)
        
        # Find nearest template patch for each matched query point
        _, nearest_indices = torch.min(distances, dim=1)  # (N_matched,)
        
        # Get indices of matched query patches
        matched_query_indices = torch.where(valid_matches[b])[0]
        
        # Assign labels
        patch_labels[b, matched_query_indices] = nearest_indices
                    
    return patch_labels, query_pts_2d_in_template_cropped, query_pts_3d_in_template

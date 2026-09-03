"""
Visualization utilities for patch correspondence training.

This module provides visualization functions for:
- Point clouds and correspondences
- Pose estimation results
- Feature visualizations
- Training progress
- Patch-level correspondences
- PCA-based descriptor visualizations
"""

import os
from typing import Optional, Dict, List, Tuple, Union

import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


class PCAProjector:
    """
    PCA projector for feature visualization.
    
    Projects high-dimensional features to 3D space for RGB visualization.
    """
    
    def __init__(self, n_components: int = 3, whiten: bool = False):
        """
        Initialize PCA projector.
        
        Args:
            n_components: Number of principal components (typically 3 for RGB)
            whiten: Whether to whiten the components
        """
        self.n_components = n_components
        self.whiten = whiten
        self.pca = None

    def fit(self, features: torch.Tensor):
        """
        Fit PCA on features.
        
        Args:
            features: Feature tensor (N, D) where N is number of samples, D is feature dim
        """
        # Convert to numpy for sklearn
        features_np = self._to_numpy(features)
        # Fit PCA
        self.pca = PCA(n_components=self.n_components, whiten=self.whiten)
        self.pca.fit(features_np)
        
    def transform(self, features: torch.Tensor) -> np.ndarray:
        """
        Transform features using fitted PCA.
        
        Args:
            features: Feature tensor (N, D) or (H, W, D)
            
        Returns:
            PCA-transformed features (N, n_components) or (H, W, n_components)
        """
        if self.pca is None:
            raise ValueError("PCA not fitted. Call fit() first.")
            
        # Convert to numpy
        features_np = self._to_numpy(features)
         
        # Store original shape
        original_shape = features_np.shape
        
        # Reshape to (N, D) if needed
        if len(original_shape) == 3:
            H, W, D = original_shape
            features_np = features_np.reshape(H * W, D)
        
        # Transform
        transformed = self.pca.transform(features_np)
        
        # Reshape back if needed
        if len(original_shape) == 3:
            transformed = transformed.reshape(H, W, self.n_components)
            
        return transformed
    
    def fit_transform(self, features: torch.Tensor) -> np.ndarray:
        """
        Fit PCA and transform features.
        
        Args:
            features: Feature tensor (N, D)
            
        Returns:
            PCA-transformed features (N, n_components)
        """
        self.fit(features)
        return self.transform(features)


    def normalize_pca_features(self, features: np.ndarray) -> np.ndarray:
        """
        Normalize PCA features to [0, 1] range.
        
        Args:
            features: PCA-transformed features (..., n_components)
            
        Returns:
            Normalized features in [0, 1] range
        """
        # Normalize each component independently
        normalized = np.zeros_like(features)
        for i in range(features.shape[-1]):
            component = features[..., i]
            min_val = component.min()
            max_val = component.max()
            if max_val > min_val:
                normalized[..., i] = (component - min_val) / (max_val - min_val)
            else:
                normalized[..., i] = 0.5
        
        return normalized

    def _to_numpy(self, x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return x
        

def compute_patch_centers_from_image(
    image_height: int,
    image_width: int,
    patch_size: int = 16
) -> np.ndarray:
    """
    Compute patch centers for a given image size.
    
    Args:
        image_height: Image height in pixels
        image_width: Image width in pixels
        patch_size: Patch size (e.g., 14 for DINOv2 and 16 for DINOv3)
    
    Returns:
        Patch centers (P, 2) in (x, y) format, scanline order
    """
    h_patches = image_height // patch_size
    w_patches = image_width // patch_size
    P = h_patches * w_patches
    
    patch_centers_y = np.arange(patch_size // 2, h_patches * patch_size, patch_size)
    patch_centers_x = np.arange(patch_size // 2, w_patches * patch_size, patch_size)
    
    patch_x, patch_y = np.meshgrid(patch_centers_x, patch_centers_y)
    patch_centers = np.stack([patch_x.flatten(), patch_y.flatten()], axis=1)  # (P, 2)
    
    return patch_centers



def inv_rgb_transform(tensor: torch.Tensor) -> torch.Tensor:
    """
    Inverse RGB normalization (ImageNet statistics).
    
    Args:
        tensor: Normalized image tensor (B, C, H, W) or (C, H, W)
    
    Returns:
        Unnormalized tensor in [0, 1] range
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225], device=tensor.device)
    
    # Handle both batched and single image
    if tensor.dim() == 4:
        mean = mean.view(1, 3, 1, 1)
        std = std.view(1, 3, 1, 1)
    else:
        mean = mean.view(3, 1, 1)
        std = std.view(3, 1, 1)
    
    return tensor * std + mean


def convert_tensor_to_image(
    tensor: torch.Tensor,
    type: str = "rgb",
    unnormalize: bool = True
) -> np.ndarray:
    """
    Convert PyTorch tensor to numpy image array.
    
    Args:
        tensor: Image tensor (B, C, H, W) or (C, H, W)
        type: Type of image ("rgb" or "mask")
        unnormalize: Whether to unnormalize RGB images
    
    Returns:
        Numpy array (B, H, W, C) or (H, W, C) in uint8 format
    """
    if unnormalize and type == "rgb":
        tensor = inv_rgb_transform(tensor)
    
    if type == "rgb":
        # (B, C, H, W) -> (B, H, W, C)
        if tensor.dim() == 4:
            tmp = tensor.permute(0, 2, 3, 1) * 255
        else:
            tmp = tensor.permute(1, 2, 0) * 255
    elif type == "mask":
        tmp = tensor * 255
    
    return np.uint8(tmp.cpu().numpy())


def add_border(image: np.ndarray, color: Tuple[int, int, int], thickness: int = 5) -> np.ndarray:
    """
    Add colored border to image.
    
    Args:
        image: Input image (H, W, C)
        color: Border color (R, G, B)
        thickness: Border thickness in pixels
    
    Returns:
        Image with border
    """
    bordered = image.copy()
    h, w = image.shape[:2]
    cv2.rectangle(bordered, (0, 0), (w-1, h-1), color, thickness)
    return bordered


def write_text_on_image(
    image: np.ndarray,
    text: str,
    position: Optional[Tuple[int, int]] = None,
    font_scale: float = 0.8,
    color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2
) -> None:
    """
    Write text on image (in-place).
    
    Args:
        image: Input image (H, W, C)
        text: Text to write
        position: Text position (x, y). If None, uses top-left with padding
        font_scale: Font scale
        color: Text color (R, G, B)
        thickness: Text thickness
    """
    if position is None:
        position = (10, 30)
    
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def plot_correspondences(
    src_img: np.ndarray,
    src_pts: np.ndarray,
    tar_img: np.ndarray,
    tar_pts: np.ndarray,
    border_color: Optional[Tuple[int, int, int]] = None,
    concate_input: bool = False,
    write_num_matches: bool = True,
    max_num_matches: Optional[int] = None,
) -> np.ndarray:
    """
    Visualize correspondences between two images using OpenCV drawMatches.
    
    Args:
        src_img: Source image (H, W, 3) in RGB, uint8
        src_pts: Source patch centers (N, 2) in pixel coordinates
        tar_img: Target image (H, W, 3) in RGB, uint8
        tar_pts: Target patch centers (N, 2) in pixel coordinates
        border_color: Optional border color (R, G, B)
        concate_input: Whether to concatenate input images above matches
        write_num_matches: Whether to write number of matches on image
        max_num_matches: Maximum number of matches to visualize
    
    Returns:
        Visualization image (H, W, 3) in RGB, uint8
    """
    
    if max_num_matches is not None:
        idx = torch.randperm(src_pts.shape[0])[:max_num_matches]
        src_pts = src_pts[idx]
        tar_pts = tar_pts[idx]

    # Convert to OpenCV KeyPoint format
    src_kpts = [cv2.KeyPoint(float(x), float(y), 1) for x, y in src_pts]
    tar_kpts = [cv2.KeyPoint(float(x), float(y), 1) for x, y in tar_pts]
    
    # Create matches (1-to-1 correspondence)
    matches = [cv2.DMatch(i, i, 0) for i in range(len(src_kpts))]
    
    # Draw matches
    matched_img = cv2.drawMatchesKnn(
        img1=cv2.cvtColor(src_img, cv2.COLOR_RGB2BGR),
        keypoints1=src_kpts,
        img2=cv2.cvtColor(tar_img, cv2.COLOR_RGB2BGR),
        keypoints2=tar_kpts,
        matches1to2=[matches],
        outImg=None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    
    # Convert back to RGB
    matched_img = cv2.cvtColor(matched_img, cv2.COLOR_BGR2RGB)
    
    # Add border if specified
    if border_color is not None:
        matched_img = add_border(matched_img, color=border_color)
    
    # Write number of matches
    if write_num_matches:
        write_text_on_image(matched_img, f"{len(matches)} matches")
    
    # Concatenate input images if requested
    if concate_input:
        input_imgs = np.concatenate([src_img, tar_img], axis=1)
        matched_img = np.concatenate([input_imgs, matched_img], axis=0)
    
    return matched_img


def visualize_pca_features(
    feature_map: torch.Tensor,
    target_size: Optional[Tuple[int, int]] = None,
    pca_projector: Optional[PCAProjector] = None,
    fit_pca: bool = True
) -> Tuple[np.ndarray, PCAProjector]:
    """
    Visualize features using PCA projection to RGB space.
        
    Args:
        feature_map: Feature map tensor (C, H, W) or (H, W, C) or (N, D)
        target_size: Target size (height, width) for upsampling. If None, uses original size
        pca_projector: Pre-fitted PCA projector. If None, creates a new one
        fit_pca: Whether to fit PCA on these features (ignored if pca_projector is provided)
        
    Returns:
        Tuple of:
            - RGB visualization (H, W, 3) as uint8 numpy array
            - PCA projector used for transformation
    """
    # Convert to numpy if tensor
    if isinstance(feature_map, torch.Tensor):
        feature_map_np = feature_map.cpu().numpy()
    else:
        feature_map_np = feature_map
    
    # Ensure feature map is in (H, W, C) format
    if feature_map_np.ndim == 2:
        # (N, D) format - need to infer spatial dimensions
        raise ValueError(
            "2D feature maps require explicit spatial dimensions. "
            "Please reshape to (H, W, D) or (D, H, W) format."
        )
    elif feature_map_np.ndim == 3:
        # Check if (C, H, W) or (H, W, C) format
        # Heuristic: typical feature dimensions are large (e.g., 256, 384, 768)
        # while spatial dimensions for patches are small (e.g., 14, 16, 32)
        # If first dimension > 64 and other dimensions <= 64, likely (C, H, W)
        if feature_map_np.shape[0] > 64 and all(d <= 64 for d in feature_map_np.shape[1:]):
            # (C, H, W) format - convert to (H, W, C)
            feature_map_np = np.transpose(feature_map_np, (1, 2, 0))
        elif feature_map_np.shape[0] < min(feature_map_np.shape[1], feature_map_np.shape[2]):
            # Fallback heuristic: if first dim is smallest, it's (C, H, W)
            feature_map_np = np.transpose(feature_map_np, (1, 2, 0))
    
    H, W, C = feature_map_np.shape
    
    # Upsample if target size is specified
    if target_size is not None:
        target_h, target_w = target_size
        # Convert to (C, H, W) for interpolation
        feature_map_torch = torch.from_numpy(feature_map_np).permute(2, 0, 1).unsqueeze(0).float()
        feature_map_torch = F.interpolate(
            feature_map_torch,
            size=(target_h, target_w),
            mode='nearest'
        )
        feature_map_np = feature_map_torch.squeeze(0).permute(1, 2, 0).numpy()
        H, W, C = feature_map_np.shape
    
    # Reshape to (N, C) for PCA
    features_flat = feature_map_np.reshape(H * W, C)
    
    # Fit or use existing PCA
    if pca_projector is None:
        pca_projector = PCAProjector(n_components=3, whiten=False)
        if fit_pca:
            pca_projector.fit(features_flat)
        else:
            raise ValueError("pca_projector is None and fit_pca is False")
    
    # Transform features
    pca_features = pca_projector.transform(features_flat)
    pca_features = pca_features.reshape(H, W, 3)
    
    # Normalize to [0, 255]
    pca_features_normalized = pca_projector.normalize_pca_features(pca_features)
    pca_rgb = (pca_features_normalized * 255).astype(np.uint8)
    
    return pca_rgb, pca_projector


def _make_contour_overlay(
    img: np.ndarray,
    render: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    dilate_iterations: int = 1,
) -> np.ndarray:
    """
    Overlay a coloured silhouette contour from a rendered image onto ``img``.

    The render is expected to be black (0) where there is no object and
    non-zero where the object is visible. Canny edges are extracted from
    the binary mask and optionally dilated before being painted onto a copy
    of ``img``.

    Args:
        img:               Background RGB image (H, W, 3) uint8.
        render:            Rendered RGB image of the object (H, W, 3) uint8.
                           Only non-zero pixels define the object region.
        color:             RGB colour to paint the contour.
        dilate_iterations: Canny-dilation passes (thicker = more).

    Returns:
        Composite RGB image (H, W, 3) uint8.
    """
    # Build binary mask from the rendered image (any non-zero channel)
    mask_bool = np.any(render > 0, axis=-1)                         # (H, W) bool
    mask_uint8 = (mask_bool.astype(np.uint8) * 255)[:, :, None]     # (H, W, 1)
    mask_rgb = np.concatenate([mask_uint8, mask_uint8, mask_uint8], axis=-1)

    canny = cv2.Canny(mask_rgb, threshold1=30, threshold2=100)

    if dilate_iterations > 0:
        kernel = np.ones((3, 3), np.uint8)
        canny = cv2.dilate(canny, kernel, iterations=dilate_iterations)

    out = img.copy()
    out[canny > 0] = color   # colour is RGB; img is RGB — direct assignment is correct
    return out


def render_pose_overlay(
    image: np.ndarray,
    pose_m2c: np.ndarray,
    camera_K_full: np.ndarray,
    mesh: object,                                   # trimesh.Trimesh
    color: Tuple[int, int, int] = (50, 230, 80),
    dilate_iterations: int = 2,
    affine_M: Optional[np.ndarray] = None,
    full_hw: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Render the 3D mesh at the estimated pose and draw its contour outline.

    Since ``pose_m2c`` is expressed in the **full scene camera frame** (using
    the full camera K), we must:

    1. Render at the **full scene resolution** using the **full camera K**.
    2. Crop the rendered image to the query crop region using the same
       affine transform (``affine_M``) that was applied to the query image.
    3. Apply :func:`_make_contour_overlay` to the cropped render.

    If ``affine_M`` / ``full_hw`` are not provided (e.g. in unit tests),
    we fall back to rendering directly at the crop image size.

    Rendering convention:

    - Camera fixed at ``np.eye(4)`` with Y and Z negated -> OpenCV -> OpenGL.
    - Mesh node placed at ``pose_m2c`` (model -> camera, OpenCV convention).
    - All translations in **metres** (BOP mm values divided by 1 000).

    Args:
        image:          Cropped query RGB image (H_crop, W_crop, 3) uint8.
        pose_m2c:       (4, 4) model->camera pose, translation in **mm**.
        camera_K_full:  (3, 3) **full-image** camera intrinsics (not the crop K).
        mesh:           ``trimesh.Trimesh`` in **metres**
                        (``load_mesh(..., mesh_units="mm")``).
        color:          RGB outline colour.
        dilate_iterations: Canny edge dilation passes.
        affine_M:       (3, 3) affine transform mapping full image coordinates
                        to crop coordinates.
        full_hw:        (H_full, W_full) - full scene image dimensions.
                        Required when ``affine_M`` is provided.

    Returns:
        Composite RGB image (H_crop, W_crop, 3) uint8, or image copy on error.
    """
    try:
        import pyrender as _pr
    except ImportError:
        return image.copy()

    H_crop, W_crop = image.shape[:2]

    # ---- pose: convert translation from mm -> m ---------------------------
    pose_m = pose_m2c.astype(np.float64).copy()
    #pose_m[:3, 3] /= 1000.0                         # mm -> m

    # ---- camera pose: identity + OpenCV -> OpenGL flip --------------------
    # GigaPose convention: camera is fixed; object is moved to pose_m2c.
    cam_pose = np.eye(4, dtype=np.float64)
    cam_pose[1, 1] = -1.0   # flip Y
    cam_pose[2, 2] = -1.0   # flip Z  -> OpenGL (+Y up, -Z forward)

    # ---- decide render target size & intrinsics --------------------------
    use_full_res = (affine_M is not None and full_hw is not None)
    if use_full_res:
        render_H, render_W = full_hw
        K = camera_K_full.astype(np.float64)
    else:
        render_H, render_W = H_crop, W_crop
        K = camera_K_full.astype(np.float64)   # best we have without affine_M

    # ---- build pyrender scene -------------------------------------------
    scene = _pr.Scene(
        bg_color=np.zeros(4),
        ambient_light=np.array([0.5, 0.5, 0.5, 1.0]),
    )

    camera = _pr.IntrinsicsCamera(
        fx=float(K[0, 0]), fy=float(K[1, 1]),
        cx=float(K[0, 2]), cy=float(K[1, 2]),
        znear=0.1, zfar=10.0,
    )
    scene.add(camera, pose=cam_pose)

    light = _pr.DirectionalLight(color=np.ones(3), intensity=3.0)
    scene.add(light, pose=cam_pose)

    pr_mesh = _pr.Mesh.from_trimesh(mesh, smooth=False)
    scene.add(pr_mesh, pose=pose_m)

    # ---- render at (full or crop) resolution ----------------------------
    renderer = _pr.OffscreenRenderer(viewport_width=render_W, viewport_height=render_H)
    try:
        color_img, _ = renderer.render(scene)   # (render_H, render_W, 3) uint8
    except Exception:
        renderer.delete()
        return image.copy()
    renderer.delete()

    # ---- crop rendered image to query-crop space ------------------------
    if use_full_res:
        M_2x3 = affine_M.astype(np.float64)[:2, :]
        color_img = cv2.warpAffine(
            color_img, M_2x3, (W_crop, H_crop),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

    # color_img is now (H_crop, W_crop, 3) uint8 RGB
    return _make_contour_overlay(image, color_img, color=color,
                                 dilate_iterations=dilate_iterations)


def overlay_segmentation_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (255, 180, 0),
    alpha: float = 0.40,
    contour_thickness: int = 2,
) -> np.ndarray:
    """
    Blend a binary segmentation mask over an RGB image, then draw its contour.

    Args:
        image: Background RGB image (H, W, 3) uint8.
        mask:  Binary mask (H, W) - positive values are foreground.
        color: Fill and outline colour in RGB.
        alpha: Opacity of the fill (0 = invisible, 1 = solid).
        contour_thickness: Width of the drawn contour in pixels.

    Returns:
        Composite RGB image (H, W, 3) uint8.
    """
    out = image.copy().astype(np.float32)
    binary = (mask > 0).astype(np.uint8)

    # Semi-transparent fill
    fill = np.zeros_like(image, dtype=np.float32)
    fill[binary == 1] = color
    out = out * (1.0 - alpha * binary[:, :, None]) + fill * alpha
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Solid contour
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    cv2.drawContours(
        out_bgr, contours, -1,
        (color[2], color[1], color[0]),   # RGB -> BGR
        contour_thickness, cv2.LINE_AA,
    )
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

# ---------------------------------------------------------------------------
# Internal helpers for the composite panel assembly
# ---------------------------------------------------------------------------

def _resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    """Resize image to exact width, preserving aspect ratio."""
    h, w = image.shape[:2]
    if w == width:
        return image
    nh = max(1, int(round(h * width / w)))
    return cv2.resize(image, (width, nh), interpolation=cv2.INTER_LINEAR)


def _pad_to_size(
    image: np.ndarray,
    height: int,
    width: int,
    bg: Tuple[int, int, int] = (15, 15, 15),
) -> np.ndarray:
    """Pad image to (height, width) with background colour (top/left aligned)."""
    h, w = image.shape[:2]
    canvas = np.full((height, width, 3), bg, dtype=np.uint8)
    canvas[:min(h, height), :min(w, width)] = image[:min(h, height), :min(w, width)]
    return canvas


def create_combined_pipeline_visualization(
    query_rgb: np.ndarray,
    query_mask: np.ndarray,
    pose_m2c: np.ndarray,
    camera_K_full: np.ndarray,
    top5_template_rgbs: List[np.ndarray],
    best_template_idx_in_top5: int,
    corr_src_pts: np.ndarray,
    corr_tar_pts: np.ndarray,
    corr_template_rgb: np.ndarray,
    obj_mesh: Optional[object] = None,
    model_points_3d: Optional[np.ndarray] = None,
    affine_M: Optional[np.ndarray] = None,
    full_hw: Optional[Tuple[int, int]] = None,
    query_features: Optional[torch.Tensor] = None,
    template_features: Optional[torch.Tensor] = None,
    template_features_transformed: Optional[torch.Tensor] = None,
    target_width: int = 1120,
    row1_height: int = 280,
    row2_height: int = 160,
    save_path: Optional[str] = None,
) -> np.ndarray:
    """
    Assemble a publication-quality multi-row pipeline visualisation.

    Layout (all rows are `target_width` wide)::

      Row 1 (2 panels)  : query+CNOS mask  |  query+projected pose contour
      Row 2 (5 panels)  : top-5 template thumbnails
      Row 3 (full-width): query <-> template correspondences
      Row 4 (3 panels)  : query feat PCA | template feat PCA | transformed feat PCA
                          (omitted when feature tensors are not provided)

    Panel widths are computed per-row so that they always sum to `target_width`.
    Row 1 panels are tall (``row1_height``); row 2 thumbnails are shorter
    (``row2_height``) because there are five of them side-by-side.
    No text is drawn anywhere on the output image.

    Args:
        query_rgb:            Cropped query image (H, W, 3) uint8.
        query_mask:           CNOS segmentation mask (H, W), binary.
        pose_m2c:             Estimated model-to-camera pose (4, 4), translation in mm.
        camera_K_full:        (3, 3) full scene camera intrinsics (not the crop K).
        top5_template_rgbs:   Up to 5 template RGB images.
        best_template_idx_in_top5: Index of the best template in the list.
        corr_src_pts:         (N, 2) query patch centres for correspondences.
        corr_tar_pts:         (N, 2) template patch centres for correspondences.
        corr_template_rgb:    Template image for the correspondence row.
        obj_mesh:             ``trimesh.Trimesh`` in metres — used for the
                              mesh-rendered pose overlay (preferred).
        model_points_3d:      Unused (kept for API compat).
        affine_M:             (3, 3) full->crop affine from ``preprocess_rgbd``.
        full_hw:              (H_full, W_full) full scene image dimensions.
        query_features:       Optional (P, D) query feature tensor.
        template_features:    Optional (P, D) template feature tensor.
        template_features_transformed: Optional (P, D) transformed features.
        target_width:         Output image width in pixels.
        row1_height:          Height of the two large panels in row 1.
        row2_height:          Height of the five template thumbnails in row 2.
        save_path:            If given, save result to this path.

    Returns:
        RGB composite (H_total, target_width, 3) uint8.
    """
    SEP_PX = 2
    SEP_COL: Tuple[int, int, int] = (80, 80, 80)  # subtle light-grey divider

    def vsep(h: int) -> np.ndarray:
        return np.full((h, SEP_PX, 3), SEP_COL, dtype=np.uint8)

    def hsep(w: int) -> np.ndarray:
        return np.full((SEP_PX, w, 3), SEP_COL, dtype=np.uint8)

    def exact(img: np.ndarray, w: int, h: int) -> np.ndarray:
        """Resize to exact (w, h) - no padding, slight squeeze acceptable."""
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

    # ------------------------------------------------------------------
    # Row 1 panels — assembled later (after Row 3) to match Row 3's height
    # ------------------------------------------------------------------
    pw1 = (target_width - SEP_PX) // 2

    mask_panel = overlay_segmentation_mask(query_rgb, query_mask,
                                           color=(255, 180, 0), alpha=0.40,
                                           contour_thickness=2)
    if obj_mesh is not None:
        # Preferred: render full mesh at full resolution, crop to query space
        pose_panel = render_pose_overlay(
            query_rgb, pose_m2c, camera_K_full,
            obj_mesh, color=(50, 230, 80),
            dilate_iterations=2,
            affine_M=affine_M,
            full_hw=full_hw,
        )
    else:
        pose_panel = np.zeros_like(query_rgb)


    # ------------------------------------------------------------------
    # Row 2: up to 5 template thumbnails on dark background
    # ------------------------------------------------------------------
    n_t = max(1, len(top5_template_rgbs))
    pw2 = (target_width - SEP_PX * (n_t - 1)) // n_t

    parts2: List[np.ndarray] = []
    for i, tmpl in enumerate(top5_template_rgbs):
        if parts2:
            parts2.append(vsep(row2_height))
        # Templates are already in rank order (best = leftmost); no border needed
        p2 = exact(tmpl, pw2, row2_height)
        parts2.append(p2)
    row2 = np.concatenate(parts2, axis=1)
    if row2.shape[1] != target_width:
        row2 = cv2.resize(row2, (target_width, row2_height))

    # Row 3: build first at natural aspect ratio, then Row 1 will match its height
    corr_img = plot_correspondences(
        src_img=query_rgb,
        src_pts=corr_src_pts,
        tar_img=corr_template_rgb,
        tar_pts=corr_tar_pts,
        concate_input=False,
        write_num_matches=False,
    )
    row3 = _resize_to_width(corr_img, target_width)
    row3_height = row3.shape[0]   # use this as the canonical height for Row 1 too

    # Row 1 adopts Row 3's height so both rows display at the same visual scale
    row1 = np.concatenate([exact(mask_panel, pw1, row3_height), vsep(row3_height),
                            exact(pose_panel, pw1, row3_height)], axis=1)
    if row1.shape[1] != target_width:
        row1 = cv2.resize(row1, (target_width, row3_height))


    # ------------------------------------------------------------------
    # Assemble rows (row 4 is optional)
    # ------------------------------------------------------------------
    rows: List[np.ndarray] = [
        row1, hsep(target_width),
        row2, hsep(target_width),
        row3,
    ]

    # ------------------------------------------------------------------
    # Row 4: PCA feature maps (query | template | transformed)
    # Included only when all three feature tensors are provided.
    # ------------------------------------------------------------------
    if (
        query_features is not None
        and template_features is not None
        and template_features_transformed is not None
    ):
        H_q, W_q = query_rgb.shape[:2]
        ps = 14
        h_f, w_f = H_q // ps, W_q // ps

        def _prep(f) -> torch.Tensor:
            if not isinstance(f, torch.Tensor):
                f = torch.from_numpy(np.array(f))
            f = f.cpu().float()
            if f.dim() == 2:
                f = f.reshape(h_f, w_f, f.shape[-1])
            elif f.dim() == 3 and f.shape[0] < f.shape[-1]:
                f = f.permute(1, 2, 0)
            return f

        qf  = _prep(query_features)
        tf  = _prep(template_features)
        tft = _prep(template_features_transformed)

        all_f = torch.cat([
            qf.reshape(-1, qf.shape[-1]),
            tf.reshape(-1, tf.shape[-1]),
            tft.reshape(-1, tft.shape[-1]),
        ], dim=0)
        pca_proj = PCAProjector(n_components=3, whiten=False)
        pca_proj.fit(all_f)

        row4_h = row1_height
        pw4 = (target_width - 2 * SEP_PX) // 3

        feat_panels: List[np.ndarray] = []
        for feat in (qf, tf, tft):
            vis, _ = visualize_pca_features(
                feat, target_size=(H_q, W_q),
                pca_projector=pca_proj, fit_pca=False,
            )
            feat_panels.append(exact(vis, pw4, row4_h))

        row4 = np.concatenate([
            feat_panels[0], vsep(row4_h),
            feat_panels[1], vsep(row4_h),
            feat_panels[2],
        ], axis=1)
        if row4.shape[1] != target_width:
            row4 = cv2.resize(row4, (target_width, row4_h))

        rows += [hsep(target_width), row4]

    # ------------------------------------------------------------------
    # Final composite
    # ------------------------------------------------------------------
    visualization = np.concatenate(rows, axis=0)

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        cv2.imwrite(save_path, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))

    return visualization

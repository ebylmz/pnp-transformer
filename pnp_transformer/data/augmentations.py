"""
Data augmentations for RGB and depth images.

Adapted from MegaPose (https://github.com/megapose6d/megapose6d)
Simplified to work directly with numpy arrays instead of SceneObservation dataclass.
"""

import random
from typing import Dict, List, Tuple, Union

import os
import cv2
import numpy as np
import PIL
from PIL import ImageEnhance, ImageFilter
from pathlib import Path


class AugmentationTransform:
    """Base class for augmentation transforms."""
    
    def __call__(self, rgb: np.ndarray, depth: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply augmentation to RGB and/or depth.
        
        Args:
            rgb: RGB image (H, W, 3) uint8
            depth: Depth map (H, W) float32, optional
            
        Returns:
            Augmented (rgb, depth) tuple
        """
        raise NotImplementedError


class Augmentation:
    """Wrapper to apply augmentation with probability p."""
    
    def __init__(
        self,
        transform: Union[AugmentationTransform, List["Augmentation"]],
        p: float = 1.0,
    ):
        self.p = p
        self.transform = transform
    
    def __call__(self, rgb: np.ndarray, depth: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        if random.random() <= self.p:
            if isinstance(self.transform, list):
                for transform_ in self.transform:
                    rgb, depth = transform_(rgb, depth)
            else:
                rgb, depth = self.transform(rgb, depth)
        return rgb, depth


# ============================================================================
# RGB Augmentations
# ============================================================================

class PillowRGBTransform(AugmentationTransform):
    """Base class for PIL-based RGB augmentations."""
    
    def __init__(
        self, 
        pillow_fn: PIL.ImageEnhance._Enhance, 
        factor_interval: Tuple[float, float]
    ):
        self.pillow_fn = pillow_fn
        self.factor_interval = factor_interval
    
    def __call__(self, rgb: np.ndarray, depth: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        rgb_pil = PIL.Image.fromarray(rgb)
        rgb_pil = self.pillow_fn(rgb_pil).enhance(
            factor=random.uniform(*self.factor_interval)
        )
        rgb = np.array(rgb_pil)
        return rgb, depth


class PillowSharpness(PillowRGBTransform):
    """Adjust image sharpness."""
    
    def __init__(self, factor_interval: Tuple[float, float] = (0.0, 50.0)):
        super().__init__(pillow_fn=ImageEnhance.Sharpness, factor_interval=factor_interval)


class PillowContrast(PillowRGBTransform):
    """Adjust image contrast."""
    
    def __init__(self, factor_interval: Tuple[float, float] = (0.2, 50.0)):
        super().__init__(pillow_fn=ImageEnhance.Contrast, factor_interval=factor_interval)


class PillowBrightness(PillowRGBTransform):
    """Adjust image brightness."""
    
    def __init__(self, factor_interval: Tuple[float, float] = (0.1, 6.0)):
        super().__init__(pillow_fn=ImageEnhance.Brightness, factor_interval=factor_interval)


class PillowColor(PillowRGBTransform):
    """Adjust color saturation."""
    
    def __init__(self, factor_interval: Tuple[float, float] = (0.0, 20.0)):
        super().__init__(pillow_fn=ImageEnhance.Color, factor_interval=factor_interval)


class PillowBlur(AugmentationTransform):
    """Apply Gaussian blur to RGB image."""
    
    def __init__(self, factor_interval: Tuple[int, int] = (1, 3)):
        self.factor_interval = factor_interval
    
    def __call__(self, rgb: np.ndarray, depth: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        rgb_pil = PIL.Image.fromarray(rgb)
        k = random.randint(*self.factor_interval)
        rgb_pil = rgb_pil.filter(ImageFilter.GaussianBlur(k))
        rgb = np.array(rgb_pil)
        return rgb, depth


# ============================================================================
# Depth Augmentations
# ============================================================================

class DepthTransform(AugmentationTransform):
    """Base class for depth augmentations."""
    
    def _transform_depth(self, depth: np.ndarray) -> np.ndarray:
        raise NotImplementedError
    
    def __call__(self, rgb: np.ndarray, depth: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        if depth is not None:
            depth = self._transform_depth(depth)
        return rgb, depth


class DepthGaussianNoiseTransform(DepthTransform):
    """Add random Gaussian noise to depth image."""
    
    def __init__(self, std_dev: float = 0.02):
        self.std_dev = std_dev
    
    def _transform_depth(self, depth: np.ndarray) -> np.ndarray:
        depth = np.copy(depth)
        noise = np.random.normal(scale=self.std_dev, size=depth.shape)
        depth[depth > 0] += noise[depth > 0]
        depth = np.clip(depth, 0, np.finfo(np.float32).max)
        return depth


class DepthCorrelatedGaussianNoiseTransform(DepthTransform):
    """Add spatially correlated Gaussian noise to depth image."""
    
    def __init__(
        self,
        std_dev: float = 0.01,
        gp_rescale_factor_min: float = 15.0,
        gp_rescale_factor_max: float = 40.0,
    ):
        self.std_dev = std_dev
        self.gp_rescale_factor_min = gp_rescale_factor_min
        self.gp_rescale_factor_max = gp_rescale_factor_max
    
    def _transform_depth(self, depth: np.ndarray) -> np.ndarray:
        H, W = depth.shape
        depth = np.copy(depth)
        rescale_factor = np.random.uniform(
            low=self.gp_rescale_factor_min,
            high=self.gp_rescale_factor_max,
        )
        
        small_H, small_W = (np.array([H, W]) / rescale_factor).astype(int)
        additive_noise = np.random.normal(
            loc=0.0, scale=self.std_dev, size=(small_H, small_W)
        )
        additive_noise = cv2.resize(
            additive_noise, (W, H), interpolation=cv2.INTER_CUBIC
        )
        depth[depth > 0] += additive_noise[depth > 0]
        depth = np.clip(depth, 0, np.finfo(np.float32).max)
        return depth


class DepthMissingTransform(DepthTransform):
    """Randomly drop out parts of the depth image."""
    
    def __init__(self, max_missing_fraction: float = 0.2):
        self.max_missing_fraction = max_missing_fraction
    
    def _transform_depth(self, depth: np.ndarray) -> np.ndarray:
        depth = np.copy(depth)
        v_idx, u_idx = np.where(depth > 0)
        missing_fraction = np.random.uniform(0, self.max_missing_fraction)
        dropout_ids = np.random.choice(
            np.arange(len(u_idx)), int(missing_fraction * len(u_idx)), replace=False
        )
        depth[v_idx[dropout_ids], u_idx[dropout_ids]] = 0
        return depth


class DepthDropoutTransform(DepthTransform):
    """Set the entire depth image to zero."""
    
    def _transform_depth(self, depth: np.ndarray) -> np.ndarray:
        return np.zeros_like(depth)


class DepthEllipseDropoutTransform(DepthTransform):
    """Randomly drop ellipse-shaped regions in depth image."""
    
    def __init__(
        self,
        ellipse_dropout_mean: float = 10.0,
        ellipse_gamma_shape: float = 5.0,
        ellipse_gamma_scale: float = 1.0,
    ):
        self._noise_params = {
            "ellipse_dropout_mean": ellipse_dropout_mean,
            "ellipse_gamma_scale": ellipse_gamma_scale,
            "ellipse_gamma_shape": ellipse_gamma_shape,
        }
    
    @staticmethod
    def generate_random_ellipses(
        depth_img: np.ndarray, noise_params: Dict[str, float]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Sample number of ellipses to dropout
        num_ellipses_to_dropout = np.random.poisson(
            noise_params["ellipse_dropout_mean"]
        )
        
        # Sample ellipse centers
        nonzero_pixel_indices = np.array(
            np.where(depth_img > 0)
        ).T  # Shape: [#nonzero_pixels x 2]
        
        if len(nonzero_pixel_indices) == 0:
            # No valid pixels, return empty arrays
            return (
                np.array([]), np.array([]), np.array([]), 
                np.array([]).reshape(0, 2)
            )
        
        dropout_centers_indices = np.random.choice(
            nonzero_pixel_indices.shape[0], 
            size=min(num_ellipses_to_dropout, len(nonzero_pixel_indices))
        )
        dropout_centers = nonzero_pixel_indices[dropout_centers_indices, :]
        
        # Sample ellipse radii and angles
        num_ellipses = len(dropout_centers)
        x_radii = np.random.gamma(
            noise_params["ellipse_gamma_shape"],
            noise_params["ellipse_gamma_scale"],
            size=num_ellipses,
        )
        y_radii = np.random.gamma(
            noise_params["ellipse_gamma_shape"],
            noise_params["ellipse_gamma_scale"],
            size=num_ellipses,
        )
        angles = np.random.randint(0, 360, size=num_ellipses)
        
        return x_radii, y_radii, angles, dropout_centers
    
    @staticmethod
    def dropout_random_ellipses(
        depth_img: np.ndarray, noise_params: Dict[str, float]
    ) -> np.ndarray:
        """Randomly drop a few ellipses in the image for robustness."""
        depth_img = depth_img.copy()
        
        (
            x_radii,
            y_radii,
            angles,
            dropout_centers,
        ) = DepthEllipseDropoutTransform.generate_random_ellipses(
            depth_img, noise_params=noise_params
        )
        
        num_ellipses_to_dropout = x_radii.shape[0]
        
        # Dropout ellipses
        for i in range(num_ellipses_to_dropout):
            center = dropout_centers[i, :]
            x_radius = np.round(x_radii[i]).astype(int)
            y_radius = np.round(y_radii[i]).astype(int)
            angle = angles[i]
            
            depth_img = cv2.ellipse(
                depth_img,
                tuple(center[::-1]),
                (x_radius, y_radius),
                angle=angle,
                startAngle=0,
                endAngle=360,
                color=0,
                thickness=-1,
            )
        
        return depth_img
    
    def _transform_depth(self, depth: np.ndarray) -> np.ndarray:
        return self.dropout_random_ellipses(depth, self._noise_params)


class DepthEllipseNoiseTransform(DepthTransform):
    """Add noise to ellipse-shaped regions in depth image."""
    
    def __init__(
        self,
        ellipse_dropout_mean: float = 10.0,
        ellipse_gamma_shape: float = 5.0,
        ellipse_gamma_scale: float = 1.0,
        std_dev: float = 0.01,
    ):
        self.std_dev = std_dev
        self._noise_params = {
            "ellipse_dropout_mean": ellipse_dropout_mean,
            "ellipse_gamma_scale": ellipse_gamma_scale,
            "ellipse_gamma_shape": ellipse_gamma_shape,
        }
    
    def _transform_depth(self, depth: np.ndarray) -> np.ndarray:
        depth_aug = depth.copy()
        
        (
            x_radii,
            y_radii,
            angles,
            dropout_centers,
        ) = DepthEllipseDropoutTransform.generate_random_ellipses(
            depth, noise_params=self._noise_params
        )
        
        num_ellipses_to_dropout = x_radii.shape[0]
        
        additive_noise = np.random.normal(
            loc=0.0, scale=self.std_dev, size=x_radii.shape
        )
        
        # Add noise to ellipses
        noise = np.zeros_like(depth)
        for i in range(num_ellipses_to_dropout):
            center = dropout_centers[i, :]
            x_radius = np.round(x_radii[i]).astype(int)
            y_radius = np.round(y_radii[i]).astype(int)
            angle = angles[i]
            
            noise = cv2.ellipse(
                noise,
                tuple(center[::-1]),
                (x_radius, y_radius),
                angle=angle,
                startAngle=0,
                endAngle=360,
                color=additive_noise[i],
                thickness=-1,
            )
        
        depth_aug[depth > 0] += noise[depth > 0]
        return depth_aug


class DepthBlurTransform(DepthTransform):
    """Apply blur to depth image."""
    
    def __init__(self, factor_interval: Tuple[int, int] = (3, 7)):
        self.factor_interval = factor_interval
    
    def _transform_depth(self, depth: np.ndarray) -> np.ndarray:
        depth = np.copy(depth)
        k = random.randint(*self.factor_interval)
        depth = cv2.blur(depth, (k, k))
        return depth


# ============================================================================
# Occlusion Augmentations
# ============================================================================

class RibbonOcclusionTransform(AugmentationTransform):
    """
    Apply synthetic ribbon-based occlusion to RGB images.
    
    This augmentation creates random ribbon-shaped occluders with real textures
    sampled from the GSO dataset. It ensures a minimum visibility ratio of the
    object to avoid over-occlusion.
    """
    
    def __init__(
        self,
        p_occ: float = 0.8,
        max_ribbons: int = 3,
        w_min: int = 5,
        w_max: int = 40,
        min_visible_threshold: float = 0.3
    ):
        """
        Initialize ribbon occlusion transform.
        
        Args:
            p_occ: Probability of applying occlusion
            max_ribbons: Maximum number of ribbons to generate
            w_min: Minimum ribbon width in pixels
            w_max: Maximum ribbon width in pixels
            min_visible_threshold: Minimum ratio of object that must remain visible
        """
        self.p_occ = p_occ
        self.max_ribbons = max_ribbons
        self.w_min = w_min
        self.w_max = w_max
        self.min_visible_threshold = min_visible_threshold
    

  
    def _get_random_texture(self, height: int, width: int) -> np.ndarray:
        """
        Generates a procedural texture patch on the fly.
        Fast, zero disk I/O, and better for generalization than flat colors.
        """
        # 1. Start with a random base color
        base_color = np.random.randint(0, 256, size=3, dtype=np.uint8)
        texture = np.full((height, width, 3), base_color, dtype=np.uint8)

        # 2. Add "salt and pepper" or grain noise
        noise = np.random.randint(-40, 40, size=(height, width, 3), dtype=np.int16)
        
        # 3. Add a "gradient" or "blob" to simulate lighting/texture
        # This helps the model realize the occluder is a physical surface
        grid_y, grid_x = np.ogrid[:height, :width]
        gradient = (np.sin(grid_x / 10.0) + np.cos(grid_y / 10.0)) * 20
        texture = np.clip(texture.astype(np.int16) + noise + gradient[..., None], 0, 255).astype(np.uint8)
        
        return texture    
            
    def _generate_ribbon_mask(
        self,
        center: Tuple[int, int],
        width: int,
        angle: float,
        length: int,
        image_shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        Generate a rotated rectangle (ribbon) mask.
        
        Args:
            center: (x, y) center of ribbon
            width: Width of ribbon in pixels
            angle: Rotation angle in radians
            length: Length of ribbon in pixels
            image_shape: (H, W) of image
            
        Returns:
            Binary mask (H, W) uint8
        """
        H, W = image_shape
        mask = np.zeros((H, W), dtype=np.uint8)
        
        # Convert angle to degrees for OpenCV
        angle_deg = np.degrees(angle)
        
        # Create rotated rectangle
        rect = ((center[0], center[1]), (length, width), angle_deg)
        box = cv2.boxPoints(rect)
        box = np.int0(box)
        
        # Draw filled rectangle
        cv2.fillPoly(mask, [box], 255)
        
        return mask
    
    def _check_visibility_ratio(
        self,
        occlusion_mask: np.ndarray,
        object_mask: np.ndarray
    ) -> float:
        """
        Compute the ratio of visible object pixels.
        
        Args:
            occlusion_mask: Binary mask of occluded regions (255 = occluded)
            object_mask: Binary mask of object (255 = object)
            
        Returns:
            Ratio of visible object pixels (0.0 to 1.0)
        """
        if object_mask is None:
            return 1.0
        
        object_pixels = (object_mask > 0).sum()
        if object_pixels == 0:
            return 1.0
        
        occluded_object_pixels = ((object_mask > 0) & (occlusion_mask > 0)).sum()
        visible_pixels = object_pixels - occluded_object_pixels
        
        return visible_pixels / object_pixels
    
    def _apply_occlusion(
        self,
        rgb: np.ndarray,
        object_mask: np.ndarray = None
    ) -> np.ndarray:
        """
        Apply ribbon occlusion to RGB image.
        
        Args:
            rgb: RGB image (H, W, 3) uint8
            object_mask: Optional binary mask of object (H, W) uint8
            
        Returns:
            Occluded RGB image (H, W, 3) uint8
        """
        H, W = rgb.shape[:2]
        diagonal = int(np.sqrt(H**2 + W**2))
        
        # Sample number of ribbons
        num_ribbons = random.randint(1, self.max_ribbons)
        
        # Generate combined occlusion mask
        combined_mask = np.zeros((H, W), dtype=np.uint8)
        
        for _ in range(num_ribbons):
            # Random ribbon parameters
            center_x = random.randint(0, W - 1)
            center_y = random.randint(0, H - 1)
            width = random.randint(self.w_min, self.w_max)
            angle = random.uniform(0, np.pi)
            length = diagonal  # Cover full diagonal
            
            # Generate ribbon mask
            ribbon_mask = self._generate_ribbon_mask(
                center=(center_x, center_y),
                width=width,
                angle=angle,
                length=length,
                image_shape=(H, W)
            )
            
            # Combine with existing mask
            combined_mask = cv2.bitwise_or(combined_mask, ribbon_mask)
        
        # Check visibility constraint
        visibility_ratio = self._check_visibility_ratio(combined_mask, object_mask)
        
        if visibility_ratio < self.min_visible_threshold:
            # Failed to generate valid occlusion, return original image
            return rgb
        
        # Generate occluder texture
        texture = self._get_random_texture(H, W)
        
        # Apply occlusion
        mask_3ch = np.stack([combined_mask] * 3, axis=-1) / 255.0
        occluded_rgb = (rgb * (1 - mask_3ch) + texture * mask_3ch).astype(np.uint8)
        
        return occluded_rgb
    
    def __call__(
        self,
        rgb: np.ndarray,
        depth: np.ndarray = None,
        object_mask: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply ribbon occlusion augmentation.
        
        Args:
            rgb: RGB image (H, W, 3) uint8
            depth: Depth map (H, W) float32, optional (not modified)
            object_mask: Object mask (H, W) uint8, optional
            
        Returns:
            Tuple of (augmented_rgb, depth)
        """
        if random.random() <= self.p_occ:
            rgb = self._apply_occlusion(rgb, object_mask)
        
        return rgb, depth

"""
DINOv2 feature extraction for visual features.

This module implements the DINOv2 feature extraction pipeline as described in FoundPose:
- Extract features from query images and rendered views of 3D models
- Uses register token variants (_reg) for better performance
- Extracts features from intermediate layers (following FoundPose):
  - ViT-S/14-reg: layer 9 (out of 12 blocks)
  - ViT-B/14-reg: layer 9 (out of 12 blocks)
  - ViT-L/14-reg: layer 18 (out of 24 blocks)
  - ViT-G/14-reg: layer 18 (out of 40 blocks)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np
from PIL import Image
import cv2


class DINOv2Extractor(nn.Module):
    """
    DINOv2 feature extractor using register token variants for improved performance.
    
    Extracts features from intermediate layers following FoundPose methodology.
    """
    
    def __init__(
        self,
        model_name: str = "dinov2_vitb14_reg",
        patch_size: int = 14,
        device: str = "cuda",
        layer_index: Optional[int] = None
    ):
        """
        Initialize DINOv2 extractor.
        
        Args:
            model_name: DINOv2 model variant (use _reg variants for best performance)
            patch_size: Size of patches (14 for most variants)
            device: Device to run the model on
            layer_index: Layer to extract features from. If None, auto-selects based on model variant
        """
        super().__init__()
        
        self.model_name = model_name
        self.patch_size = patch_size
        self.device = device
        
        # Load DINOv2 model and extract backbone if wrapped
        model = torch.hub.load('facebookresearch/dinov2', model_name)
        self.model = model.backbone if hasattr(model, 'backbone') else model
        
        self.model.eval()
        self.model.to(device)
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
            
        # Get model configuration
        self.feature_dim = self.model.embed_dim
        self.num_register_tokens = getattr(self.model, 'num_register_tokens', 0)
        
        # Auto-select layer index based on model variant (following FoundPose)
        if layer_index is None:
            if 'vits' in model_name or 'vitb' in model_name:
                self.layer_index = 9  # ViT-S/B has 12 blocks
            elif 'vitl' in model_name:
                self.layer_index = 18  # ViT-L has 24 blocks
            elif 'vitg' in model_name:
                self.layer_index = 18  # ViT-G has 40 blocks
            else:
                self.layer_index = min(9, len(self.model.blocks) - 1)
        else:
            self.layer_index = layer_index
        
        # Validate layer index
        if self.layer_index >= len(self.model.blocks):
            raise ValueError(
                f"Layer index {self.layer_index} is out of range. "
                f"Model has {len(self.model.blocks)} blocks."
            )
        
        # Storage for intermediate layer features
        self.intermediate_features = None
        
        # Register forward hook to capture intermediate layer output
        self._register_hook()
        
        print(f"DINOv2 Extractor initialized:")
        print(f"  Model: {model_name}")
        print(f"  Feature dimension: {self.feature_dim}")
        print(f"  Register tokens: {self.num_register_tokens}")
        print(f"  Extracting from layer: {self.layer_index}/{len(self.model.blocks)}")
        
    def _register_hook(self):
        """Register forward hook to capture intermediate layer output."""
        def hook_fn(module, input, output):
            self.intermediate_features = output
        
        self.model.blocks[self.layer_index].register_forward_hook(hook_fn)
    
    def extract_features(
        self, 
        images: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract DINOv2 features from images at the specified intermediate layer.
        
        Args:
            images: Input images of shape (B, C, H, W)
        
        Returns:
            (B, N_patches, D) patch token features.
        """
        with torch.no_grad():
            self.intermediate_features = None
            _ = self.model(images)
            
            if self.intermediate_features is None:
                raise RuntimeError("Failed to extract features. Hook not registered properly.")
            
            # Skip CLS token and register tokens to get patch tokens
            # Token order: [CLS_token, register_tokens, patch_tokens]
            start_idx = 1 + self.num_register_tokens
            patch_features = self.intermediate_features[:, start_idx:, :]

        return patch_features
    
    def upsample_features_to_original_resolution(
        self,
        patch_features: torch.Tensor,
        original_size: Tuple[int, int]
    ) -> torch.Tensor:
        """
        Upsample patch features to original image resolution using bilinear interpolation.
        
        Args:
            patch_features: Patch features (N_patches, D) from DINOv2
            original_size: Original image size (H, W)
            
        Returns:
            Upsampled feature map (H, W, D)
        """
        num_patches, feature_dim = patch_features.shape
        original_h, original_w = original_size
        
        # Calculate patch grid dimensions
        h_patches = original_h // self.patch_size
        w_patches = original_w // self.patch_size
        
        # Verify patch count matches
        expected_patches = h_patches * w_patches
        if expected_patches != num_patches:
            raise ValueError(
                f"Patch count mismatch: expected {expected_patches} from "
                f"{original_h}x{original_w} image, got {num_patches}"
            )
        
        # Reshape to spatial feature map and upsample
        feature_map = patch_features.view(h_patches, w_patches, feature_dim)
        feature_map = feature_map.permute(2, 0, 1).unsqueeze(0)  # (1, D, H_patches, W_patches)
        
        upsampled = F.interpolate(
            feature_map,
            size=(original_h, original_w),
            mode='bilinear',
            align_corners=False
        )
        
        return upsampled.squeeze(0).permute(1, 2, 0)  # (H, W, D)
    
    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for DINOv2.
        
        Maintains original image size for proper spatial correspondence between patches and 3D geometry.
        
        Args:
            image: Input image (H, W, C) in range [0, 255]
            
        Returns:
            Preprocessed image tensor (C, H, W)
        """
        # Convert to PIL if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image.astype(np.uint8))
        
        # Convert to tensor and normalize to [0, 1]
        image_tensor = torch.from_numpy(np.array(image)).float() / 255.0
        
        # Convert HWC to CHW
        if len(image_tensor.shape) == 3:
            image_tensor = image_tensor.permute(2, 0, 1)
        
        # Normalize using ImageNet statistics
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image_tensor = (image_tensor - mean) / std
        
        return image_tensor.to(self.device)

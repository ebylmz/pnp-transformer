"""
DINOv3 feature extraction for visual features.

This module implements the DINOv3 feature extraction pipeline using
HuggingFace Transformers (requires transformers >= 4.56.0).

Supported model names:
  - facebook/dinov3-vits16-pretrain-lvd1689m  (D=384,  12 layers)
  - facebook/dinov3-vitb16-pretrain-lvd1689m  (D=768,  12 layers)
  - facebook/dinov3-vitl16-pretrain-lvd1689m  (D=1024, 24 layers)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import numpy as np
from PIL import Image
from transformers import AutoModel, AutoImageProcessor


class DINOv3Extractor(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        layer_index: Optional[int] = None,
        device: str = "cuda",
    ):
        """
        Initialize DINOv3 extractor.

        Args:
            model_name: HuggingFace model identifier.
                Typical choices:
                  - "facebook/dinov3-vitb16-pretrain-lvd1689m"  (ViT-B/16, D=768)
                  - "facebook/dinov3-vitl16-pretrain-lvd1689m"  (ViT-L/16, D=1024)
            layer_index: If set, extract features from this specific hidden layer
                instead of the final layer.  0-indexed into transformer blocks
                (the embedding layer is index 0 in hidden_states, so block k
                corresponds to hidden_states[k+1]).
                If None (default), last_hidden_state is used (full forward pass).
            device: Target device ("cuda" / "cpu").
        """
        super().__init__()
        self.model_name = model_name
        self.device = device

        # Load backbone (frozen)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.model.to(device)

        for param in self.model.parameters():
            param.requires_grad = False

        # Derive metadata from the model config
        cfg = self.model.config
        self.patch_size = cfg.patch_size            # 16 for all ViT-x/16
        self.feature_dim = cfg.hidden_size          # 768 (B), 1024 (L)
        self.num_register_tokens = getattr(cfg, "num_register_tokens", 0)

        # Resolve layer index for optional intermediate extraction
        if layer_index is None or layer_index == -1:
            self.layer_index = None  # use last_hidden_state
        else:
            if layer_index >= cfg.num_hidden_layers:
                raise ValueError(
                    f"layer_index={layer_index} out of range: "
                    f"model has {cfg.num_hidden_layers} transformer blocks (0..{cfg.num_hidden_layers - 1})."
                )
            self.layer_index = layer_index

        # Whether we need hidden_states at all intermediate layers
        self._need_hidden_states = self.layer_index is not None

        # Extract model-specific normalisation constants from the official processor.
        # Stored as non-persistent buffers so they track device automatically without
        # being saved to checkpoints.
        # Users should apply normalisation before calling extract_features().
        processor = AutoImageProcessor.from_pretrained(model_name)
        self.register_buffer(
            "mean",
            torch.tensor(processor.image_mean).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(processor.image_std).view(1, 3, 1, 1),
            persistent=False,
        )

        print(f"DINOv3 Extractor initialized:")
        print(f"  Model:            {model_name}")
        print(f"  Feature dim:      {self.feature_dim}")
        print(f"  Patch size:       {self.patch_size}")
        print(f"  Register tokens:  {self.num_register_tokens}")
        print(f"  Extraction layer: "
              f"{'last (full forward)' if self.layer_index is None else self.layer_index}")
        print(f"  Norm mean:        {processor.image_mean}")
        print(f"  Norm std:         {processor.image_std}")


    def extract_features(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract DINOv3 dense patch features from a batch of pre-processed images.

        Args:
            images: Float tensor of shape ``(B, 3, H, W)`` in the range
                    ``[0, 1]``, **already normalised** with ``self.mean`` /
                    ``self.std``.

        Returns:
            (B, N_patches, D) patch token features.
        """
        outputs = self.model(
            pixel_values=images,
            output_hidden_states=self._need_hidden_states,
        )

        if self._need_hidden_states and self.layer_index is not None:
            # hidden_states[0] = embedding layer output
            # hidden_states[k+1] = output of block k
            hidden = outputs.hidden_states[self.layer_index + 1]
        else:
            hidden = outputs.last_hidden_state  # (B, 1 + num_reg + N, D)

        # Token layout: [CLS, register_0, ..., register_r, patch_0, ..., patch_N]
        start_idx = 1 + self.num_register_tokens
        patch_features = hidden[:, start_idx:, :]  # (B, N_patches, D)

        return patch_features

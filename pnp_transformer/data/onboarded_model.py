"""
This module provides a simple interface for loading and accessing template features that were generated during the onboarding process.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
import torch


class OnboardedModel:
    """
    Manages pre-extracted template features for a specific object.
    
    Templates are loaded from the onboarding directory structure:
        obj_XXXXXX/
            features.npz  # Contains 'features' (N, P, D), 'points_3d' (N, P, 3),
                          #            'affine_M' (N, 3, 3) full->crop transforms, and
                          #            optional 'pos' (N, P, 2) RoPE patch positions
                          #            (present only for onboarding with CroCo-based encoder).
            metadata.json
    """
    
    def __init__(self, template_dir: str, object_id: int, device: str = "cuda"):
        """
        Initialize onboarded model for a specific object.
        
        Args:
            template_dir: Base template directory (e.g., 'data/onboarding/lmo')
            object_id: Object ID (e.g., 1, 5, 6)
            device: Device to load tensors on
        """
        self.template_dir = template_dir
        self.object_id = object_id
        self.device = device
        
        # Load templates
        self.features, self.points_3d, self.affine_M, self.pos = self._load_templates()

        if self.features is None:
            model_path = os.path.join(template_dir, f"obj_{object_id:06d}")
            raise ValueError(
                f"No templates found in {model_path}. "
                f"Make sure onboarded model exists for object {object_id}."
            )

        # Load template camera W2C poses (for relative pose composition)
        self.template_camera_w2c = self._load_template_poses()

        # Lazy-loaded on first access to avoid large RAM footprint during initialisation
        self._depths: Optional[torch.Tensor] = None
        self._template_K: Optional[torch.Tensor] = None

        print(f"Loaded {self.features.shape[0]} templates for object {object_id}")
    
    def _load_templates(self):
        """
        Load template features, points, affine transforms and optional positional
        embeddings from features.npz.

        The ``pos`` array is only present for 3D models onboarded with CroCo-based encoder.
        For DINO-based onboarded 3D models it is ``None``.

        Returns:
            Tuple of (features, points_3d, affine_M, pos)
            where pos is (N, P, 2) float32 or None.
        """
        model_path = os.path.join(self.template_dir, f"obj_{self.object_id:06d}")

        if not os.path.exists(model_path):
            return None, None, None, None

        features_path = os.path.join(model_path, "features.npz")
        # We don't really need metadata.json file if we have the necessary information stored in features.npz
        # metadata_path = os.path.join(model_path, "metadata.json")

        # Check if features file exists
        if not os.path.exists(features_path):
            print(f"Warning: features.npz not found in {model_path}")
            return None, None, None, None

        try:
            # Load features and points from npz file
            data = np.load(features_path)
            features = torch.from_numpy(data['features']).float().to(self.device)  # (N, P, D)
            points_3d = torch.from_numpy(data['points_3d']).float().to(self.device)  # (N, P, 3)
            # TODO: Instead of affine_M, we can update the camera intrinsics
            # affine_M: full->crop transforms, kept as numpy for visualization math
            affine_M = data['affine_M'] if 'affine_M' in data else None  # (N, 3, 3)

            # Optional: CroCo RoPE positional embeddings (N, P, 2).
            # Absent for DINO-onboarded databases (backward-compatible).
            pos: Optional[torch.Tensor] = None
            if 'pos' in data:
                # NOTE: CroCo expects posinputs to be in long format
                pos = torch.from_numpy(data['pos']).long().to(self.device)  # (N, P, 2)

            return features, points_3d, affine_M, pos

        except Exception as e:
            print(f"Error loading templates for object {self.object_id}: {e}")
            return None, None, None, None
    
    def get_all_encoded_features(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Get all encoded template features and, if available, their positional embeddings.

        Returns:
            features: ``(N, P, D)`` template encoder features.
            pos:      ``(N, P, 2)`` RoPE patch positions required by the CroCo decoder,
                      or ``None`` for DINO-onboarded databases.
        """
        return self.features, self.pos
    
    def get_all_points(self) -> torch.Tensor:
        """
        Get all template 3D points.
        
        Returns:
            Template 3D points (N, P, 3) as torch.Tensor
        """
        return self.points_3d
    
    def get_template(self, idx: int) -> Dict:
        """
        Get a specific template by index.
        
        Args:
            idx: Template index
        
        Returns:
            Template dictionary with 'features' and 'points'
        """
        if idx < 0 or idx >= self.features.shape[0]:
            raise ValueError(f"Template index {idx} out of range [0, {self.features.shape[0]})")
        
        return {
            'features': self.features[idx],  # (P, D)
            'points': self.points_3d[idx]    # (P, 3)
        }
    
    def get_num_templates(self) -> int:
        """Get the number of templates."""
        return self.features.shape[0]
    
    def get_all_affine_M(self) -> torch.Tensor:
        """
        Get all template affine transforms (full -> crop).

        Returns:
            (N, 3, 3) torch.Tensor, or None if not saved in features.npz
            (older template databases generated before affine_M was stored).
        """
        return torch.from_numpy(self.affine_M).to(self.device)
    
    # def get_metadata(self) -> Dict:
    #     """Get template metadata."""
    #     return self.metadata if self.metadata is not None else {}


    def _load_template_poses(self) -> torch.Tensor:
        """
        Load template camera W2C poses from template_poses.npy.
        
        Returns:
            Template camera W2C poses (N, 4, 4) as torch.Tensor
        """
        # Template poses are stored at the base template directory (shared across all objects)
        template_poses_path = os.path.join(self.template_dir, "template_poses.npy")
        
        if not os.path.exists(template_poses_path):
            raise ValueError(
                f"Template poses not found at {template_poses_path}. "
                f"Make sure template_poses.npy exists in the template directory."
            )
        
        template_poses = np.load(template_poses_path)  # (N, 4, 4)
        return torch.from_numpy(template_poses).float().to(self.device)
    
    def get_all_template_poses(self) -> torch.Tensor:
        """
        Get all template camera W2C poses.
        
        Returns:
            Template camera W2C poses (N, 4, 4) as torch.Tensor
        """
        return self.template_camera_w2c

    def get_all_depths(self) -> torch.Tensor:
        """
        Load and return all template depth maps as a float32 tensor in metres.

        Depth PNGs are stored as uint16 millimetres (same convention as BOP
        and ``generate_bop_templates.py``: value / 1000 = metres).

        Returns:
            (N, H, W) float32 tensor on CPU (depths in metres).
        """
        if self._depths is not None:
            return self._depths

        depth_dir = Path(self.template_dir) / f"obj_{self.object_id:06d}" / "depth"
        N = self.features.shape[0]
        depths = []
        for i in range(N):
            p = depth_dir / f"{i:04d}.png"
            if not p.exists():
                raise FileNotFoundError(
                    f"Template depth not found: {p}. "
                    "Re-run template onboarding to generate depth maps."
                )
            d = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if d is None:
                raise IOError(f"Failed to read depth image: {p}")
            depths.append(d.astype(np.float32) / 1000.0)  # mm → metres

        self._depths = torch.from_numpy(np.stack(depths, axis=0))  # (N, H, W)
        return self._depths

    def get_all_K(self) -> torch.Tensor:
        """
        Load and return the shared template camera intrinsics.

        The intrinsics are read from ``<template_dir>/camera_config.json``
        and broadcast to all N templates.

        Returns:
            (N, 3, 3) float32 tensor.
        """
        if self._template_K is not None:
            return self._template_K

        cfg_path = Path(self.template_dir) / "camera_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"camera_config.json not found in {self.template_dir}. "
                "Re-run template onboarding."
            )
        with open(cfg_path) as f:
            cfg = json.load(f)
        K = np.array([
            [cfg["fx"], 0.0,       cfg["cx"]],
            [0.0,       cfg["fy"], cfg["cy"]],
            [0.0,       0.0,       1.0      ],
        ], dtype=np.float32)
        N = self.features.shape[0]
        # Copy K for all templates (TODO: This looks inefficient.)
        self._template_K = torch.from_numpy(np.tile(K[None], (N, 1, 1)))  # (N, 3, 3)
        return self._template_K

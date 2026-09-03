"""
Learned PnP Transformer module for differentiable 6DoF pose estimation.

PnPTransformer
    The primary public module. Owns three sub-blocks:

    PnPEncoder   — correspondence distribution + geometry  →  latent z
    PoseEncoder  — ground-truth SE(3) transform           →  latent z  (same space)
    PoseDecoder — latent z                              →  (R, t)

    ``forward()`` runs the PnPEncoder + PoseDecoder path and returns ``(R, t, z_pred)``.
    ``encode_pose()`` runs PoseEncoder and returns ``z_gt`` for loss supervision.

PnPTransformerLoss
    Thin loss combiner. Receives ``z_pred`` and ``z_gt`` from the caller and
    computes latent-similarity loss + optional pose loss.
"""

from __future__ import annotations

from typing import Tuple, Literal

import torch
import torch.nn as nn
from torch import Tensor

from pnp_transformer.models.transformer.transformer_blocks import TransformerEncoderBlock
from pnp_transformer.utils.transforms import transform_to_9d_torch_batched, assemble_pose_matrix, rot6d_to_matrix


class PnPEncoder(nn.Module):
    """Transformer encoder: patch correspondence tokens → geometric latent ``z``.

    Token per query patch ``i``:
        ``[ u_i, v_i  |  X_i, Y_i, Z_i  | w_i]``
         (2D patch coords camera 1)   (3D camera coords camera 2) (visibility prob)

    Args:
        num_patches:        ``P`` — number of patches (e.g. 196).
        d_pnp:              Transformer embedding dimension.
        n_heads:            Attention heads.
        num_encoder_layers: Self-attention blocks.
        ffn_ratio:          Ratio of FFN hidden dimension to ``d_pnp``.
        d_latent:           Output latent dimension.
        dropout:            Dropout rate.
        use_cls_token:      CLS aggregation vs global average-pool.
        rope_base:          RoPE base frequency.
        rope_normalize_coords: "min" or "max" or "separate"
        rope_shift_coords:    Shift amount for coordinates. If None, use default value.
        rope_jitter_coords:   Jitter amount for coordinates. If None, use default value.
        rope_rescale_coords:  Rescale amount for coordinates. If None, use default value.
        grid_size:          √P (e.g. 14 for 14x14).
    """

    def __init__(
        self,
        d_pnp: int = 512,
        n_heads: int = 8,
        num_encoder_layers: int = 6,
        ffn_ratio: int = 4,
        d_latent: int = 256,
        dropout: float = 0.1,
        use_cls_token: bool = True,
        rope_base: float = 100.0,
        rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        rope_shift_coords: float | None = None,
        rope_jitter_coords: float | None = None,
        rope_rescale_coords: float | None = None,
        grid_size: int = 14,
    ) -> None:
        super().__init__()

        token_in_dim = 2 + 3 + 1   # 2D + 3D + visibility
        self.input_projection = nn.Linear(token_in_dim, d_pnp)

        # If True, we add a CLS token to the input sequence for the encoder.
        self.use_cls_token = use_cls_token
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_pnp))
            nn.init.trunc_normal_(self.cls_token, std=0.02)

        dim_feedforward = int(d_pnp * ffn_ratio)

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(
                d_model=d_pnp,
                n_heads=n_heads,
                dim_feedforward=dim_feedforward,
                dropout_rate=dropout,
                activation="gelu",
                grid_size=grid_size,
                rope_base=rope_base,
                rope_normalize_coords=rope_normalize_coords,
                rope_shift_coords=rope_shift_coords,
                rope_jitter_coords=rope_jitter_coords,
                rope_rescale_coords=rope_rescale_coords,
            )
            for _ in range(num_encoder_layers)
        ])

        self.latent_head = nn.Sequential(
            nn.LayerNorm(d_pnp),
            nn.Linear(d_pnp, d_pnp),
            nn.GELU(),
            nn.Linear(d_pnp, d_latent),
        )

    def forward(
        self,
        pts_2d: Tensor,         # (B, P, 2)
        pts_3d: Tensor,         # (B, P, 3)
        visibilities: Tensor,   # (B, P)
        query_K: Tensor,        # (B, 3, 3) Query camera intrinsics
    ) -> Tensor:                # (B, d_latent)
        B = pts_2d.shape[0]

        pts_2d_norm = self._compute_normalized_2d_pts(pts_2d, query_K)
        x = self.input_projection(
            torch.cat([pts_2d_norm, pts_3d, visibilities.unsqueeze(-1)], dim=-1)
        )  # (B, P, d_pnp)

        if self.use_cls_token:
            x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)

        for block in self.encoder_layers:
            x = block(x)

        if self.use_cls_token:
            summary = x[:, 0] 
        else: # Weighted average pooling
            weights = visibilities.unsqueeze(-1)
            summary = torch.sum(x * weights, dim=1) / (torch.sum(weights, dim=1) + 1e-6)
        return self.latent_head(summary)   # (B, d_latent)


    def _compute_normalized_2d_pts(self, pts_2d: Tensor, query_K: Tensor) -> Tensor:
        """
        Compute camera normalized 2D coordinates for camera-agnostic learning:
        x_norm, y_norm = (u-cx)/fx, (v-cy)/fy
        
        Args:
            pts_2d: (B, P, 2) pixel coordinates
            query_K: (B, 3, 3) camera intrinsics
        Returns:
            (B, P, 2) normalized 2D coordinates
        """
        K  = query_K.to(device=pts_2d.device, dtype=pts_2d.dtype)
        fx = K[:, 0, 0:1]
        fy = K[:, 1, 1:2]
        cx = K[:, 0, 2:3]
        cy = K[:, 1, 2:3]
        
        return torch.stack([
            (pts_2d[:, :, 0] - cx) / fx,
            (pts_2d[:, :, 1] - cy) / fy,
        ], dim=-1)  # (B, P, 2)



class PoseEncoder(nn.Module):
    """Maps an SE(3) transform to the abstract representation space.

    The pose is expressed as a 9D vector (6D rotation + 3D translation)
    and projected by a two-layer SiLU MLP.

    This block lives inside ``PnPTransformer`` and is accessed via
    ``PnPTransformer.encode_pose()``.  It is jointly optimised with the rest
    of the module so that the latent space is shared between both encoders.

    Args:
        d_latent: Must match ``PnPEncoder``'s output dimension.
        d_hidden:  MLP hidden dimension.
    """

    def __init__(self, d_latent: int = 256, d_hidden: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(9, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_latent),
        )

    def forward(self, T: Tensor) -> Tensor:
        """Encode a batch of SE(3) transforms.

        Args:
            T: ``(B, 4, 4)`` rigid transform (e.g. template cam → query cam).

        Returns:
            ``z``: ``(B, d_latent)``.
        """
        return self.mlp(transform_to_9d_torch_batched(T))


class PoseDecoder(nn.Module):
    """Decodes a latent vector into a 6DoF pose ``(R, t)``.

    Uses a two-layer GELU trunk shared by a 6D rotation head
    (Zhou et al., 2019 continuous representation → Gram-Schmidt) and a
    direct 3D translation head.

    Args:
        d_latent: Input latent dimension.
        d_hidden:  Trunk hidden dimension.
    """

    def __init__(self, d_latent: int = 256, d_hidden: int = 256) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(d_latent, d_hidden), nn.GELU(),
            nn.Linear(d_hidden, d_hidden), nn.GELU(),
        )
        self.rot_head   = nn.Linear(d_hidden, 6)
        self.trans_head = nn.Linear(d_hidden, 3)

        # Initialise rotation head → identity-like output at start
        nn.init.zeros_(self.rot_head.weight)
        bias = torch.zeros(6)
        bias[0] = 1.0   # a1 → (1, 0, 0)
        bias[4] = 1.0   # a2 → (0, 1, 0)
        self.rot_head.bias = nn.Parameter(bias)
        nn.init.zeros_(self.trans_head.bias)

    def forward(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Decode latent to ``(R, t)``.

        Args:
            z: ``(B, d_latent)``.

        Returns:
            ``R``: ``(B, 3, 3)`` — valid SO(3).
            ``t``: ``(B, 3)``   — translation.
        """
        h = self.trunk(z)
        return rot6d_to_matrix(self.rot_head(h)), self.trans_head(h)


class PnPTransformer(nn.Module):
    """End-to-end learned PnP module.

    Owns three jointly-trained sub-blocks:

    * PnPEncoder: 2D-3D correspondences + visibilities (confidences) -> latent z
    * PoseEncoder: SE(3) transform -> latent z (shared space)
    * PoseDecoder: latent z -> (R, t)

    Usage
    **Inference / training forward pass:**
    ::

        R, t, z_pred = pnp_transformer(patch_cls_probs, query_pts_2d, template_pts_3d)

    **Get latent target using the GT pose for similarity loss:**
    ::

        z_gt = pnp_transformer.encode_pose(T_gt)

    The ``z_pred`` / ``z_gt`` pair is then passed to ``PnPTransformerLoss``.

    Args:
        d_pnp:              Transformer token dimension.
        n_heads:            Attention heads.
        num_encoder_layers: Self-attention blocks.
        ffn_ratio:          Ratio of FFN hidden dimension to ``d_pnp``.
        d_latent:           Shared geometric bottleneck dimension.
        dropout:            Dropout rate.
        use_cls_token:      CLS vs average-pool aggregation.
        rope_base:          RoPE base frequency.
        grid_size:          √P.
    """

    def __init__(
        self,
        d_pnp_enc: int = 1024,
        d_pose_enc: int = 512,
        d_pose_dec: int = 512,
        n_heads_pnp_enc: int = 16,
        num_encoder_layers: int = 4,
        ffn_ratio: int = 4,
        d_latent: int = 256,
        dropout: float = 0.1,
        use_cls_token: bool = True,
        enable_pose_enc: bool = True,
        rope_base: float = 100.0,
        rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        rope_shift_coords: float | None = None,
        rope_jitter_coords: float | None = None,
        rope_rescale_coords: float | None = None,
        grid_size: int = 14,
    ) -> None:
        super().__init__()

        self.pnp_encoder = PnPEncoder(
            d_pnp=d_pnp_enc, n_heads=n_heads_pnp_enc,
            num_encoder_layers=num_encoder_layers, ffn_ratio=ffn_ratio,
            d_latent=d_latent, dropout=dropout, use_cls_token=use_cls_token,
            rope_base=rope_base, 
            rope_normalize_coords=rope_normalize_coords,
            rope_shift_coords=rope_shift_coords,
            rope_jitter_coords=rope_jitter_coords,
            rope_rescale_coords=rope_rescale_coords,
            grid_size=grid_size,
        )
        self.pose_encoder = (
            PoseEncoder(d_latent=d_latent, d_hidden=d_pose_enc)
            if enable_pose_enc
            else None
        )
        self.pose_decoder = PoseDecoder(d_latent=d_latent, d_hidden=d_pose_dec)

    def forward(
        self,
        pts_2d: Tensor,         # (B, P, 2)
        pts_3d: Tensor,         # (B, P, 3)
        visibilities: Tensor,   # (B, P)
        query_K: Tensor,  # (B, 3, 3)
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Predict pose from patch correspondence distributions.

        Args:
            pts_2d:     ``(B, P, 2)``   — 2D normalized image coordinates of patch centers in camera 1.
            pts_3d:     ``(B, P, 3)``   — 3D camera coordinates in camera 2.
            visibilities:  ``(B, P)`` — visibilities of 2D points in the camera 2 frame.
            query_K:    ``(B, 3, 3)``   — Query camera intrinsics.

        Returns:
            ``R``:      ``(B, 3, 3)`` — SO(3) rotation.
            ``t``:      ``(B, 3)``   — translation.
            ``z``: ``(B, d_latent)`` — intermediate latent.
        """
        z = self.pnp_encoder(pts_2d, pts_3d, visibilities, query_K)
        R, t = self.pose_decoder(z)
        return R, t, z

    def has_pose_encoder(self) -> bool:
        """Check if the pose encoder is initialized."""
        return self.pose_encoder is not None

    def encode_pose(self, T: Tensor) -> Tensor:
        """Encode a SE(3) transform to the shared latent space.

        Args:
            T: ``(B, 4, 4)`` — **relative** rigid transform.

        Returns:
            ``z_gt``: ``(B, d_latent)``.
        """
        if self.pose_encoder is None:
            raise RuntimeError(
                "Cannot call `encode_pose`: `PoseEncoder` is not initialized. "
                "Initialize `PnPTransformer` with `enable_pose_enc=True`."
            )
        return self.pose_encoder(T)

    def decode_pose(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Decode a latent vector to ``(R, t)`` using the shared PoseDecoder.

        Args:
            z: ``(B, d_latent)``.

        Returns:
            ``R``: ``(B, 3, 3)`` — SO(3) rotation.
            ``t``: ``(B, 3)``   — translation vector.
        """
        return self.pose_decoder(z)

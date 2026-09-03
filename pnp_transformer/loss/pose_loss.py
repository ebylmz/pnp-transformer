import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

class JEPAPoseLoss(nn.Module):
    """
    JEPA-style Latent Space Alignment and Pose Recovery Loss.

    Enforces two objectives simultaneously:

    1. **Latent alignment** — L2 between L2-normalised ``z_pnp`` and ``z_pose``.
       Forces PnPEncoder to embed correspondences into the same geometric
       latent space as PoseEncoder (the JEPA "teacher" path).

    2. **Pose recovery** — geodesic rotation loss + L2 translation loss on both
       the PnP path (correspondence → decoder) and the Pose path (GT pose → decoder).
       Both paths share the same PoseDecoder; the Pose path acts as an anchor that
       keeps the decoder well-calibrated.

    Total loss::

        L = lambda_latent * L_latent
          + lambda_rot   * L_rot
          + lambda_trans * L_trans    
    """
    
    def __init__(
        self, 
        lambda_latent: float = 1.0,
        lambda_rot: float = 1.0, 
        lambda_trans: float = 1.0,
    ):
        """
        Args:
            lambda_latent: Weight for the latent embedding alignment loss.
            lambda_rot: Weight for the geodesic rotation loss term.
            lambda_trans: Weight for the translation loss term.
        """
        super().__init__()
        self.lambda_latent = lambda_latent
        self.lambda_rot = lambda_rot
        self.lambda_trans = lambda_trans

    def _l2_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-sample squared L2, averaged over the batch.

        Reduces over the feature dimension first (sum), then averages over
        the batch. This keeps the scale consistent with the geodesic rotation
        loss, which is also a per-sample scalar averaged over the batch.

        Works for both ``(B, D)`` latent tensors and ``(B, 3)`` translation
        vectors.
        """
        return ((pred - target) ** 2).sum(dim=-1).mean()

    def _geodesic_distance(self, R_pred: torch.Tensor, R_gt: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Geodesic distance on SO(3) manifold, per sample.

        Args:
            R_pred: ``(B, 3, 3)`` predicted rotation matrices.
            R_gt:   ``(B, 3, 3)`` ground-truth rotation matrices.
            eps:    Clamp margin to keep ``arccos`` gradient finite.

        Returns:
            ``(B,)`` geodesic distances in radians.
        """
        R_diff = torch.bmm(R_pred.transpose(-2, -1), R_gt)  # (B, 3, 3)
        trace = torch.diagonal(R_diff, dim1=-2, dim2=-1).sum(dim=-1)  # (B,)
        cos_angle = (trace - 1.0) / 2.0  # (B,)
        cos_angle = torch.clamp(cos_angle, -1.0 + eps, 1.0 - eps)
        return torch.acos(cos_angle)  # (B,)

    def forward(
        self,
        z_pnp: torch.Tensor,
        R_pred: torch.Tensor,
        t_pred: torch.Tensor,
        gt_pose: torch.Tensor,
        z_pose: torch.Tensor | None,
    ) -> Dict[str, torch.Tensor]:
        """Compute the combined JEPA pose loss.

        Args:
            z_pnp:             ``(B, D)`` latent from PnPEncoder.
            z_pose:            ``(B, D)`` latent from PoseEncoder.
            pred_R:            ``(B, 3, 3)`` predicted rotation matrix.
            pred_t:            ``(B, 3)`` predicted translation vector.
            gt_pose:           ``(B, 4, 4)`` ground truth relative pose.

        Returns:
            Dict with keys:
                ``loss``           — total weighted scalar loss
                ``latent_loss``    — latent alignment term
                ``rot_loss``       — rotation loss
                ``trans_loss``     — translation loss
        """
        # Handle unbatched input
        if gt_pose.dim() == 2:
            gt_pose = gt_pose.unsqueeze(0)

        R_gt = gt_pose[:, :3, :3]  # (B, 3, 3)
        t_gt = gt_pose[:, :3, 3]   # (B, 3)

        # Latent alignment
        if z_pose is not None:
            z_pnp_norm  = F.normalize(z_pnp,  p=2, dim=-1)
            z_pose_norm = F.normalize(z_pose, p=2, dim=-1)
            latent_loss = self._l2_loss(z_pnp_norm, z_pose_norm)
        else:
            latent_loss = latent_loss = z_pnp.new_zeros(()) # 0.0

        # Pose estimation loss
        rot_loss = self._geodesic_distance(R_pred,  R_gt).mean()
        trans_loss = self._l2_loss(t_pred,  t_gt)

        total_loss = (self.lambda_latent * latent_loss + 
                      self.lambda_rot * rot_loss + 
                      self.lambda_trans * trans_loss)

        return {
            "loss":            total_loss,
            "latent_loss":     latent_loss,
            "rot_loss":        rot_loss,
            "trans_loss":      trans_loss,
        }


class DisentangledPointMatchingLoss(nn.Module):
    """
    Disentangled Point Matching Loss (Co-op / GenFlow style).

    Given N surface points P ∈ R^(BxNx3) in object/model space and a pair of
    camera-space poses (predicted, GT), the loss is the sum of three branches:

        L_rot : mean_N ||(R_pred - R_gt) * P||₂    — rotation error in point space
        L_xy  : ||(tx_pred - tx_gt, ty_pred - ty_gt)||₂  — lateral translation error
        L_z   : |tz_pred - tz_gt|                   — depth translation error

    Each branch freezes all other pose components at GT so its gradient cannot
    corrupt unrelated parameters.

    Total: L = lambda_rot * L_rot + lambda_xy * L_xy + lambda_z * L_z
    """

    def __init__(
        self,
        lambda_rot: float = 1.0,
        lambda_xy: float = 1.0,
        lambda_z: float = 1.0,
    ):
        """
        Args:
            lambda_rot: Weight for the rotation branch. Default: 1.0.
            lambda_xy:  Weight for the lateral (x, y) translation branch. Default: 1.0.
            lambda_z:   Weight for the depth (z) translation branch. Default: 1.0.
        """
        super().__init__()
        self.lambda_rot = lambda_rot
        self.lambda_xy = lambda_xy
        self.lambda_z = lambda_z

    def forward(
        self,
        predicted_pose: torch.Tensor,   # (B, 4, 4)
        gt_pose: torch.Tensor,          # (B, 4, 4)
        surface_points: torch.Tensor,   # (B, N, 3)  object-space, metres
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the disentangled point matching loss.

        Args:
            predicted_pose: Predicted M2C pose matrices (B, 4, 4).
            gt_pose:        Ground-truth M2C pose matrices (B, 4, 4).
            surface_points: Uniformly sampled object surface points in
                            model/object space (B, N, 3). Same units as the
                            translation vectors in predicted_pose / gt_pose.

        Returns:
            Dict with:
                'loss'       : weighted scalar total loss
                'rot_branch' : scalar rotation branch loss
                'xy_branch'  : scalar lateral translation branch loss
                'z_branch'   : scalar depth translation branch loss
        """
        R_pred = predicted_pose[:, :3, :3]   # (B, 3, 3)
        t_pred = predicted_pose[:, :3,  3]   # (B, 3)
        R_gt   = gt_pose[:, :3, :3]
        t_gt   = gt_pose[:, :3,  3]

        # Rotate surface points with GT rotation to form a shared baseline.
        # shape: (B, N, 3)
        P_gt   = torch.bmm(surface_points, R_gt.transpose(1, 2))
        P_pred = torch.bmm(surface_points, R_pred.transpose(1, 2))

        # ------------------------------------------------------------------
        # Rotation branch
        # Translation is held at t_gt on both sides -> it cancels out.
        # The difference (P_pred − P_gt) = (R_pred − R_gt) * P, which is zero
        # iff R_pred == R_gt, regardless of translation.
        # ------------------------------------------------------------------
        rot_pts_pred = P_pred + t_gt.unsqueeze(1)   # (B, N, 3)
        rot_pts_gt   = P_gt   + t_gt.unsqueeze(1)   # (B, N, 3)
        rot_loss_per_sample = (rot_pts_pred - rot_pts_gt).norm(dim=-1).mean(dim=-1)  # (B,)

        # ------------------------------------------------------------------
        # Lateral (x, y) branch
        # R held at GT; tz held at GT; only (tx, ty) are taken from prediction.
        # Simplifies to ||(tx_pred − tx_gt, ty_pred − ty_gt)||₂ (point-independent).
        # ------------------------------------------------------------------
        t_xy = t_gt.clone()
        t_xy = t_xy.contiguous()
        t_xy[:, :2] = t_pred[:, :2]                  # swap in predicted x, y
        lat_pts_pred = P_gt + t_xy.unsqueeze(1)       # (B, N, 3)
        lat_pts_gt   = P_gt + t_gt.unsqueeze(1)       # (B, N, 3)
        lat_loss_per_sample = (lat_pts_pred - lat_pts_gt).norm(dim=-1).mean(dim=-1)  # (B,)

        # ------------------------------------------------------------------
        # Depth (z) branch
        # R held at GT; (tx, ty) held at GT; only tz taken from prediction.
        # Simplifies to |tz_pred − tz_gt| (point-independent).
        # ------------------------------------------------------------------
        t_z = t_gt.clone()
        t_z = t_z.contiguous()
        t_z[:, 2] = t_pred[:, 2]                     # swap in predicted z
        dep_pts_pred = P_gt + t_z.unsqueeze(1)        # (B, N, 3)
        dep_pts_gt   = P_gt + t_gt.unsqueeze(1)       # (B, N, 3)
        dep_loss_per_sample = (dep_pts_pred - dep_pts_gt).norm(dim=-1).mean(dim=-1)  # (B,)

        total_per_sample = (
            self.lambda_rot * rot_loss_per_sample
            + self.lambda_xy  * lat_loss_per_sample
            + self.lambda_z   * dep_loss_per_sample
        )

        return {
            "loss":       total_per_sample.mean(),
            "rot_branch": rot_loss_per_sample.mean(),
            "xy_branch":  lat_loss_per_sample.mean(),
            "z_branch":   dep_loss_per_sample.mean(),
        }

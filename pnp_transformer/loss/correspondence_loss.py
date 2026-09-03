import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class PatchClassificationLoss(nn.Module):
    """
    Cross-entropy loss for patch classification.

    Given:
    - Predicted logits: (B, P, P+1) or (P, P+1)
    - GT labels: (B, P) with integer values in [0, P] where P = no-match class

    Computes standard cross-entropy loss.
    """
    
    def __init__(
        self,
        temperature: float = 1.0,
        label_smoothing: float = 0.0
    ):
        """
        Initialize patch classification loss.
        
        Args:
            temperature: Temperature for softmax (default: 1.0)
            label_smoothing: Label smoothing factor (default: 0.0)
        """
        super().__init__()
        
        self.temperature = temperature
        self.label_smoothing = label_smoothing
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute cross-entropy loss.
        
        Args:
            logits: Predicted logits (B, P, P+1) - raw scores before softmax
            labels: Ground truth labels (P,) or (B, P) - values in [0, P] where P=no-match
        
        Returns:
            loss: scalar loss value (averaged over all patches and batches)
        """
        device = logits.device
        labels = labels.to(device).long()

        if logits.dim() == 3:
            B, P, num_classes = logits.shape
            logits_flat = logits.view(B * P, num_classes)
            labels_flat = labels.view(B * P)
        elif logits.dim() == 2:
            logits_flat = logits
            labels_flat = labels
        else:
            raise ValueError(f"Unexpected logits shape: {logits.shape}, expected (P, P+1) or (B, P, P+1)")

        # Apply temperature scaling
        scaled_logits_flat = logits_flat / self.temperature

        loss = F.cross_entropy(
            scaled_logits_flat,
            labels_flat,
            label_smoothing=self.label_smoothing,
            reduction='mean',
        )

        """
        # Calculate the inlier-only CE as a metric only (no gradients tracked)
        no_match_class_idx = logits.shape[-1] - 1 # no-match class is at index P
        with torch.no_grad():
            inlier_mask = labels_flat < no_match_class_idx
            if inlier_mask.any():
                inlier_ce = F.cross_entropy(
                    scaled_logits_flat[inlier_mask],
                    labels_flat[inlier_mask],
                    label_smoothing=self.label_smoothing,
                    reduction='mean',
                )
            else:
                # Fallback if a batch contains 100% background/no-match cases
                inlier_ce = torch.tensor(0.0, device=device)

        return loss, inlier_ce
        """

        return loss

class OffsetRegressionLoss(nn.Module):
    """
    Visibility-weighted L1 loss for Co-op offset regression.

    Args:
        eps: Denominator floor to avoid division by zero when all patches
             are classified as no-match (typical during cold-start).
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        pred_offset: torch.Tensor,  # (B, P, 2)
        gt_offset:   torch.Tensor,  # (B, P, 2)
        vis_score:   torch.Tensor,  # (B, P) float in [0, 1]
    ) -> torch.Tensor:
        """
        Returns scalar visibility-weighted mean L1 loss.
        Returns 0 if total visibility weight is negligible.
        """
        gt_offset = gt_offset.to(pred_offset.device)
        vis_score = vis_score.to(pred_offset.device)  # (B, P)

        total_weight = vis_score.sum()
        if total_weight < self.eps:
            return pred_offset.new_tensor(0.0)

        # Per-patch L1 averaged over the 2 offset dims: (B, P)
        per_patch_l1 = F.l1_loss(pred_offset, gt_offset, reduction='none').mean(dim=-1)

        return (vis_score * per_patch_l1).sum() / total_weight.clamp(min=self.eps)
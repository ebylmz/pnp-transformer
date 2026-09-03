"""
PosePipeline: Inference pipeline for 6D pose estimation.
"""

import cv2
from typing import Dict, List, Literal, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pnp_transformer.models.transformer.correspondence_transformer import CorrespondenceTransformer
from pnp_transformer.models.backbone.croco_correspondence import CroCoCorrespondence
from pnp_transformer.models.backbone.dinov3_extractor import DINOv3Extractor
from pnp_transformer.models.transformer.pnp_transformer import PnPTransformer
from pnp_transformer.utils.transforms import assemble_pose_matrix
from pnp_transformer.utils.data_utils import preprocess_rgb, compute_patch_centers
from pnp_transformer.utils.transforms import apply_affine_inverse, sample_depth_at_points_batched, unproject_points_2d_batched


class PosePipeline(nn.Module):
    """
    Full 6D pose estimation pipeline.

    Public methods:
      - find_correspondences()                CT -> 3D backproject
      - calc_expected_pts_3d()                Calculate expected 3D points from patch classification probs and offsets.
      - recover_pose_from_correspondences()   K-normalise -> PnP
      - forward_training()                    unified training path
      - forward()                             inference path
    """

    def __init__(
        self,
        model_config: Dict,
        device: str = "cuda",
        top_k_hypotheses: int = 1,
    ):
        """
        Args:
            model_config: Dict with optional keys:
                'crop_size': crop size for the input image
                'patch_size': patch size for the input image
                'dino': builds DINOv3Extractor
                'corres_transformer': builds CorrespondenceTransformer
                'pnp_transformer': builds PnPTransformer
                'rope': builds RoPE parameters
            device: Default device for buffers and inference.
            top_k_hypotheses: Number of top templates to return in forward().
        """
        super().__init__()

        self._crop_size = model_config.get("crop_size", 224)
        self._patch_size = model_config.get("patch_size", 16)
        self._device = device
        self._top_k_hypotheses = top_k_hypotheses

        # Canonical patch centres (registered buffer tracks device automatically)
        self.register_buffer(
            "_patch_centers_2d",
            compute_patch_centers(self._crop_size, self._patch_size),  # (P, 2)
            persistent=False,
        )

        # ── CroCoV2 estimator (alternative to DINOv3 + CT) ───────────────────
        # When a 'croco' key is present in model_config, CroCoXPose is used as
        # the sole correspondence estimator; dino_extractor and
        # correspondence_transformer are left as None.
        croco_config = model_config.get("croco")
        self.croco_estimator: Optional[CroCoCorrespondence] = (
            self._build_croco(croco_config) if croco_config else None
        )

        # ── DINOv3 + CorrespondenceTransformer ─────────────
        dino_config = model_config.get("dino") if self.croco_estimator is None else None
        self.dino_extractor = self._build_dino(dino_config, device) if dino_config else None

        rope_config = model_config.get("rope")

        ct_config = model_config.get("corres_transformer") if self.croco_estimator is None else None
        self.correspondence_transformer = (
            self._build_ct(ct_config, model_config, rope_config) if ct_config else None
        )

        pnp_config = model_config.get("pnp_transformer")
        self.pnp_transformer = (
            self._build_pnp(pnp_config, model_config, rope_config) if pnp_config else None
        )

    def _build_dino(self, dino_config: dict, device: str) -> DINOv3Extractor:
        extractor = DINOv3Extractor(
            model_name=dino_config.get("model_name", "facebook/dinov3-vitb16-pretrain-lvd1689m"),
            layer_index=dino_config.get("layer_index", None),
            device=device,
        )
        for p in extractor.parameters():
            p.requires_grad = False
        extractor.eval()
        return extractor

    def _build_ct(self, ct_config: dict, model_config: dict, rope_config: dict) -> CorrespondenceTransformer:
        # input_dim is the DINOv3 output dimension; derive it from the DINO config
        # (feature_dim may be set explicitly, or inferred from the extractor after build).
        dino_config = model_config.get("dino", {})
        input_dim = dino_config.get("feature_dim", ct_config.get("input_dim", 1024))
        if self.dino_extractor is not None:
            input_dim = self.dino_extractor.feature_dim
        return CorrespondenceTransformer(
            input_dim=input_dim,
            d_dec=ct_config.get("decoder_dim", 768),
            n_dec_heads=ct_config.get("n_dec_heads", 12),
            num_decoder_layers=ct_config.get("num_decoder_layers", 4),
            ffn_ratio=ct_config.get("ffn_ratio", 4),
            image_size=model_config["crop_size"],
            patch_size=model_config["patch_size"],
            dropout_rate=ct_config.get("dropout_rate", 0.1),
            activation=ct_config.get("activation", "gelu"),
            rope_base=rope_config.get("base", 100.0),
            rope_normalize_coords=rope_config.get("normalize_coords", "separate"),
            rope_shift_coords=rope_config.get("shift_coords", None),
            rope_jitter_coords=rope_config.get("jitter_coords", None),
            rope_rescale_coords=rope_config.get("rescale_coords", 2.0),
        )

    def _build_croco(self, croco_config: dict) -> CroCoCorrespondence:
        """Build a CroCoCorrespondence estimator from the croco section of model_config."""
        checkpoint_path = croco_config.get("checkpoint_path")
        if not checkpoint_path:
            raise ValueError(
                "model_config['croco']['checkpoint_path'] is required to build CroCoXPose."
            )
        # Collect optional architecture overrides (everything except control flags).
        _control_keys = {"checkpoint_path", "freeze_encoder", "freeze_decoder"}
        arch_overrides = {k: v for k, v in croco_config.items() if k not in _control_keys}

        estimator = CroCoCorrespondence.from_pretrained(
            checkpoint_path=checkpoint_path,
            freeze_encoder=croco_config.get("freeze_encoder", True),
            freeze_decoder=croco_config.get("freeze_decoder", False),
            **arch_overrides,
        )
        return estimator

    def _build_pnp(self, pnp_config: dict, model_config: dict, rope_config: dict) -> PnPTransformer:
        grid_size = model_config["crop_size"] // model_config["patch_size"]
        return PnPTransformer(
            d_pnp_enc=pnp_config.get("d_pnp_enc", 1024),
            d_pose_enc=pnp_config.get("d_pose_enc", 512),
            d_pose_dec=pnp_config.get("d_pose_dec", 512),
            n_heads_pnp_enc=pnp_config.get("n_heads_pnp_enc", 16),
            num_encoder_layers=pnp_config.get("num_encoder_layers", 6),
            ffn_ratio=pnp_config.get("ffn_ratio", 4),
            d_latent=pnp_config.get("d_latent", 256),
            dropout=pnp_config.get("dropout", 0.1),
            use_cls_token=pnp_config.get("use_cls_token", True),
            rope_base=rope_config.get("base", 100.0),
            grid_size=grid_size,
            rope_normalize_coords=rope_config.get("normalize_coords", "separate"),
            rope_shift_coords=rope_config.get("shift_coords", None),
            rope_jitter_coords=rope_config.get("jitter_coords", None),
            rope_rescale_coords=rope_config.get("rescale_coords", 2.0),
        )

    def forward(
        self,
        query_rgb: np.ndarray,              # (H, W, 3) uint8
        query_mask: np.ndarray,             # (H, W)
        query_bbox: List[int],              # [x, y, w, h]
        query_K: np.ndarray,                # (3, 3)
        template_enc_feats: torch.Tensor,   # Encoded template features from onboarding (N, P, D)
        template_pos: torch.Tensor,         # (N, P, 2)
        template_depth: torch.Tensor,       # (N, H_full, W_full) metres
        template_M: torch.Tensor,           # (N, 3, 3)
        template_K: torch.Tensor,           # (N, 3, 3)
        template_camera_w2c: torch.Tensor,  # (N, 4, 4)
        return_visualization_data: bool = False,
        pose_solver: Literal["transformer", "ransac"] = "transformer",
    ) -> Dict:
        """
        Inference: match query against N templates, find the best matching template and recover the pose.
        """
        # 1. Preprocess query: crop/resize/pad, then float32 [0,1] + CHW + normalise
        preprocessed = preprocess_rgb(
            rgb=query_rgb, mask=query_mask, bbox=query_bbox, crop_size=self._crop_size
        )

        # numpy uint8 HWC -> float32 [0,1] CHW
        raw_t = torch.from_numpy(preprocessed["cropped_rgb"]).to(self._device, dtype=torch.float32)
        raw_t = raw_t.permute(2, 0, 1).unsqueeze(0).div(255.0)  # (1, 3, H, W)

        # Normalise only for the DINOv3 path; CroCo normalises internally.
        if self.dino_extractor is not None:
            norm_query_t = (raw_t - self.dino_extractor.mean) / self.dino_extractor.std
        else:
            norm_query_t = (raw_t - self.croco_estimator.mean) / self.croco_estimator.std

        query_M_t = torch.from_numpy(preprocessed["affine_M"]).to(self._device, dtype=torch.float32).unsqueeze(0)
        query_K_t = torch.from_numpy(query_K).to(self._device, dtype=torch.float32).unsqueeze(0)

        template_enc_feats = template_enc_feats.to(self._device)

        N = template_enc_feats.shape[0] # Number of templates
        P = self._patch_centers_2d.shape[0] # Number of patches

        with torch.no_grad():
            if self.croco_estimator is not None:
                assert template_pos is not None, (
                    "CroCo inference requires template positional embeddings (template_pos), "
                    "but got None. Re-run onboarding with '--encoder croco'."
                )
                # Encode query once, then decode against each template.
                feat_q, pos_q = self.croco_estimator.encode(norm_query_t)  # (1, P, D_enc)
                feat_q_exp = feat_q.expand(N, -1, -1)  # (N, P, D_enc)
                pos_q_exp = pos_q.expand(N, -1, -1)    # (N, P, 2)

                # NOTE: CroCo expects inputs to be contiguous in memory, so we move them to contiguous
                patch_cls_logits_all, pred_offset_all = self.croco_estimator.decode_and_predict(
                    feat_q_exp.contiguous(), pos_q_exp.contiguous(),
                    template_enc_feats.contiguous(), template_pos.contiguous(),
                )  # (N, P, P+1), (N, P, 2)
            else:
                # 2. Extract query DINO features
                query_enc_feats = self.dino_extractor.extract_features(norm_query_t)  # (1, P, D)

                # 3. Project query once, expand to N, decode against all templates in one pass.
                q_stream = self.correspondence_transformer.prepare_stream(query_enc_feats).expand(N, -1, -1)  # (N, P, d_dec)
                t_stream = self.correspondence_transformer.prepare_stream(template_enc_feats)  # (N, P, d_dec)

                decoded = self.correspondence_transformer.decode(q_stream, t_stream)
                patch_cls_logits_all, pred_offset_all = self.correspondence_transformer.predict(decoded)  # (N, P, P+1), (N, P, 2)

            # 4. Score each template and select the best/closest one
            # NOTE: Get top-k templates (in this work, we only retrieve the best one but can be used for visualization)
            patch_cls_probs_all = torch.softmax(patch_cls_logits_all, dim=-1) # (N, P, P+1)
            top_k_scores, top_k_idxs = self.score_and_select_best_template(
                patch_cls_probs_all=patch_cls_probs_all,
                top_k_hypotheses=self._top_k_hypotheses
            )
            best_idx = top_k_idxs[0].item()
            best_score = top_k_scores[0].item()

            # 5. Compute expected 3D points and visibilities for the selected template
            expected_pts_3d, visibilities = self.calc_expected_pts_3d(
                patch_cls_probs=patch_cls_probs_all[best_idx:best_idx+1],
                pred_offset=pred_offset_all[best_idx:best_idx+1],
                template_depth=template_depth[best_idx:best_idx+1].to(self._device, dtype=pred_offset_all.dtype),
                template_M=template_M[best_idx:best_idx+1].to(self._device, dtype=pred_offset_all.dtype),
                template_K=template_K[best_idx:best_idx+1].to(self._device, dtype=pred_offset_all.dtype),
                pose_solver=pose_solver,
            )

            # 6. Recover pose
            T_rel, _ = self.recover_pose_from_correspondences(
                pts_3d=expected_pts_3d,
                visibilities=visibilities,
                query_M=query_M_t,
                query_K=query_K_t,
                pose_solver=pose_solver,
            )
            T_t_m2c = template_camera_w2c[best_idx:best_idx+1].to(self._device, dtype=T_rel.dtype)
            T_q_m2c = torch.bmm(T_rel, T_t_m2c)

        out = {
            "best_template_idx": best_idx,
            "score":             best_score,
            "pose":              T_q_m2c.squeeze(0).cpu().numpy(),
            "all_scores":        top_k_scores.cpu().numpy().tolist(),
            "all_template_idxs": top_k_idxs.cpu().numpy().tolist(),
        }
        if return_visualization_data:
            out["query_cropped_rgb"]     = preprocessed["cropped_rgb"]
            out["query_pts_2d"]          = self._patch_centers_2d.cpu().numpy()
            out["match_probs"]           = patch_cls_probs_all[best_idx].cpu().numpy()
            out["weighted_template_pts"] = expected_pts_3d.squeeze(0).cpu().numpy()
        return out

    def forward_training(
        self,
        query_rgb: torch.Tensor,                # (B, 3, H, W) float32 in [0, 1], not yet normalised
        query_M: torch.Tensor,                  # (B, 3, 3)
        query_K: torch.Tensor,                  # (B, 3, 3)
        template_rgb: torch.Tensor,             # (B, 3, H, W) float32 in [0, 1], not yet normalised
        template_depth_full: torch.Tensor,      # (B, H, W)
        template_M: torch.Tensor,               # (B, 3, 3)
        template_K: torch.Tensor,               # (B, 3, 3)
        template_camera_w2c: torch.Tensor,      # (B, 4, 4)
        gt_3d: torch.Tensor,                    # (B, P, 3)   GT 3D in template cam
        gt_visibilities: torch.Tensor,          # (B, P)      bool/float
        gt_patch_idx: torch.Tensor,             # (B, P)      GT patch indices
        gt_offset: torch.Tensor,                # (B, P, 2)   GT offset targets
    ) -> Dict[str, torch.Tensor]:
        """
        Stage-agnostic training forward pass.

        Behaviour is driven by which sub-modules were built (i.e. which keys
        were present in model_config):
          CT present  -> normalise -> extract DINO features + run CT
          PnP present, CT absent  -> use gt_3d / gt_visibilities (Stage 1b)
          PnP present, CT present -> use CT output (Stage 2)

        Returns a dict that may contain:
            patch_cls_logits, pred_offset          (when CT present)
            R, t, z_pred, T_rel, predicted_pose,
            pts_3d                                  (when PnP present)
        """
        output_dict: Dict[str, torch.Tensor] = {}

        # Either CroCoXPose (unified encoder+decoder) or DINOv3+CT (two-stage).
        if self.croco_estimator is not None:
            # CroCoV2 path: normalisation is handled internally by CroCoXPose.
            patch_cls_logits, pred_offset = self.croco_estimator(
                query_rgb, template_rgb
            )

            P = patch_cls_logits.shape[-1] - 1  # number of template patches
            patch_cls_probs = torch.softmax(patch_cls_logits, dim=-1)  # (B, P, P+1)
            vis_score = 1.0 - patch_cls_probs[..., P]                  # (B, P) ∈ [0, 1]

            # Store encoder features for the PnP find_correspondences call below.
            query_dino = None
            template_dino = None

        elif self.correspondence_transformer is not None:
            # DINOv3 + CT path.
            # Normalise [0, 1] CHW tensors with model-specific mean/std.
            norm_query = (query_rgb - self.dino_extractor.mean) / self.dino_extractor.std
            norm_template = (template_rgb - self.dino_extractor.mean) / self.dino_extractor.std

            # Use no_grad when DINO is frozen; let gradients flow when trainable.
            # TODO: use a class attribute to control this instead of checking parameters every time
            dino_trainable = any(p.requires_grad for p in self.dino_extractor.parameters())
            _ctx = torch.enable_grad() if dino_trainable else torch.no_grad()
            with _ctx:
                query_dino = self.dino_extractor.extract_features(norm_query)
                template_dino = self.dino_extractor.extract_features(norm_template)

            patch_cls_logits, pred_offset = self.correspondence_transformer(
                query_enc_feats=query_dino,
                template_enc_feats=template_dino,
            )
        else:
            patch_cls_logits = None

        if patch_cls_logits is not None:
            P = patch_cls_logits.shape[-1] - 1  # number of template patches
            patch_cls_probs = torch.softmax(patch_cls_logits, dim=-1)  # (B, P, P+1)
            vis_score = 1.0 - patch_cls_probs[..., P]             # (B, P)  ∈ [0, 1]

            output_dict["patch_cls_logits"] = patch_cls_logits
            output_dict["pred_offset"] = pred_offset
            output_dict["vis_score"] = vis_score

        # PnP Transformer
        if self.pnp_transformer is not None:
            if self.correspondence_transformer is None and self.croco_estimator is None:
                # Stage 1b: PnP pre-training with GT correspondences
                expected_pts_3d, visibilities = gt_3d, gt_visibilities.to(dtype=gt_3d.dtype)
            else:
                # Stage 2: derive 3D correspondences from the active estimator.
                expected_pts_3d, visibilities = self.calc_expected_pts_3d(
                    patch_cls_probs=patch_cls_probs,
                    pred_offset=pred_offset,
                    template_depth=template_depth_full,
                    template_M=template_M,
                    template_K=template_K,
                    pose_solver="transformer"
                )

            T_rel, z_pred = self.recover_pose_from_correspondences(
                pts_3d=expected_pts_3d,
                visibilities=visibilities,
                query_M=query_M,
                query_K=query_K,
            )
            predicted_pose = torch.bmm(
                T_rel, template_camera_w2c.to(dtype=T_rel.dtype)
            )
            output_dict.update({
                "R":              T_rel[:, :3, :3],
                "t":              T_rel[:, :3,  3],
                "z_pred":         z_pred,
                "T_rel":          T_rel,
                "predicted_pose": predicted_pose,
            })

        return output_dict


    def score_and_select_best_template(self, patch_cls_probs_all: torch.Tensor, top_k_hypotheses: int):
        """
        Score each template and select top_k_hypotheses best templates.
        
        Args:
            patch_cls_probs_all: (N, P, P+1) patch class probabilities
            top_k_hypotheses: Number of top hypotheses to select
            
        Returns:
            top_k_scores: (top_k_hypotheses,) top k template scores
            top_k_idxs:   (top_k_hypotheses,) top k template indices
        """
        P = patch_cls_probs_all.shape[-2] # No-match class (number of patches)
        # Get the max probability and class index for each patch
        max_probs_all, pred_classes_all = patch_cls_probs_all.max(dim=-1) # (N, P)
        # Sum all predicted class probabilities for each template (excluding no-match class)
        match_mask_all = (pred_classes_all < P).float() # (N, P)
        template_scores = (max_probs_all * match_mask_all).sum(dim=-1) # (N,)

        top_k_scores, top_k_idxs = torch.topk(template_scores, k=top_k_hypotheses, largest=True)
        
        return top_k_scores, top_k_idxs


    def find_correspondences(
        self,
        template_depth: torch.Tensor,              # (B, H, W) full-res depth metres
        template_M: torch.Tensor,                  # (B, 3, 3) affine full -> crop
        template_K: torch.Tensor,                  # (B, 3, 3) template intrinsics
        query_enc_feats: Optional[torch.Tensor] = None,    # (B, P, D) — DINOv3+CT path
        template_enc_feats: Optional[torch.Tensor] = None, # (B, P, D) — DINOv3+CT path
        query_rgb: Optional[torch.Tensor] = None,          # (B, 3, H, W) — CroCo path
        template_rgb: Optional[torch.Tensor] = None,       # (B, 3, H, W) — CroCo path
    ) -> Dict[str, torch.Tensor]:
        """
        Run the active correspondence estimator and backproject matched points to 3D.

        Accepts either pre-extracted feature tensors (DINOv3+CT path) or raw RGB
        tensors (CroCo path).  Exactly one pair must be provided.

        Returns dict with:
            patch_cls_logits  (B, P, P+1)   raw logits
            pred_offset       (B, P, 2)     offset predictions
            expected_pts_3d  (B, P, 3)     expected 3D in template cam frame
            visibilities      (B, P)        confidence weights in [0, 1]
        """
        if self.croco_estimator is not None:
            assert query_rgb is not None and template_rgb is not None, (
                "CroCo path requires query_rgb and template_rgb."
            )
            patch_cls_logits, pred_offset = self.croco_estimator(query_rgb, template_rgb)
        else:
            assert query_enc_feats is not None and template_enc_feats is not None, (
                "DINOv3+CT path requires query_enc_feats and template_enc_feats."
            )
            patch_cls_logits, pred_offset = self.correspondence_transformer(
                query_enc_feats=query_enc_feats,
                template_enc_feats=template_enc_feats,
            )   # (B, P, P+1), (B, P, 2)

        patch_cls_probs = torch.softmax(patch_cls_logits, dim=-1)  # (B, P, P+1)

        expected_pts_3d, visibilities = self.calc_expected_pts_3d(
            patch_cls_probs=patch_cls_probs,
            pred_offset=pred_offset,
            template_depth=template_depth,
            template_M=template_M,
            template_K=template_K,
        )

        return {
            "patch_cls_logits": patch_cls_logits,
            "pred_offset": pred_offset,
            "expected_pts_3d": expected_pts_3d,
            "visibilities": visibilities,
        }


    def calc_expected_pts_3d(
        self,
        patch_cls_probs: torch.Tensor,          # (B, P, P+1)
        pred_offset: torch.Tensor,               # (B, P, 2)
        template_depth: torch.Tensor,            # (B, H_full, W_full)
        template_M: torch.Tensor,                # (B, 3, 3)
        template_K: torch.Tensor,                # (B, 3, 3)
        pose_solver: Literal["transformer", "ransac"] = "transformer",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate the expected 3D template points and visibilities
        from predicted patch matches and offsets.

        Args:
            patch_cls_probs: (B, P, P+1) softmax class probs
            pred_offset: (B, P, 2) offset in pixels from patch center
            template_depth: (B, H_full, W_full) depth in metres
            template_M: (B, 3, 3) affine crop -> full template coords
            template_K: (B, 3, 3) template intrinsics

        Returns:
            (B, P, 3) expected 3D points in template camera frame
            (B, P) visibilities
        """
        P = self._patch_centers_2d.shape[0] # Number of patches also the value for no-match class
        pred_patch_idx = patch_cls_probs.argmax(dim=-1)     # (B, P)
        is_matched = (pred_patch_idx < P)                   # (B, P) bool

        # Refined 2D in template crop space
        safe_idx = pred_patch_idx.clamp(max=P - 1)
        matched_centers = self._patch_centers_2d[safe_idx]  # (B, P, 2)
        refined_2d_crop = matched_centers + pred_offset * self._patch_size  # (B, P, 2)

        # Crop -> full template image coords
        template_M_dev = template_M.to(device=self._device, dtype=refined_2d_crop.dtype)
        refined_2d_full = apply_affine_inverse(refined_2d_crop, template_M_dev)   # (B, P, 2)

        # Depth sampling
        template_depth_dev = template_depth.to(device=self._device, dtype=refined_2d_crop.dtype)
        sampled_depth = sample_depth_at_points_batched(
            template_depth_dev, refined_2d_full, mode='bilinear'
        )  # (B, P)

        # Backproject to 3D in template camera frame
        template_K_dev = template_K.to(device=self._device, dtype=refined_2d_crop.dtype)
        expected_pts_3d = unproject_points_2d_batched(
            refined_2d_full, sampled_depth, template_K_dev
        )  # (B, P, 3)
        
        # Set visibility as match probability (which is 1 - no_match prob)
        visibilities = 1.0 - patch_cls_probs[:, :, -1]
           
        return expected_pts_3d, visibilities


    def recover_pose_from_correspondences(
        self,
        pts_3d: torch.Tensor,        # (B, P, 3) 3D pts in template cam frame
        visibilities: torch.Tensor,  # (B, P)
        query_M: torch.Tensor,       # (B, 3, 3) affine full -> crop
        query_K: torch.Tensor,       # (B, 3, 3) query camera intrinsics
        pose_solver: Literal["transformer", "ransac"] = "transformer",
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute 2D query patch centres in full-image space (shared pre-processing),
        then recover the relative pose using the requested solver.

        Args:
            pts_3d:      (B, P, 3) 3D pts in template cam frame.
            visibilities:(B, P)    confidence weights in [0, 1].
            query_M:     (B, 3, 3) affine crop -> full image.
            query_K:     (B, 3, 3) query camera intrinsics.
            pose_solver: 'transformer' (default) or 'ransac' (OpenCV RANSAC w/ EPnP).

        Returns:
            T_rel  (B, 4, 4) — template cam -> query cam rigid transform.
            z_pred (B, D) or None — PnP latent (transformer only; None for ransac).
        """
        # Apply the inverse affine transform to turn the crop image coordinates to the full image coordinates
        B = pts_3d.shape[0]
        patch_centers_crop = self._patch_centers_2d.unsqueeze(0).expand(B, -1, -1)
        pts_2d = apply_affine_inverse(patch_centers_crop, query_M.to(device=self._device))  # (B, P, 2)

        if pose_solver == "transformer":
            R_pred, t_pred, z_pred = self.pnp_transformer(
                pts_2d=pts_2d,
                pts_3d=pts_3d,
                visibilities=visibilities,
                query_K=query_K,
            )
            return assemble_pose_matrix(R_pred, t_pred), z_pred

        else:  # "ransac"
            T_rel = self._solve_pnp_ransac(
                pts_2d=pts_2d,
                pts_3d=pts_3d,
                visibilities=visibilities,
                query_K=query_K,
                reprojection_error=2.0,
                max_iterations=1000,
                valid_threshold=0.6
            )
            return T_rel, None

    def _solve_pnp_ransac(
        self,
        pts_2d: torch.Tensor,        # (1, P, 2) full-image 2D coords
        pts_3d: torch.Tensor,        # (1, P, 3) 3D pts in template cam frame
        visibilities: torch.Tensor,  # (1, P)
        query_K: torch.Tensor,       # (1, 3, 3)
        reprojection_error: float = 8.0,
        max_iterations: int = 1000,
        min_inliers: int = 4,
        valid_threshold: float = 0.3,
    ) -> torch.Tensor:               # (1, 4, 4)
        """
        OpenCV RANSAC-PnP solver with EPnP method (inference-only).

        Filters to matched patches (visibilities > valid_threshold), then calls
        cv2.solvePnPRansac.  On failure (fewer than min_inliers inliers or
        no solution), returns the identity transform and prints a warning.

        Args:
            pts_2d:            (1, P, 2) full-image pixel coordinates of query patches.
            pts_3d:            (1, P, 3) corresponding 3D points in template cam space.
            visibilities:      (1, P)    confidence scores; only vis > valid_threshold pts are used.
            query_K:           (1, 3, 3) query camera intrinsics.
            reprojection_error: RANSAC reprojection error threshold in pixels.
            max_iterations:    RANSAC maximum iteration count.
            min_inliers:       Minimum inliers required for a valid solution.
            valid_threshold:   Minimum visibility threshold to consider a patch as valid.

        Returns:
            (1, 4, 4) rigid transform: template cam -> query cam.
        """
        dtype = pts_3d.dtype
        device = pts_3d.device

        # Work on the first (and only) batch element.
        vis = visibilities[0].cpu().numpy()          # (P,)
        p2d = pts_2d[0].cpu().numpy().astype(np.float64)   # (P, 2)
        p3d = pts_3d[0].cpu().numpy().astype(np.float64)   # (P, 3)
        K_np = query_K[0].cpu().numpy().astype(np.float64)  # (3, 3)

        # Keep only matched patches.
        valid = vis > valid_threshold
        p2d_v = p2d[valid]   # (M, 2)
        p3d_v = p3d[valid]   # (M, 3)

        # Identity fallback.
        identity = torch.eye(4, dtype=dtype, device=device).unsqueeze(0)  # (1, 4, 4)

        if p2d_v.shape[0] < min_inliers:
            print(
                f"[PosePipeline] Classical PnP: only {p2d_v.shape[0]} matched points "
                f"(need >= {min_inliers}). Returning identity."
            )
            return identity

        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=p3d_v[:, None, :],  # (M, 1, 3)
            imagePoints=p2d_v[:, None, :],   # (M, 1, 2)
            cameraMatrix=K_np,
            distCoeffs=dist_coeffs,
            iterationsCount=max_iterations,
            reprojectionError=reprojection_error,
            # flags=cv2.SOLVEPNP_EPNP,
        )

        n_inliers = len(inliers) if (inliers is not None) else 0
        if not success or n_inliers < min_inliers:
            print(
                f"[PosePipeline] Classical PnP RANSAC failed "
                f"(success={success}, inliers={n_inliers}/{p2d_v.shape[0]}). "
                f"Returning identity."
            )
            return identity

        # Convert Rodrigues rotation vector to 3x3 rotation matrix.
        R_np, _ = cv2.Rodrigues(rvec)   # (3, 3)
        t_np = tvec.squeeze(-1)       # (3,)

        T_np = np.eye(4, dtype=np.float64)
        T_np[:3, :3] = R_np
        T_np[:3,  3] = t_np
        T_rel = torch.from_numpy(T_np).to(dtype=dtype, device=device).unsqueeze(0) # (1, 4, 4)

        return T_rel

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str,
        device: str = "cuda",
    ) -> "PosePipeline":
        """
        Load a pretrained PosePipeline from either:

        - A standalone .pt inference bundle (produced by ``scripts/convert_checkpoint.py``):
          contains ``model_config``, ``state_dict`` (no ``model.`` prefix), and
          ``pnp_transformer_version``.
        - A PyTorch Lightning .ckpt file (e.g. for direct inference from a training
          checkpoint): contains ``hyper_parameters`` and a ``state_dict`` with
          ``model.*`` prefixed keys.

        The format is auto-detected from the bundle keys.

        Args:
            checkpoint_path: Path to a .pt bundle or a Lightning .ckpt file.
            device: Device to load the model on.

        Returns:
            PosePipeline model in eval mode on the requested device.
        """
        raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        # .pt inference
        if "pnp_transformer_version" in raw:
            model_config = raw["model_config"]
            state_dict   = raw["state_dict"]
            print(
                f"[PosePipeline] Loading from .pt bundle "
                f"(version={raw['pnp_transformer_version']!r}): {checkpoint_path}"
            )

        # Lightning .ckpt
        elif "hyper_parameters" in raw:
            print(f"[PosePipeline] Loading from Lightning .ckpt: {checkpoint_path}")
            hparams      = raw.get("hyper_parameters", {})
            model_config = hparams.get("model_config", {})
            state_dict   = {
                k[len("model."):]: v
                for k, v in raw["state_dict"].items()
                if k.startswith("model.")
            }

        else:
            raise ValueError(
                f"Unrecognised file format: '{checkpoint_path}'. "
                "Expected a .pt bundle (with 'pnp_transformer_version') "
                "or a Lightning .ckpt (with 'hyper_parameters')."
            )

        instance = cls(model_config=model_config, device=device)
        missing, unexpected = instance.load_state_dict(state_dict, strict=False)
        if missing:
            print(
                f"[PosePipeline.from_pretrained] {len(missing)} missing keys "
                f"(e.g. {missing[0]!r}). Use strict=True to raise."
            )
        return instance.to(device).eval()


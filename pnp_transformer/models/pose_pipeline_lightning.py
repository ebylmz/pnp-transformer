"""
PosePipelineLightning: PyTorch Lightning wrapper for PosePipeline training.

Owns the training orchestration layer:
  - Instantiates and wraps PosePipeline (self.model) with stage-aware module enable/freeze logic.
  - Computes losses.
  - Configures optimizer and LR schedule.

All model logic (feature extraction, correspondence finding, pose recovery)
lives in PosePipeline. This module only calls self.model.forward_training().
"""

from typing import Dict, Optional, List
import math

import torch
import pytorch_lightning as pl

from pnp_transformer.models.pose_pipeline import PosePipeline
from pnp_transformer.loss.correspondence_loss import PatchClassificationLoss, OffsetRegressionLoss
from pnp_transformer.loss.pose_loss import JEPAPoseLoss, DisentangledPointMatchingLoss
from pnp_transformer.utils.transforms import invert_transform_matrix


# Stage configuration for module enable/freeze flags.
STAGE_CONFIGS = {
    "1a": {
        # Stage 1a: train CT (or CroCo decoder+heads) with patch classification + offset regression
        "ct_enabled":            True,
        "ct_freeze":             False,
        "pnp_enabled":           False,
        "pnp_freeze":            True,   # not instantiated; kept for clarity
        "pnp_pretrain_mode":     False,  # irrelevant for 1a
        "croco_encoder_freeze":  True,   # freeze encoder; train decoder + heads
        "croco_decoder_freeze":  False,
    },
    "1b": {
        # Stage 1b: train PnP only with ground-truth 3D correspondences
        "ct_enabled":            False,  # not loaded into memory
        "ct_freeze":             True,   # not instantiated; kept for clarity
        "pnp_enabled":           True,
        "pnp_freeze":            False,
        "pnp_pretrain_mode":     True,   # use GT correspondences from batch
        "croco_encoder_freeze":  True,
        "croco_decoder_freeze":  True,   # CroCo not active in 1b; frozen by default
    },
    "2": {
        # Stage 2: train PnP with predicted correspondences from frozen CT / CroCo
        "ct_enabled":            True,
        "ct_freeze":             False,   # CT is frozen, inference-only
        "pnp_enabled":           True,
        "pnp_freeze":            False,
        "pnp_pretrain_mode":     False,  # use CT/CroCo output
        "croco_encoder_freeze":  True,
        "croco_decoder_freeze":  True, # set this to false to fine tune the croco decoder in stage 2
    },
}


class PosePipelineLightning(pl.LightningModule):
    """
    PosePipelineLightning: PyTorch Lightning training wrapper.

    Wraps PosePipeline (self.model) and handles training/validation/test steps,
    loss computation, logging, optimizer, and checkpoint utilities.
    """

    def __init__(
        self,
        stage: str,
        model_config: Dict,
        loss_config: Dict,
        optimizer_config: Dict,
        training_config: Optional[Dict] = None,
    ):
        """
        Args:
            stage:           Stage of the training (1a, 1b, or 2).
            model_config:    Configuration for pose estimation components.
            loss_config:     Configuration for classification and pose losses.
            optimizer_config: Configuration for the optimizer and scheduler.
            training_config: Configuration for tracking model training details.
        """
        super().__init__()

        # Store hyperparameters for reproducibility and checkpointing (saved in checkpoint['hyper_parameters'])
        self.save_hyperparameters()

        # Allow resuming from checkpoints that lack newer modules.
        # Missing keys are silently initialized from scratch.
        self.strict_loading = False

        if "crop_size" not in model_config or "patch_size" not in model_config:
            raise ValueError(
                "model_config must define 'crop_size' and 'patch_size'."
            )

        training_config = training_config or {}
        if stage not in STAGE_CONFIGS:
            raise ValueError(
                f"training_config['stage'] must be one of {list(STAGE_CONFIGS.keys())}, got {stage!r}. "
                f"Pass --stage {{1a,1b,2}} on the command line."
            )

        self._stage = stage
        _scfg = STAGE_CONFIGS[stage]

        self.ct_enabled = _scfg["ct_enabled"]
        self.pnp_enabled = _scfg["pnp_enabled"]
        self.pnp_pretrain_mode = _scfg["pnp_pretrain_mode"]

        self._patch_size = model_config["patch_size"]

        # Build PosePipeline with a stage-filtered model_config
        # Only include sub-module configs for modules that are active this stage.
        estimator = model_config.get("correspondence_estimator", "dino_ct")
        model_config_filtered = {
            "crop_size": model_config["crop_size"],
            "patch_size": model_config["patch_size"],
            "rope": model_config.get("rope", {}),
        }
        if self.ct_enabled:
            if estimator == "croco":
                model_config_filtered["croco"] = model_config.get("croco", {})
            else:
                model_config_filtered["dino"] = model_config.get("dino", {})
                model_config_filtered["corres_transformer"] = model_config.get("corres_transformer", {})
        if self.pnp_enabled:
            model_config_filtered["pnp_transformer"] = model_config.get("pnp_transformer", {})

        self.model = PosePipeline(model_config_filtered, device="cuda")

        # Apply stage freeze flags
        if _scfg["ct_freeze"] and self.model.correspondence_transformer is not None:
            for param in self.model.correspondence_transformer.parameters():
                param.requires_grad = False
            self.model.correspondence_transformer.eval()

        if _scfg["pnp_freeze"] and self.model.pnp_transformer is not None:
            for param in self.model.pnp_transformer.parameters():
                param.requires_grad = False
            self.model.pnp_transformer.eval()

        # DINOv3 trainability: opt-in via dino.trainable=true in training.yaml.
        dino_config = model_config.get("dino", {})
        dino_trainable = bool(dino_config.get("trainable", False))
        if self.model.dino_extractor is not None and dino_trainable:
            for param in self.model.dino_extractor.parameters():
                param.requires_grad = True
            self.model.dino_extractor.train()
            print("[PosePipelineLightning] DINOv3 set to TRAINABLE.")
        elif self.model.dino_extractor is not None and not dino_trainable:
            for param in self.model.dino_extractor.parameters():
                param.requires_grad = False
            self.model.dino_extractor.eval()
            print(
                f"[PosePipelineLightning] DINOv3 remains frozen."
            )

        # CroCoXPose freeze: encoder/decoder independently configurable.
        croco_config = model_config.get("croco", {})
        if self.model.croco_estimator is not None:
            # Stage default: honour the stage config for encoder
            if _scfg["croco_encoder_freeze"]:
                # Re-apply in case YAML had freeze_encoder=false
                self.model.croco_estimator.freeze_encoder()
            # YAML override: freeze_encoder: false allows the stage to unfreeze
            elif not croco_config.get("freeze_encoder", True):
                self.model.croco_estimator.unfreeze_encoder()

            if _scfg["croco_decoder_freeze"]:
                self.model.croco_estimator.freeze_decoder()
            elif not croco_config.get("freeze_decoder", False):
                self.model.croco_estimator.unfreeze_decoder()

            print(
                f"[PosePipelineLightning] CroCoCorrespondence — "
                f"encoder_freeze={_scfg['croco_encoder_freeze']}, "
                f"decoder_freeze={_scfg['croco_decoder_freeze']}"
            )

        # Loss modules
        self.cls_loss_weight    = float(loss_config.get("cls_loss_weight", 1.0))   if self.ct_enabled  else 0.0
        self.offset_loss_weight = float(loss_config.get("offset_loss_weight", 2.0)) if self.ct_enabled  else 0.0
        self.jepa_loss_weight   = float(loss_config.get("jepa_loss_weight", 1.0))   if self.pnp_enabled else 0.0
        self.dpm_loss_weight    = float(loss_config.get("dpm_loss_weight", 1.0))    if self.pnp_enabled else 0.0

        self.classification_criterion = (
            PatchClassificationLoss(temperature=loss_config.get("temperature", 1.0))
            if self.cls_loss_weight > 0.0 else None
        )
        self.offset_criterion = (
            OffsetRegressionLoss()
            if self.offset_loss_weight > 0.0 else None
        )

        self.pnp_loss = (
            JEPAPoseLoss(
                lambda_latent=loss_config.get("jepa_lambda_latent", 1.0),
                lambda_rot=loss_config.get("jepa_lambda_rot", 1.0),
                lambda_trans=loss_config.get("jepa_lambda_trans", 1.0),
            ) if self.jepa_loss_weight > 0.0 else None
        )

        self.dpm_criterion = (
            DisentangledPointMatchingLoss(
                lambda_rot=loss_config.get("dpm_lambda_rot", 1.0),
                lambda_xy=loss_config.get("dpm_lambda_xy", 1.0),
                lambda_z=loss_config.get("dpm_lambda_z", 1.0),
            ) if self.dpm_loss_weight > 0.0 else None
        )

        self._optimizer_config = optimizer_config

    def forward(
        self,
        query_rgb: torch.Tensor,
        query_M: torch.Tensor,
        query_K: torch.Tensor,
        template_rgb: torch.Tensor,
        template_depth_full: torch.Tensor,
        template_M: torch.Tensor,
        template_K: torch.Tensor,
        template_camera_w2c: torch.Tensor,
        gt_3d: torch.Tensor,
        gt_visibilities: torch.Tensor,
        gt_patch_idx: torch.Tensor,
        gt_offset: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Delegate training forward to PosePipeline.forward_training()."""
        return self.model.forward_training(
            query_rgb=query_rgb,
            query_M=query_M,
            query_K=query_K,
            template_rgb=template_rgb,
            template_depth_full=template_depth_full,
            template_M=template_M,
            template_K=template_K,
            template_camera_w2c=template_camera_w2c,
            gt_3d=gt_3d,
            gt_visibilities=gt_visibilities,
            gt_patch_idx=gt_patch_idx,
            gt_offset=gt_offset,
        )

    def _shared_step(self, batch: Dict[str, torch.Tensor], prefix: str) -> Dict:
        out = self(
            query_rgb=batch["query_rgb"],
            query_M=batch["query_M"],
            query_K=batch["query_K"],
            template_rgb=batch["template_rgb"],
            template_depth_full=batch["template_depth_full"],
            template_M=batch["template_M"],
            template_K=batch["template_K"],
            template_camera_w2c=batch["template_camera_w2c"],
            gt_3d=batch["gt_3d_pts_in_template"],
            gt_visibilities=batch["vis_mask"],
            gt_patch_idx=batch["gt_patch_idx"],
            gt_offset=batch["gt_offset"],
        )

        total_loss = 0.0
        metrics    = {}

        if self.ct_enabled:
            # Patch classification loss (cross-entropy against GT patch labels)
            if self.classification_criterion is not None:
                cls_loss = self.classification_criterion(
                    logits=out["patch_cls_logits"],
                    labels=batch["gt_patch_idx"],
                )
                total_loss += self.cls_loss_weight * cls_loss
                metrics[f"{prefix}/cls_loss"] = cls_loss

            # Offset regression loss (visibility-weighted L1).
            if self.offset_criterion is not None:
                offset_loss = self.offset_criterion(
                    pred_offset=out["pred_offset"],
                    gt_offset=batch["gt_offset"],
                    vis_score=out["vis_score"],
                )
                total_loss += self.offset_loss_weight * offset_loss
                metrics[f"{prefix}/offset_loss"] = offset_loss

        if self.pnp_enabled:
            if self.pnp_loss is not None:
                # T_rel_gt: template cam -> query cam (what PnPTransformer actually predicts).
                # This is different from batch["gt_pose"] which is the absolute M2C pose.
                T_t_m2c_inv = invert_transform_matrix(batch["template_camera_w2c"])
                T_rel_gt = torch.bmm(
                    batch["gt_pose"].to(dtype=T_t_m2c_inv.dtype), T_t_m2c_inv
                )  # (B, 4, 4)

                # Encode GT relative pose to shared latent, then decode both paths through
                # the shared PoseDecoder to get supervised (R, t) for each path.
                z_gt = self.model.pnp_transformer.encode_pose(T_rel_gt) if self.model.pnp_transformer.has_pose_encoder() else None

                jepa_dict = self.pnp_loss(
                    z_pnp=out["z_pred"],
                    z_pose=z_gt,
                    R_pred=out["R"],
                    t_pred=out["t"],
                    gt_pose=T_rel_gt,
                )

                total_loss += self.jepa_loss_weight * jepa_dict["loss"]
                metrics[f"{prefix}/jepa_loss"]        = jepa_dict["loss"]
                metrics[f"{prefix}/latent_loss"]      = jepa_dict["latent_loss"]
                metrics[f"{prefix}/rot_loss"]         = jepa_dict["rot_loss"]
                metrics[f"{prefix}/trans_loss"]       = jepa_dict["trans_loss"]

            if self.dpm_criterion is not None:
                dpm_dict = self.dpm_criterion(
                    predicted_pose=out["predicted_pose"],
                    gt_pose=batch["gt_pose"],
                    surface_points=batch["surface_points"],
                )
                total_loss += self.dpm_loss_weight * dpm_dict["loss"]
                metrics[f"{prefix}/dpm_loss"]     = dpm_dict["loss"]
                metrics[f"{prefix}/dpm_rot_loss"] = dpm_dict["rot_branch"]
                metrics[f"{prefix}/dpm_xy_loss"]  = dpm_dict["xy_branch"]
                metrics[f"{prefix}/dpm_z_loss"]   = dpm_dict["z_branch"]

        metrics[f"{prefix}/total_loss"] = total_loss
        return {"loss": total_loss, "metrics": metrics}

    def _log_results(self, result, is_train, batch_size):
        # Metrics to be shown on progress bar
        pbar_metrics = ["total_loss", "cls_loss", "offset_loss", "jepa_loss", "rot_loss", "trans_loss", "dpm_loss"]

        for key, value in result["metrics"].items():
            show_in_pbar = key.split("/")[-1] in pbar_metrics
            
            self.log(
                key, 
                value, 
                on_step=is_train,           # Log every step only during training
                on_epoch=not is_train,      # Log the epoch average only on val/test
                prog_bar=show_in_pbar, 
                batch_size=batch_size,
            )

    def training_step(self, batch, batch_idx):
        result = self._shared_step(batch, "train")
        self._log_results(result, True, batch["query_rgb"].shape[0])
        return result["loss"]

    def validation_step(self, batch, batch_idx):
        result = self._shared_step(batch, "val")
        self._log_results(result, False, batch["query_rgb"].shape[0])
        return result["loss"]

    def test_step(self, batch, batch_idx):
        result = self._shared_step(batch, "test")
        self._log_results(result, False, batch["query_rgb"].shape[0])
        return result["loss"]

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Persist the current training stage so on_load_checkpoint can detect cross-stage resumes."""
        checkpoint["training_stage"] = self._stage

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Clear optimizer / scheduler state when resuming from a different training stage.

        Within-stage resume (same stage string): optimizer moments are preserved so
        training continues seamlessly.

        Cross-stage resume (different stage string): optimizer and LR-scheduler states
        are dropped unconditionally, and global_step is reset to 0.  Model weights
        are still restored correctly by Lightning's normal checkpoint loading.
        """
        
        saved_stage = checkpoint.get("training_stage", None)
        if saved_stage != self._stage:
            print(
                f"[PosePipelineLightning] Stage changed ({saved_stage!r} -> {self._stage!r}). "
                f"Dropping optimizer and scheduler states, resetting global_step."
            )
            checkpoint.pop("optimizer_states", None)
            checkpoint.pop("lr_schedulers", None)
            checkpoint["global_step"] = 0

    def load_stage_weights(
        self,
        ct_checkpoint_path: Optional[str] = None,
        pnp_checkpoint_path: Optional[str] = None,
        croco_checkpoint_path: Optional[str] = None,
    ) -> None:
        """Load submodule weights from prior-stage checkpoints.

        Intended for Stage 2 initialisation: load CT (or CroCo) weights from
        the Stage 1a checkpoint and PnP weights from the Stage 1b checkpoint
        *before* calling trainer.fit, so the optimizer starts fresh with the
        bootstrapped weights.

        Args:
            ct_checkpoint_path:    Path to a Lightning .ckpt produced by Stage 1a
                                   (DINOv3 + CT pipeline).  If None and CT is
                                   enabled, the CT module starts from its random
                                   initialisation.
            pnp_checkpoint_path:   Path to a Lightning .ckpt produced by Stage 1b.
                                   If None and PnP is enabled, the PnP module
                                   starts from its random initialisation.
            croco_checkpoint_path: Path to a Lightning .ckpt produced by a prior
                                   Stage 1a run with the CroCo pipeline.
                                   If None and croco_estimator is enabled, it
                                   keeps the pretrained CroCo backbone weights
                                   that were already loaded during __init__.
        """
        def _load(submodule: torch.nn.Module, ckpt_path: str, prefixes: List[str]) -> None:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            full_sd = ckpt["state_dict"]
            # Filter to keys belonging to this submodule and strip the prefix
            sub_sd = {}
            for prefix in prefixes:
                sub_sd = {
                    k[len(prefix):]: v
                    for k, v in full_sd.items()
                    if k.startswith(prefix)
                }
                if sub_sd:
                    break
            if not sub_sd:
                raise RuntimeError(
                    f"[PosePipelineLightning] No keys with prefix '{prefix}' found in {ckpt_path}. "
                    f"Make sure the checkpoint was saved by the correct stage."
                )
            submodule.load_state_dict(sub_sd, strict=True)
            print(f"[PosePipelineLightning] Loaded weights from: {ckpt_path} ({len(sub_sd)} keys)")

        if ct_checkpoint_path is not None:
            if self.model.correspondence_transformer is None:
                raise RuntimeError("CT is not enabled for this stage.")
            _load(
                self.model.correspondence_transformer,
                ct_checkpoint_path,
                prefixes=["model.correspondence_transformer.", "correspondence_transformer."],
            )

        if pnp_checkpoint_path is not None:
            if self.model.pnp_transformer is None:
                raise RuntimeError("PnP is not enabled for this stage.")
            _load(
                self.model.pnp_transformer,
                pnp_checkpoint_path,
                prefixes=["model.pnp_transformer.", "pnp_transformer."],
            )

        if croco_checkpoint_path is not None:
            if self.model.croco_estimator is None:
                raise RuntimeError("CroCoCorrespondence estimator is not enabled for this stage.")
            _load(
                self.model.croco_estimator,
                croco_checkpoint_path,
                prefixes=["model.croco_estimator.", "croco_estimator."],
            )


    def configure_optimizers(self):
        """
        Configure optimizer and learning-rate scheduler.

        Scheduler is **step-based** (stepped after every optimizer step via
        ``interval: step``), which is essential for large datasets like MegaPose
        where a single epoch can take 20 + hours.

        Schedule: linear warmup for ``warmup_steps`` steps, then cosine decay
        from peak ``lr`` down to ``min_lr`` over ``total_steps`` steps.

        A single param group is always sufficient because CT and PnP are never
        trained simultaneously. Freeze decisions are made unconditionally in
        ``__init__`` via STAGE_CONFIGS, so we simply collect every parameter
        that still has ``requires_grad=True``.
        """
        opt_config = self._optimizer_config
        base_lr = opt_config["lr"]

        # Collect all trainable parameters in one pass.
        # Frozen submodules have requires_grad=False (set in __init__), so they
        # are automatically excluded here without any stage-specific branching.
        trainable = [p for p in self.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError(
                f"No trainable parameters found for stage '{self._stage}'."
            )

        param_groups = [{"params": trainable, "lr": base_lr}]

        # Optimizer
        opt_type = opt_config.get("type", "adamw").lower()
        if opt_type == "adam":
            optimizer = torch.optim.Adam(
                param_groups,
                lr=base_lr,
                weight_decay=opt_config.get("weight_decay", 0.0),
            )
        elif opt_type == "adamw":
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=base_lr,
                weight_decay=opt_config.get("weight_decay", 0.01),
            )
        elif opt_type == "sgd":
            optimizer = torch.optim.SGD(
                param_groups,
                lr=base_lr,
                momentum=opt_config.get("momentum", 0.9),
                weight_decay=opt_config.get("weight_decay", 0.0),
            )
        else:
            raise ValueError(f"Unknown optimizer type: '{opt_type}'")

        # Linear warmp up then cosine decay
        scheduler_config = opt_config.get("scheduler", {})
        if not scheduler_config:
            return optimizer

        warmup_steps = int(scheduler_config.get("warmup_steps", 2000))
        total_steps  = int(scheduler_config.get("total_steps", 500_000))
        min_lr       = float(scheduler_config.get("min_lr", 1e-6))
        # eta_min_ratio: the floor expressed as a fraction of the peak lr.
        # LambdaLR multiplies the *initial* lr by the returned lambda, so we
        # normalise min_lr against base_lr.
        eta_min_ratio = min_lr / base_lr
        
        def lr_lambda(current_step: int) -> float:
            # 1) Linear warmup: ramp from ~0 -> 1.0
            if current_step < warmup_steps:
                return max(current_step / max(warmup_steps, 1), 1e-8)
            # 2) Cosine decay: 1.0 -> eta_min_ratio
            progress = (current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
            progress = min(progress, 1.0)  # clamp: hold min_lr after total_steps
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return eta_min_ratio + (1.0 - eta_min_ratio) * cosine_decay

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",     # stepped after every optimizer step (not every epoch)
                "frequency": 1,
            },
        }

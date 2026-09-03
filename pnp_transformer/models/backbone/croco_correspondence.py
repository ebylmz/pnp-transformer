"""
CroCoCorrespondence: CroCoV2-based patch correspondence estimator for PosePipeline.

Subclasses CroCoNet to reuse the full encoder+decoder architecture.
The original pixel-reconstruction head is replaced with:
  - classification_head : Linear(dec_embed_dim → num_patches + 1)
  - offset_head         : Linear(dec_embed_dim → 2)

Both output shapes are identical to CorrespondenceTransformer, so the
downstream PnPTransformer and all loss functions work without modification.

Architecture (inheriting from CroCoNet):
  patch_embed                   - patch tokeniser (16x16 conv)
  enc_pos_embed / rope          - positional encoding (from checkpoint)
  enc_blocks  (enc_depth)       - ViT self-attention encoder
  enc_norm                      - post-encoder LayerNorm

  decoder_embed                 - Linear(enc_embed_dim → dec_embed_dim)
  dec_blocks  (dec_depth)       - cross-attention decoder
  dec_norm                      - post-decoder LayerNorm
  classification_head           - NEW: (B, P, P+1) logits
  offset_head                   - NEW: (B, P, 2)  raw displacement

Weight loading:
  load_croco_weights(path) loads the checkpoint with strict=False.
  prediction_head (RGB reconstruction) keys from the checkpoint are cleanly skipped.
  classification_head and offset_head start from Xavier initialisation.

Usage:
  estimator = CroCoCorrespondence.from_pretrained(
      "external/croco/pretrained_models/CroCo_V2_ViTLarge_BaseDecoder.pth",
      freeze_encoder=True,
  )
  cls_logits, offset = estimator(query_rgb, template_rgb)
  # cls_logits : (B, P, P+1)
  # offset     : (B, P, 2)   raw (no activation applied)
"""

import sys
import os
from functools import partial
from typing import Optional, Tuple

import torch
import torch.nn as nn

# CroCo lives under external/croco; add it to path so relative imports work.
_CROCO_ROOT = os.path.join(os.path.dirname(__file__), "../../../external/croco")
if _CROCO_ROOT not in sys.path:
    sys.path.insert(0, _CROCO_ROOT)

from models.croco import CroCoNet  # noqa: E402  (path manipulation above)


# ImageNet normalisation constants (same as DINOv3Extractor).
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


class CroCoCorrespondence(CroCoNet):
    """
    CroCoV2-based patch correspondence estimator.

    Inherits the full CroCoNet encoder+decoder without modification.
    Overrides only the pretraining-specific components (mask generator,
    mask token, prediction head) and replaces the prediction head with
    our correspondence-specific heads.

    Args:
        num_patches: Number of image patches = (img_size // patch_size)².
                     Used to set the classification head output size (P+1).
        **kwargs: All CroCoNet architecture arguments
                  (img_size, patch_size, enc_embed_dim, enc_depth, …).
    """

    def __init__(self, num_patches: int, **kwargs):
        # num_patches is our addition; remove before passing to CroCoNet
        self._num_patches = num_patches
        super().__init__(**kwargs)

        # Register ImageNet normalisation buffers (non-persistent - not saved
        # to checkpoints, but automatically track device moves).
        self.register_buffer(
            "mean",
            torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def _set_mask_generator(self, *args, **kwargs):
        """(overridden) No mask generator needed for downstream correspondence."""
        return

    def _set_mask_token(self, *args, **kwargs):
        """(overridden) No mask token needed for downstream correspondence."""
        self.mask_token = None

    def _set_prediction_head(self, dec_embed_dim: int, patch_size: int):
        """
        (overridden) Replace the original pixel-reconstruction MLP with our two heads.

        Called by CroCoNet.__init__ after the decoder is built, so
        dec_embed_dim is already set correctly.
        """
        # Classification head: one logit per template patch + no-match class
        self.classification_head = nn.Linear(dec_embed_dim, self._num_patches + 1)
        # Offset regression head: raw 2D displacement (no activation)
        self.offset_head = nn.Linear(dec_embed_dim, 2)

    def load_croco_weights(self, checkpoint_path: str) -> None:
        """
        Load a CroCoV2 checkpoint with non-strict matching.

        - Encoder and decoder weights are fully restored.
        - ``prediction_head`` from the checkpoint is ignored (unexpected key).
        - ``classification_head`` and ``offset_head`` are not in the checkpoint
          (missing keys) and remain Xavier-initialised from CroCoNet.__init__.

        Args:
            checkpoint_path: Path to the ``.pth`` checkpoint file.
        """
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        # CroCo V2 checkpoints store state_dict under 'model' key.
        if "model" in ckpt:
            state_dict = ckpt["model"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            # Bare state_dict
            state_dict = ckpt

        missing, unexpected = self.load_state_dict(state_dict, strict=False)

        # Separate expected mismatches from genuine surprises.
        expected_missing = {k for k in missing
                            if k.startswith(("classification_head.", "offset_head."))}
        genuine_missing = [k for k in missing if k not in expected_missing]

        expected_unexpected = {k for k in unexpected
                                if k.startswith("prediction_head.") or k == "mask_token"}
        genuine_unexpected = [k for k in unexpected if k not in expected_unexpected]

        print(f"[CroCoCorrespondence] Loaded checkpoint: {checkpoint_path}")
        print(f"  Encoder/decoder keys restored.  "
              f"New heads initialised from scratch: {sorted(expected_missing)}")
        if expected_unexpected:
            print(f"  Skipped pre-train head keys (expected): {sorted(expected_unexpected)}")
        if genuine_missing:
            print(f"  [WARNING] Genuine missing keys ({len(genuine_missing)}): "
                  f"{genuine_missing[:5]}{'...' if len(genuine_missing) > 5 else ''}")
        if genuine_unexpected:
            print(f"  [WARNING] Genuine unexpected keys ({len(genuine_unexpected)}): "
                  f"{genuine_unexpected[:5]}{'...' if len(genuine_unexpected) > 5 else ''}")


    def freeze_encoder(self) -> None:
        """
        Freeze all encoder parameters.

        Covers: patch_embed, enc_pos_embed (if cosine), enc_blocks, enc_norm.
        The decoder (decoder_embed, dec_blocks, dec_norm) and both heads
        remain trainable.
        """
        modules_to_freeze = [self.patch_embed, self.enc_blocks, self.enc_norm]
        for m in modules_to_freeze:
            for p in m.parameters():
                p.requires_grad = False

        # enc_pos_embed is a buffer, not a parameter - nothing to freeze.
        print("[CroCoCorrespondence] Encoder frozen (patch_embed + enc_blocks + enc_norm).")

    def unfreeze_encoder(self) -> None:
        """Unfreeze all encoder parameters for full fine-tuning."""
        modules_to_unfreeze = [self.patch_embed, self.enc_blocks, self.enc_norm]
        for m in modules_to_unfreeze:
            for p in m.parameters():
                p.requires_grad = True
        print("[CroCoCorrespondence] Encoder unfrozen.")

    def freeze_decoder(self) -> None:
        """
        Freeze all decoder parameters.

        Covers: decoder_embed, dec_blocks, dec_norm.
        The encoder and both heads are unaffected.
        """
        modules_to_freeze = [self.decoder_embed, self.dec_blocks, self.dec_norm]
        for m in modules_to_freeze:
            for p in m.parameters():
                p.requires_grad = False
        print("[CroCoCorrespondence] Decoder frozen (decoder_embed + dec_blocks + dec_norm).")

    def unfreeze_decoder(self) -> None:
        """Unfreeze all decoder parameters."""
        modules_to_unfreeze = [self.decoder_embed, self.dec_blocks, self.dec_norm]
        for m in modules_to_unfreeze:
            for p in m.parameters():
                p.requires_grad = True
        print("[CroCoCorrespondence] Decoder unfrozen.")

    def encode(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the CroCo encoder on a single image.

        Args:
            img: ``(B, 3, H, W)`` float tensor, **already normalised** with
                 ``self.mean`` / ``self.std``.

        Returns:
            features: ``(B, P, enc_embed_dim)`` encoder output tokens.
            pos:      ``(B, P, 2)`` integer patch grid positions (for RoPE).
        """
        features, pos, _ = self._encode_image(img, do_mask=False)
        return features, pos

    def decode_and_predict(
        self,
        feat_q: torch.Tensor,  # (B, P, enc_embed_dim)  query encoder output
        pos_q:  torch.Tensor,  # (B, P, 2)
        feat_t: torch.Tensor,  # (B, P, enc_embed_dim)  template encoder output
        pos_t:  torch.Tensor,  # (B, P, 2)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the CroCo decoder on pre-encoded features and apply prediction heads.

        Exposed separately from ``encode()`` to support the inference fast-path
        in ``PosePipeline.forward()``, where the query is encoded once and then decoded
        against each of the N template candidates in sequence.

        Args:
            feat_q: Query encoder features.
            pos_q:  Query patch positions.
            feat_t: Template encoder features.
            pos_t:  Template patch positions.

        Returns:
            cls_logits: ``(B, P, P+1)`` raw classification logits.
            offset:     ``(B, P, 2)``   raw 2D offset displacement.
        """
        # masks1=None → no mask tokens; query tokens passed through unmasked.
        decoded = self._decoder(feat_q, pos_q, None, feat_t, pos_t)
        return self._apply_heads(decoded)

    def _apply_heads(
        self, decoded: torch.Tensor  # (B, P, dec_embed_dim)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply classification and offset heads to decoder output."""
        cls_logits = self.classification_head(decoded)  # (B, P, P+1)
        offset = self.offset_head(decoded)              # (B, P, 2)
        return cls_logits, offset

    def forward(
        self,
        query_rgb:    torch.Tensor,  # (B, 3, H, W) float [0, 1], NOT yet normalised
        template_rgb: torch.Tensor,  # (B, 3, H, W) float [0, 1], NOT yet normalised
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass: encode both images, cross-attend, predict.

        Normalisation (ImageNet mean/std) is applied internally so that the
        calling convention matches ``PosePipeline.forward_training()``, which passes
        raw ``[0, 1]`` float tensors.

        Args:
            query_rgb:    ``(B, 3, H, W)`` query image in ``[0, 1]``.
            template_rgb: ``(B, 3, H, W)`` template image in ``[0, 1]``.

        Returns:
            cls_logits: ``(B, P, P+1)`` raw classification logits.
            offset:     ``(B, P, 2)``   raw 2D offset displacement (no activation).
        """
        norm_q = (query_rgb - self.mean) / self.std
        norm_t = (template_rgb - self.mean) / self.std

        feat_q, pos_q = self.encode(norm_q)
        feat_t, pos_t = self.encode(norm_t)

        return self.decode_and_predict(feat_q, pos_q, feat_t, pos_t)


    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str,
        freeze_encoder:  bool = True,
        freeze_decoder:  bool = False,
        **arch_overrides,
    ) -> "CroCoCorrespondence":
        """
        Build a CroCoCorrespondence from a CroCoV2 checkpoint.

        Architecture hyperparameters are read from the checkpoint itself;
        ``arch_overrides`` can selectively override any of them.

        Args:
            checkpoint_path: Path to the ``.pth`` file.
            freeze_encoder:  If True, freeze patch_embed + enc_blocks + enc_norm.
            freeze_decoder:  If True, freeze decoder_embed + dec_blocks + dec_norm.
            **arch_overrides: Optional keyword overrides for CroCoNet args
                              (e.g. ``enc_embed_dim=1024``).

        Returns:
            Fully initialised ``CroCoCorrespondence`` with pretrained weights loaded.
        """
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        # Derive architecture from checkpoint.
        arch = _arch_from_checkpoint(ckpt)
        arch.update(arch_overrides)

        # Derive num_patches from the checkpoint's positional embedding shape.
        state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
        img_size   = arch.get("img_size",   224)
        patch_size = arch.get("patch_size",  16)
        num_patches = (img_size // patch_size) ** 2

        model = cls(num_patches=num_patches, **arch)
        model.load_croco_weights(checkpoint_path)

        if freeze_encoder:
            model.freeze_encoder()
        if freeze_decoder:
            model.freeze_decoder()

        print("CroCoCorrespondence model created with the following architecture:")
        print(f"  Encoder embedding dimension: {model.enc_embed_dim}")
        print(f"  Decoder embedding dimension: {model.dec_embed_dim}")

        return model


def _arch_from_checkpoint(ckpt: dict) -> dict:
    """
    Extract CroCoNet constructor kwargs from a checkpoint.

    Supports three checkpoint flavours (same logic as croco_downstream.py):
      1. ``croco_kwargs`` key   → CroCo V2 official release
      2. ``args.model`` string  → pretrained with official code
      3. No kwargs              → CroCo V1 defaults

    Additionally infers architecture from the weight shapes if croco_kwargs
    is absent, providing robust support for renamed/repacked checkpoints.
    """
    if "croco_kwargs" in ckpt:
        return dict(ckpt["croco_kwargs"])

    if "args" in ckpt and hasattr(ckpt["args"], "model"):
        s = ckpt["args"].model
        if s.startswith("CroCoNet("):
            return eval("dict" + s[len("CroCoNet"):])

    # Infer from weight shapes (handles CroCo V2 checkpoints stored without
    # croco_kwargs, such as CroCo_V2_ViTLarge_BaseDecoder.pth).
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    arch = {}

    # enc_embed_dim from patch_embed conv output channels
    if "patch_embed.proj.weight" in sd:
        arch["enc_embed_dim"] = sd["patch_embed.proj.weight"].shape[0]
        arch["patch_size"]    = sd["patch_embed.proj.weight"].shape[2]  # square kernel

    # dec_embed_dim from decoder_embed or dec_norm
    if "decoder_embed.bias" in sd:
        arch["dec_embed_dim"] = sd["decoder_embed.bias"].shape[0]
    elif "dec_norm.weight" in sd:
        arch["dec_embed_dim"] = sd["dec_norm.weight"].shape[0]

    # enc_depth / dec_depth from block count
    enc_indices = sorted({int(k.split(".")[1]) for k in sd if k.startswith("enc_blocks.")})
    dec_indices = sorted({int(k.split(".")[1]) for k in sd if k.startswith("dec_blocks.")})
    if enc_indices:
        arch["enc_depth"] = len(enc_indices)
        arch["enc_num_heads"] = arch["enc_embed_dim"] // 64  # standard head dim = 64
    if dec_indices:
        arch["dec_depth"] = len(dec_indices)
        arch["dec_num_heads"] = arch.get("dec_embed_dim", 768) // 64

    # pos_embed type: 'cosine' if enc_pos_embed buffer present, else 'RoPE100'
    if "enc_pos_embed" in sd:
        arch["pos_embed"] = "cosine"
        # img_size from position embedding shape (P = (H/p)², assume square)
        n_patches = sd["enc_pos_embed"].shape[0]
        import math
        grid = int(math.isqrt(n_patches))
        arch["img_size"] = grid * arch.get("patch_size", 16)
    else:
        arch["pos_embed"] = "RoPE100"

    # norm_im2_in_dec: check if dec_blocks have norm_y (True) or Identity (False)
    arch["norm_im2_in_dec"] = any(
        k.endswith("norm_y.weight") for k in sd
    )

    return arch

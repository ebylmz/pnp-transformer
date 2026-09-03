"""
Patch-level correspondence transformer with classification and offset heads.

Hybrid representation: combines patch-level classification (coarse match)
with continuous offset regression (sub-patch refinement).

Architecture:
    1. Input projection maps raw backbone features (input_dim) → d_dec.
       This is an identity when input_dim == d_dec.
    2. A decoder stack (d_dec) decodes query using template memory.
    3. Two prediction heads on decoded features:
       - Classification head: (B, P, P+1) logits over template patches + no-match.
       - Offset head: (B, P, 2) continuous 2D displacement bounded to [-0.5, 0.5].

The backbone encoder (DINOv3/CroCov2, etc.) is external to this module and lives in PosePipeline.
This module receives already-extracted (B, P, input_dim) patch features.
"""

from typing import Tuple, Literal

import torch
import torch.nn as nn

from pnp_transformer.models.transformer.transformer_blocks import TransformerDecoderBlock


class CorrespondenceTransformer(nn.Module):
    """
    Patch correspondence transformer for coarse pose estimation.

    Architecture:
        1. input_proj:    Linear(input_dim → d_dec)  [identity if dims match]
        2. decoder stack: TransformerDecoderBlock * num_decoder_layers
        3. dec_norm:      LayerNorm(d_dec)
        4. heads:         classification (P+1) + offset (2)
    """

    def __init__(
        self,
        input_dim: int,
        d_dec: int,
        n_dec_heads: int,
        num_decoder_layers: int,
        ffn_ratio: int = 4,
        image_size: int = 224,
        patch_size: int = 16,
        dropout_rate: float = 0.1,
        activation: str = "gelu",
        rope_base: float = 100.0,
        rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        rope_shift_coords: float | None = None,
        rope_jitter_coords: float | None = None,
        rope_rescale_coords: float = 2.0,
    ):
        """
        Args:
            input_dim: Dimension of the incoming backbone features (e.g. 1024
                       for DINOv3 ViT-L/16).
            d_dec: Decoder (and head) feature dimension.
                   Must satisfy ``d_dec % (4 * n_dec_heads) == 0`` for RoPE.
            n_dec_heads: Number of decoder attention heads.
            num_decoder_layers: Number of shared decoder layers.
            ffn_ratio: FFN hidden dimension as multiple of d_dec.
            image_size: Input image size (used to compute num_patches).
            patch_size: Patch size (used to compute num_patches).
            dropout_rate: Dropout probability.
            activation: FFN activation (``'relu'`` or ``'gelu'``).
            rope_base: Base frequency for ``RopePositionEmbedding``.
            rope_normalize_coords: Normalization strategy for coordinates.
            rope_shift_coords: Shift applied to coordinates.
            rope_jitter_coords: Jitter applied to coordinates.
            rope_rescale_coords: Rescaling factor for coordinates.
        """
        super().__init__()

        if d_dec % (4 * n_dec_heads) != 0:
            raise ValueError(
                f"d_dec ({d_dec}) must be divisible by 4*n_dec_heads ({4 * n_dec_heads}) "
                "to satisfy RopePositionEmbedding's constraint."
            )

        self.input_dim = input_dim
        self.d_dec = d_dec
        self.image_size = image_size
        self.patch_size = patch_size

        grid = image_size // patch_size
        if grid * grid * patch_size * patch_size != image_size * image_size:
            raise ValueError(
                f"image_size ({image_size}) must be evenly divisible by "
                f"patch_size ({patch_size})."
            )
        self.num_patches = grid * grid

        # Input projection: backbone dim → decoder dim
        self.input_proj = (
            nn.Linear(input_dim, d_dec) if input_dim != d_dec else nn.Identity()
        )

        # Decoder stack
        rope_kwargs = dict(
            rope_base=rope_base,
            rope_normalize_coords=rope_normalize_coords,
            rope_shift_coords=rope_shift_coords,
            rope_jitter_coords=rope_jitter_coords,
            rope_rescale_coords=rope_rescale_coords,
        )
        dec_block_kwargs = dict(
            d_model=d_dec,
            n_heads=n_dec_heads,
            dim_feedforward=ffn_ratio * d_dec,
            dropout_rate=dropout_rate,
            activation=activation,
            grid_size=grid,
            **rope_kwargs,
        )
        self.decoder_layers = nn.ModuleList(
            [TransformerDecoderBlock(**dec_block_kwargs) for _ in range(num_decoder_layers)]
        )
        self.dec_norm = nn.LayerNorm(d_dec)

        # Prediction heads
        # Classification head: P template classes + 1 no-match
        self.classification_head = nn.Linear(d_dec, self.num_patches + 1)
        # Offset regression head: 2D displacement bounded to [-0.5, 0.5]
        self.offset_head = nn.Linear(d_dec, 2)


    def prepare_stream(
        self,
        enc_feats: torch.Tensor,  # (B, P, input_dim)
    ) -> torch.Tensor:          # (B, P, d_dec)
        """
        Projects backbone features to decoder dimension.

        Exposed as a helper to support the fast-path in inference, where the
        query stream is prepared once and expanded across N template candidates.
        """
        return self.input_proj(enc_feats)


    def decode(
        self,
        query: torch.Tensor,     # (B, P, d_dec)
        template: torch.Tensor,  # (B, P, d_dec)
    ) -> torch.Tensor:           # (B, P, d_dec)
        """
        Run the decoder stack: query cross-attends to template memory.

        Expects features already projected to d_dec (via ``input_proj``).
        """
        x = query
        for block in self.decoder_layers:
            x = block(x, template)
        return self.dec_norm(x)


    def predict(
        self,
        decoded: torch.Tensor,  # (B, P, d_dec)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply classification and offset prediction heads.

        Returns:
            cls_logits: ``(B, P, P+1)`` raw logits over template patches + no-match.
            offset:     ``(B, P, 2)`` continuous offset.
        """
        cls_logits = self.classification_head(decoded)    # (B, P, P+1)
        offset_raw = self.offset_head(decoded)            # (B, P, 2)
        # offset = 0.5 * torch.tanh(offset_raw)            # [-0.5, 0.5]
        return cls_logits, offset_raw


    def forward(
        self,
        query_enc_feats: torch.Tensor,     # (B, P, input_dim)
        template_enc_feats: torch.Tensor,  # (B, P, input_dim)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass through the correspondence transformer.

        Args:
            query_enc_feats:    ``(B, P, input_dim)`` query patch features.
            template_enc_feats: ``(B, P, input_dim)`` template patch features.

        Returns:
            cls_logits: ``(B, P, P+1)`` raw classification logits.
            offset:     ``(B, P, 2)`` continuous offset.
        """
        if query_enc_feats.dim() == 2:
            query_enc_feats    = query_enc_feats.unsqueeze(0)
            template_enc_feats = template_enc_feats.unsqueeze(0)

        # 1. Project: backbone dim → decoder dim
        q = self.prepare_stream(query_enc_feats)     # (B, P, d_dec)
        t = self.prepare_stream(template_features)  # (B, P, d_dec)

        # 2. Decode and predict
        return self.predict(self.decode(q, t))

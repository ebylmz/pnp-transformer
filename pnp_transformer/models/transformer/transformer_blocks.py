from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from pnp_transformer.models.transformer.rope_position_encoding import RopePositionEmbedding


# RoPE helpers — adapted from DINOv3 (dinov3/layers/attention.py)

def _rope_rotate_half(x: Tensor) -> Tensor:
    """Rotate half the feature dimensions for RoPE.

    ``[x0, x1, x2, x3, x4, x5]`` -> ``[-x3, -x4, -x5, x0, x1, x2]``
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    """Apply a single-axis RoPE rotation using pre-computed sin/cos."""
    return (x * cos) + (_rope_rotate_half(x) * sin)


def _apply_rope_to_qk(
    q: Tensor,
    k: Tensor,
    rope: Tuple[Tensor, Tensor],
) -> Tuple[Tensor, Tensor]:
    """Apply RoPE to Q and K following DINOv3's ``SelfAttention.apply_rope``.

    Supports a variable-length *prefix* of un-rotated tokens (e.g. CLS tokens).
    The prefix length is inferred as ``N - sin.shape[-2]``.

    Args:
        q: ``(B, n_heads, N,  head_dim)``
        k: ``(B, n_heads, Nk, head_dim)``
        rope: ``(sin, cos)`` from ``RopePositionEmbedding``,
              each of shape ``(HW, head_dim)``.

    Returns:
        Rotated ``(q, k)`` in their original dtypes.
    """
    q_dtype, k_dtype = q.dtype, k.dtype
    sin, cos = rope
    rope_dtype = sin.dtype
    q = q.to(rope_dtype)
    k = k.to(rope_dtype)

    # ---------- Q ----------
    Nq = q.shape[-2]
    prefix_q = Nq - sin.shape[-2]
    assert prefix_q >= 0, f"sin length {sin.shape[-2]} exceeds Q length {Nq}"
    q = torch.cat([q[:, :, :prefix_q], _rope_apply(q[:, :, prefix_q:], sin, cos)], dim=-2)

    # ---------- K ----------
    Nk = k.shape[-2]
    prefix_k = Nk - sin.shape[-2]
    assert prefix_k >= 0, f"sin length {sin.shape[-2]} exceeds K length {Nk}"
    k = torch.cat([k[:, :, :prefix_k], _rope_apply(k[:, :, prefix_k:], sin, cos)], dim=-2)

    return q.to(q_dtype), k.to(k_dtype)


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """
        Args:
            dim: Embedding dimension.
            num_heads: Number of attention heads.
            qkv_bias: Learnable bias in the QKV projection.
            proj_bias: Learnable bias in the output projection.
            attn_drop: Dropout probability for ``scaled_dot_product_attention``.
            proj_drop: Dropout probability after the output projection.
        """
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self._attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: Tensor,
        rope: Optional[Tuple[Tensor, Tensor]] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x: ``(B, N, C)``.
            rope: Optional ``(sin, cos)`` from ``RopePositionEmbedding``,
                  each of shape ``(HW, head_dim)``.  When provided, RoPE is
                  applied to Q and K before the attention kernel.
            attn_mask: Optional mask broadcastable to ``(B, num_heads, N, N)``.

        Returns:
            ``(B, N, C)``.
        """
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = torch.unbind(qkv, dim=2)            # each (B, N, H, head_dim)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]  # (B, H, N, head_dim)

        if rope is not None:
            q, k = _apply_rope_to_qk(q, k, rope)

        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self._attn_drop if self.training else 0.0
        )

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x


class CrossAttention(nn.Module):
    """
    Multi-head cross-attention with separate Q and fused KV projections.

    Used in ``TransformerDecoderBlock`` where the query comes from one sequence
    and keys/values come from encoder memory.

    Like ``SelfAttention``, this module is **position-encoding-agnostic**: RoPE is
    passed as an optional ``rope=(sin, cos)`` argument by the owning block.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """
        Args:
            dim: Embedding dimension (same for query and memory).
            num_heads: Number of attention heads.
            qkv_bias: Bias for Q and KV projections.
            proj_bias: Bias for output projection.
            attn_drop: Dropout for ``scaled_dot_product_attention``.
            proj_drop: Dropout after output projection.
        """
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")

        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self._attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        rope: Optional[Tuple[Tensor, Tensor]] = None,
        attn_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x:         Target (query) tensor ``(B, N, C)``.
            memory:    Source (key/value) tensor ``(B, M, C)``.
            rope:      Optional ``(sin, cos)`` applied to both Q and K.
            attn_mask: Optional mask broadcastable to ``(B, num_heads, N, M)``.

        Returns:
            ``(B, N, C)``.
        """
        B, N, C = x.shape
        _, M, _ = memory.shape

        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        kv = self.kv(memory).reshape(B, M, 2, self.num_heads, self.head_dim)
        k, v = torch.unbind(kv, dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)

        if rope is not None:
            q, k = _apply_rope_to_qk(q, k, rope)

        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self._attn_drop if self.training else 0.0
        )

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x


class FeedForwardNetwork(nn.Module):
    """Position-wise feed-forward network used inside transformer blocks."""

    def __init__(
        self,
        d_model: int,
        dim_feedforward: int,
        dropout_rate: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        """
        Args:
            d_model: Embedding dimension.
            dim_feedforward: Hidden dimension.
            dropout_rate: Dropout probability (applied between fc1 and fc2).
            activation: ``'relu'`` or ``'gelu'``.
        """
        super().__init__()

        self.fc1 = nn.Linear(d_model, dim_feedforward)
        self.fc2 = nn.Linear(dim_feedforward, d_model)

        if activation.lower() == "relu":
            self.activation = nn.ReLU()
        elif activation.lower() == "gelu":
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unsupported activation: {activation!r}")

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: Tensor) -> Tensor:
        """``(B, L, d_model)`` -> ``(B, L, d_model)``."""
        return self.fc2(self.dropout(self.activation(self.fc1(x))))


class TransformerEncoderBlock(nn.Module):
    """
    Pre-norm transformer encoder block.

    Owns a ``RopePositionEmbedding`` module.  In ``forward()`` the block
    computes ``(sin, cos)`` for the patch grid and passes them to
    ``SelfAttention.forward(rope=...)``.  This follows the DINOv3 ``Block`` pattern
    where the block glues positional encoding to the attention kernel without
    embedding any encoding logic inside the attention itself.

    Architecture::

        x  ->  LayerNorm  ->  SelfAttention(rope)  ->  + x
           ->  LayerNorm  ->  FFN              ->  + x

    Callers simply call ``block(src)`` — no positional arguments required.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout_rate: float = 0.1,
        activation: str = "gelu",
        grid_size: int = 16,
        rope_base: float = 100.0,
        rope_normalize_coords: str = "separate",
        rope_shift_coords: float | None = None,
        rope_jitter_coords: float | None = None,
        rope_rescale_coords: float | None = None,
    ) -> None:
        """
        Args:
            d_model: Embedding dimension.  Must satisfy ``d_model % (4*n_heads) == 0``
                     (required by ``RopePositionEmbedding``).
            n_heads: Number of attention heads.
            dim_feedforward: FFN hidden dimension.
            dropout_rate: Residual dropout (post-attention and post-FFN).
            activation: FFN activation (``'relu'`` or ``'gelu'``).
            grid_size: Side length of the 2-D patch grid (e.g. 16 for 16x16).
            rope_base: Base frequency for ``RopePositionEmbedding``.
            rope_normalize_coords: Normalization method for ``RopePositionEmbedding``.
            rope_shift_coords: Shift for ``RopePositionEmbedding``.
            rope_jitter_coords: Jitter for ``RopePositionEmbedding``.
            rope_rescale_coords: Rescale for ``RopePositionEmbedding``.
        """
        super().__init__()

        self.rope = RopePositionEmbedding(
            embed_dim=d_model,
            num_heads=n_heads,
            base=rope_base,
            normalize_coords=rope_normalize_coords,
            shift_coords=rope_shift_coords,
            jitter_coords=rope_jitter_coords,
            rescale_coords=rope_rescale_coords,
        )

        self.grid_h = grid_size
        self.grid_w = grid_size

        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(dim=d_model, num_heads=n_heads, attn_drop=dropout_rate)
        self.dropout1 = nn.Dropout(dropout_rate)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(d_model, dim_feedforward, dropout_rate, activation)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, src: Tensor) -> Tensor:
        """
        Args:
            src: ``(B, L, d_model)``.

        Returns:
            ``(B, L, d_model)``.
        """
        # TODO: We can remove the RoPE calculation if we are not using any augmentation?
        rope = self.rope(H=self.grid_h, W=self.grid_w)
        src = src + self.dropout1(self.attn(self.norm1(src), rope=rope))
        src = src + self.dropout2(self.ffn(self.norm2(src)))
        return src


class TransformerDecoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout_rate: float = 0.1,
        activation: str = "gelu",
        grid_size: int = 16,
        rope_base: float = 100.0,
        rope_normalize_coords: str = "separate",
        rope_shift_coords: float | None = None,
        rope_jitter_coords: float | None = None,
        rope_rescale_coords: float | None = None,
    ) -> None:
        """
        Args:
            d_model: Embedding dimension.  Must satisfy ``d_model % (4*n_heads) == 0``.
            n_heads: Number of attention heads.
            dim_feedforward: FFN hidden dimension.
            dropout_rate: Residual dropout.
            activation: FFN activation.
            grid_size: Side length of the 2-D patch grid.
            rope_base: Base frequency for ``RopePositionEmbedding``.
            rope_normalize_coords: Normalization method for ``RopePositionEmbedding``.
            rope_shift_coords: Shift for ``RopePositionEmbedding``.
            rope_jitter_coords: Jitter for ``RopePositionEmbedding``.
            rope_rescale_coords: Rescale for ``RopePositionEmbedding``.
        """
        super().__init__()

        self.rope = RopePositionEmbedding(
            embed_dim=d_model,
            num_heads=n_heads,
            base=rope_base,
            normalize_coords=rope_normalize_coords,
            shift_coords=rope_shift_coords,
            jitter_coords=rope_jitter_coords,
            rescale_coords=rope_rescale_coords,
        )
        self.grid_h = grid_size
        self.grid_w = grid_size

        attn_kwargs = dict(dim=d_model, num_heads=n_heads, attn_drop=dropout_rate)

        # Self-attention on target
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = SelfAttention(**attn_kwargs)
        self.dropout1 = nn.Dropout(dropout_rate)

        # Cross-attention: target queries encoder memory
        self.norm2 = nn.LayerNorm(d_model)
        self.norm_memory = nn.LayerNorm(d_model)  # normalise encoder memory
        self.cross_attn = CrossAttention(**attn_kwargs)
        self.dropout2 = nn.Dropout(dropout_rate)

        # FFN
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(d_model, dim_feedforward, dropout_rate, activation)
        self.dropout3 = nn.Dropout(dropout_rate)

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        tgt_mask: Optional[Tensor] = None,
        memory_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            tgt:         Target (query) tensor ``(B, L_tgt, d_model)``.
            memory:      Encoder output ``(B, L_mem, d_model)``.
            tgt_mask:    Mask for self-attention (broadcastable to attention shape).
            memory_mask: Mask for cross-attention.

        Returns:
            ``(B, L_tgt, d_model)``.
        """
        rope = self.rope(H=self.grid_h, W=self.grid_w)

        # Self-attention
        tgt = tgt + self.dropout1(self.self_attn(self.norm1(tgt), rope=rope, attn_mask=tgt_mask))

        # Cross-attention
        # NOTE: We don't use RoPE in cross-attention because query and keys are from different views
        tgt = tgt + self.dropout2(
            self.cross_attn(self.norm2(tgt), self.norm_memory(memory), rope=None, attn_mask=memory_mask)
        )

        # FFN
        tgt = tgt + self.dropout3(self.ffn(self.norm3(tgt)))

        return tgt

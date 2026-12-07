"""Attention-based Multiple Instance Learning (ABMIL) aggregation.

Reference: Ilse et al., "Attention-based Deep Multiple Instance Learning", ICML 2018.

Given a bag of N instance embeddings {h_1, ..., h_N}:
  a_i = softmax( w^T * tanh(V * h_i) )   (attention weights)
  z   = sum_i  a_i * h_i                  (aggregated bag embedding)

The attention weights are returned alongside z and can be used for
interpretability — which AR drives the prediction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AbmilAttention(nn.Module):
    """Attention-weighted pooling over a bag of instance embeddings.

    Args:
        embed_dim:   dimensionality of each instance embedding (encoder output)
        attn_dim:    internal attention projection dimension (default 128)
        gated:       if True, use gated attention (multiplies tanh and sigmoid
                     branches) — more expressive, recommended for complex tasks
    """

    def __init__(self, embed_dim: int, attn_dim: int = 128, gated: bool = True, print_m: bool = False):
        super().__init__()
        self.gated = gated
        self.print_m = print_m
        if self.print_m:
            raise NotImplementedError("print_m=True is not implemented in AbmilAttention yet. Please set print_m=False.")

        self.V = nn.Linear(embed_dim, attn_dim, bias=False)
        self.w = nn.Linear(attn_dim, 1, bias=False)

        if gated:
            self.U = nn.Linear(embed_dim, attn_dim, bias=False)

        total = sum(p.numel() for p in self.parameters())
        print(f"AbmilAttention: {total:,} params")

    def forward(
        self,
        h: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h:    (B, N, D) — batch of bags, N instances each of dim D
            mask: (B, N) bool — True for real instances, False for padding
                  (None means all instances are real)

        Returns:
            z:      (B, D) aggregated bag embedding (weighted sum of instance embeddings)
            attn_weights: (B, N) softmax attention weights (0 for padded positions)

        actual weighted sum is computed in the MIL model's forward method
        """
        # Attention score for each instance
        tanh_out = torch.tanh(self.V(h))          # (B, N, attn_dim)

        if self.gated:
            sig_out = torch.sigmoid(self.U(h))    # (B, N, attn_dim)
            scores = self.w(tanh_out * sig_out)   # (B, N, 1)
        else:
            scores = self.w(tanh_out)             # (B, N, 1)

        scores = scores.squeeze(-1)               # (B, N)

        # Mask padding positions before softmax
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)       # (B, N)

        # Replace nan (all-masked bag) with uniform weights
        attn_weights = torch.nan_to_num(weights, nan=0.0)
        z = (attn_weights.unsqueeze(-1) * h).sum(dim=1)   # (B, D)
        
        return z, weights

# class MultiHeadSelfAttention(nn.Module):
#     """Single multi-head self-attention sublayer (no MLP, no norm).

#     Useful as a lightweight attention pass before ABMIL pooling, or as a
#     building block inside TransformerBlock. Handles padding masks and returns
#     per-head attention weights for interpretability.

#     Mask convention (same as AbmilAttention): True = real instance, False = padding.

#     Args:
#         embed_dim:  dimensionality of each instance embedding
#         num_heads:  number of parallel attention heads (embed_dim must be divisible)
#         dropout:    dropout on attention weights
#     """

#     def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.0):
#         super().__init__()
#         self.attn = nn.MultiheadAttention(
#             embed_dim, num_heads, dropout=dropout, batch_first=True
#         )

#     def forward(
#         self,
#         h: torch.Tensor,
#         mask: torch.Tensor | None = None,
#     ) -> tuple[torch.Tensor, torch.Tensor]:
#         """
#         Args:
#             h:    (B, N, D)
#             mask: (B, N) bool — True = real, False = padding

#         Returns:
#             out:     (B, N, D)
#             weights: (B, N, N) averaged across heads
#         """
#         # nn.MultiheadAttention uses True = ignore, so invert
#         pad_mask = ~mask if mask is not None else None
#         out, weights = self.attn(h, h, h, key_padding_mask=pad_mask)
#         return out, weights


class TransformerBlock(nn.Module):
    """Stack of pre-norm transformer encoder layers for bag aggregation.
        (num_layers × num_heads) multi-head self-attention, followed by a final LayerNorm.

    Each layer follows the modern pre-norm design::

        x = x + MHSA(LayerNorm(x))
        x = x + MLP(LayerNorm(x))     # MLP: Linear → GELU → Linear

    Aggregation modes:
        "CLS"  — prepend a learnable CLS token; return =>return sequence that is one item longer with CLS token at index 0
        "mean" — masked mean-pool over all instance outputs.

    Mask convention: True = real instance, False = padding.

    Args:
        embed_dim:   dimensionality of each instance embedding
        num_heads:   attention heads per layer (embed_dim must be divisible)
        num_layers:  number of stacked encoder layers
        mlp_ratio:   dim_feedforward = embed_dim * mlp_ratio
        dropout:     dropout inside each layer
        mode:        "CLS" or other string, if not CLS=> returns full sequence
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        mlp_ratio: int,
        dropout: float,
    ):
        super().__init__()
        #https://docs.pytorch.org/docs/2.12/generated/torch.nn.TransformerEncoderLayer.html
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * mlp_ratio,
                dropout=dropout,
                activation="gelu",
                norm_first=True,   # pre-norm: more stable than post-norm
                batch_first=True,  # (B, N, D) convention throughout
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)  # final norm after all layers

        total = sum(p.numel() for p in self.parameters())
        print(f"TransformerBlock ({num_layers}L × {num_heads}H): {total:,} params")



    def forward(
        self,
        h: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            h:    (B, N, D) — bag of instance embeddings
            mask: (B, N) bool — True = real, False = padding

        Returns:
            z:    (B, N, D) instance embeddings after self-attention layers; if mode="CLS", N->N+1
            None: placeholder (no per-instance weights from full transformer)
        """

        # TransformerEncoderLayer expects True = ignore (opposite of our convention)
        pad_mask = ~mask if mask is not None else None

        for layer in self.layers:
            h = layer(h, src_key_padding_mask=pad_mask)

        h = self.norm(h)


        return h

    def forward_with_attention(
        self,
        h: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Same computation as forward(), but also returns the raw (scaled) Q·K^T
        scalar products for every layer and every head — for interpretability only.

        These are the pre-softmax attention logits (Q @ K^T / sqrt(head_dim)),
        NOT the post-softmax attention weights — the caller can apply softmax
        itself if needed.

        Returns:
            h:        (B, N, D) — identical to forward()'s output
            qk_maps:  list of length num_layers, each (B, num_heads, N, N) — raw
                      scaled Q·K^T scores for that layer
        """
        import torch.nn.functional as F

        pad_mask = ~mask if mask is not None else None
        qk_maps: list[torch.Tensor] = []

        for layer in self.layers:
            x_norm = layer.norm1(h)
            mha = layer.self_attn
            num_heads = mha.num_heads
            embed_dim = mha.embed_dim
            head_dim = embed_dim // num_heads

            qkv = F.linear(x_norm, mha.in_proj_weight, mha.in_proj_bias)
            q, k, _v = qkv.chunk(3, dim=-1)
            B, N, _ = q.shape
            q = q.view(B, N, num_heads, head_dim).transpose(1, 2)  # (B, H, N, hd)
            k = k.view(B, N, num_heads, head_dim).transpose(1, 2)  # (B, H, N, hd)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)  # (B, H, N, N)
            qk_maps.append(scores)

            attn_out, _ = mha(
                x_norm, x_norm, x_norm,
                key_padding_mask=pad_mask,
                need_weights=False,
            )
            h = h + layer.dropout1(attn_out)
            h = h + layer._ff_block(layer.norm2(h))

        h = self.norm(h)
        return h, qk_maps




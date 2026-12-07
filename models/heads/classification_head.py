"""Binary classification head shared by per-AR and MIL pipelines."""

from __future__ import annotations

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """Two-layer MLP → single logit for binary flare prediction.

    Args:
        in_dim:     dimensionality of the input embedding
        hidden_dim: size of the hidden layer (set to 0 to use a single linear layer)
        dropout:    dropout probability applied before the final linear layer
        mode:       classification mode ("standard_classification" or "multi_class")
    """

    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.3, mode="standard_classification"):
        super().__init__()
        output_dim = 2 if mode == "bidir" else 1
        if output_dim ==2:
            print(f"  [ClassificationHead] Using bidirectional classification mode with output_dim={output_dim}")
        elif output_dim == 1:
            print(f"  [ClassificationHead] Using standard binary classification mode with output_dim={output_dim}")
        if hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            )
        else:
            self.net = nn.Linear(in_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_dim)

        Returns:
            logits: (B, output_dim) — raw logits (apply sigmoid for probabilities)
        """
        out = self.net(x)
        if out.shape[-1] == 1:
            out = out.squeeze(-1)  # (B, 1) → (B,) for standard binary BCE
        return out

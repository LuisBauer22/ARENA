"""Loss functions for flare prediction.

Focal loss addresses the severe class imbalance (rare M+ flares):
  FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

where p_t is the model's probability for the true class.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss for binary classification with logit inputs.

    Args:
        alpha:     weighting factor for the positive class (0 < alpha < 1).
                   Set alpha < 0.5 when positives are very rare.
        gamma:     focusing parameter — higher values down-weight easy negatives.
                   Typical values: 0.5 – 5.0. Use 0.0 to recover weighted BCE.
        reduction: 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B,) raw logits
            targets: (B,) float labels in {0, 1}
        """
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none") #-log(p_t) if y=1 or -log(1-p_t) if y=0
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets) # probs if target=1, 1-probs if target=0
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets) # alpha if target = 1; 1-alpha if target = 0
        loss = alpha_t * (1 - p_t) ** self.gamma * bce 

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

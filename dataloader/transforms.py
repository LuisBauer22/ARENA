"""Per-channel transforms for AARP cutout tensors.

All transforms operate on a (C, H, W) float32 tensor.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class Resize:
    """Resize spatial dimensions to a fixed (size, size) using bilinear interpolation."""

    def __init__(self, size: int = 224):
        self.size = size

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: (C, H, W)
        return F.interpolate(
            x.unsqueeze(0),
            size=(self.size, self.size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)


class ChannelNormalize: #not used yet (13.05.)
    """Normalize each channel with precomputed mean and std.

    Args:
        means: sequence of per-channel means, length == C
        stds:  sequence of per-channel stds,  length == C
    """

    def __init__(self, means: list[float], stds: list[float]):
        self.means = torch.tensor(means, dtype=torch.float32)
        self.stds = torch.tensor(stds, dtype=torch.float32)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: (C, H, W)
        means = self.means.view(-1, 1, 1)
        stds = self.stds.view(-1, 1, 1)
        return (x - means) / (stds + 1e-8)


class Compose:
    """Chain multiple transforms."""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            x = t(x)
        return x


# ---------------------------------------------------------------------------
# Default transforms for single-channel (hmi_m) input.
# Means/stds are rough dataset-level estimates; recompute on your full dataset.
# # ---------------------------------------------------------------------------
# HMI_MEAN = [0.0]       # magnetogram is roughly zero-mean
# HMI_STD  = [300.0]     # typical active-region field range ±300 G

# def default_hmi_transform(size: int = 224) -> Compose:
#     return Compose([
#         Resize(size),
#         ChannelNormalize(HMI_MEAN, HMI_STD),
#     ])


def no_norm_resize_transform(size: int = 224) -> Compose:
    return Compose([
        Resize(size),
    ])
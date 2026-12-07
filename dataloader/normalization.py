"""Normalization utilities — all transforms operate per-channel only."""

#import os
from typing import Optional

import numpy as np
import torch
# from torch.utils.data import (
#     Dataset,
#     # DataLoader,
#     # Subset
# )
import torch.nn.functional as F


### These stats are for the dataset 2010-2018 training set
### split along the appereance timestamp of each AR, (training set: january+ march-december 2010-2018)
CHANNEL_MEANS= {"hmi_m": 0.239585, 
                "hmi_bx": 0.130936,
                "hmi_by": -0.311677,
                "hmi_bz": 0.149337,
                "aia_131": 14.1785,
                "aia_171": 331.622,
                "aia_304": 96.9343,
}
CHANNEL_STDS = {"hmi_m": 71.3052,
                "hmi_bx": 112.158,
                "hmi_by": 91.0614,
                "hmi_bz": 80.4695,
                "aia_131": 33.6311,
                "aia_171": 334.207,
                "aia_304": 101.246,
}

#statistics for sign(log1p(pixel values))
CHANNEL_LOG1P_MEANS = {"hmi_m": 0.0146822, 
                     "hmi_bx": 0.00743854,
                     "hmi_by": 0.00395799,
                     "hmi_bz": 0.0100154,
                     "aia131": 2.3504, #preliminary values from 2000 images, not full set
                     "aia171": 5.45158,
                     "aia304": 4.31861,
}
CHANNEL_LOG1P_STDS = {"hmi_m": 2.22226,
                    "hmi_bx": 3.7988,
                    "hmi_by": 3.70826,
                    "hmi_bz": 2.17507,
                    "aia131": 0.786737,
                    "aia171": 0.826634,
                    "aia304": 0.696051,
}

CHANNEL_100th_LOG1P_Means={
    "hmi_m": 0.00175829,
    "hmi_bx": None,
    "hmi_by": None,
    "hmi_bz": 0.0012419,
    "aia131": None,
    "aia171": None,
    "aia304": None,
}

CHANNEL_100th_LOG1P_STDs={
    "hmi_m": 0.291106,
    "hmi_bx": None,
    "hmi_by": None,
    "hmi_bz": 0.291537,
    "aia131": None,
    "aia171": None,
    "aia304": None,
}

CHANNEL_1000th_LOG1P_Means={
    "hmi_m": None,
    "hmi_bx": 0.000136136,
    "hmi_by": -0.000162257,
    "hmi_bz": None,
    "aia131": None,
    "aia171": None,
    "aia304": None,
}

CHANNEL_1000th_LOG1P_STDs={
    "hmi_m": None,
    "hmi_bx": 0.0935551,
    "hmi_by": 0.0788707,
    "hmi_bz": None,
    "aia131": None,
    "aia171": None,
    "aia304": None,
}

CUSTOM_RESCALE_LOG1P_Z_NORM_CHANNELS = {
    "hmi_los": 1e-2,  # rescale HMI LOS channels by 10^-2 before log1p
    "hmi_transverse": 1e-3,  # rescale HMI transverse channels by 10^-3 before log1p
}


DEFAULT_NOISE_LOS = 10.0
DEFAULT_NOISE_TRANSVERSE = 100.0

NOISE_LEVEL_DEFAULTS = {
    "hmi_los": 0.025, #0.05?
    "hmi_transverse": 0.025,
    "aia": 0.1,
}

def get_noise_level_for_channel(channel: str) -> float:
    if channel == "hmi_m" or channel == "hmi_bz":
        return NOISE_LEVEL_DEFAULTS["hmi_los"]
    elif channel == "hmi_bx" or channel == "hmi_by":
        return NOISE_LEVEL_DEFAULTS["hmi_transverse"]
    elif channel in ["aia131", "aia171", "aia304"]:
        return NOISE_LEVEL_DEFAULTS["aia"]
    else:
        raise ValueError(f"No default noise level specified for channel {channel}. Please add an entry to NOISE_LEVEL_DEFAULTS or specify a noise level via the --gaussian-noise argument.")



def apply_z_norm(
    image: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Apply per-channel z-score normalization using pre-computed global statistics.

    Args:
        image: (C, H, W) float tensor
        mean:  (C,) tensor of per-channel means
        std:   (C,) tensor of per-channel standard deviations
        eps:   prevents division by zero for near-zero std channels

    Returns:
        Normalized (C, H, W) tensor.
    """
    mean = mean.view(-1, 1, 1).to(image)
    std = std.view(-1, 1, 1).to(image)
    return (image - mean) / (std + eps)



# ---------------------------------------------------------------------------
# Per-image normalizations (single channel)
# ---------------------------------------------------------------------------


def hist_norm_on_channel_image(channel_image: torch.Tensor | np.ndarray) -> torch.Tensor:
    """
    Histogram equalization for a single-channel image tensor.

    Maps pixel values to a uniform distribution over [0, 1] via rank-based mapping.
    NaN/Inf values are zeroed before ranking.

    Args:
        channel_image: (H, W) or (1, H, W) float tensor

    Returns:
        Normalized tensor of the same shape with values in [0, 1].
    """
    #print("Applying histogram normalization to channel image.")
    mode = "torch"
    if isinstance(channel_image, np.ndarray):
        channel_image = torch.from_numpy(channel_image)
        mode = "numpy"
    orig_shape = channel_image.shape
    flat = channel_image.reshape(-1).numpy().astype(np.float32)
    flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)

    sorted_idx = np.argsort(flat, kind="stable")
    rank = np.empty_like(sorted_idx)
    rank[sorted_idx] = np.arange(len(flat))

    normalized = rank.astype(np.float32) / max(len(flat) - 1, 1)
    normalized_reshaped = normalized.reshape(orig_shape)
    if mode == "torch":
        return torch.from_numpy(normalized_reshaped)
    return normalized_reshaped


def log1p_norm_single_channel(
    image: torch.Tensor | np.ndarray,
    lin_scale_factor: float |None = None,
    z_norm: bool = False,
    channel_mean: Optional[float] = None,
    channel_std: Optional[float] = None,
    epsilon_for_z_norm: float = 1e-8,
    print_m: bool = False,
) -> torch.Tensor:
    """
    Log normalization for non-negative single-channel images (e.g. EUV channels).

    Computes log1p(x). Suitable for channels with a large positive dynamic range
        Optionally does:
                    a) linear rescale before applying log1p->lin_scale_factor
                    b)z-normalization after appling log1p(optional give channel statistics before), 
                    otherwise computed per image.

    Args:
        image:  (H, W) or (1, H, W) float tensor — expected non-negative
        eps:    small constant to prevent log(0)
        clamp:  if set, log values are clamped to (-inf, clamp]
        z_norm: if True, apply zero-mean unit-variance normalization after log transform
        channel_mean: optional pre-computed mean for z-norm; if None, computed from the log-transformed image
        channel_std: optional pre-computed std for z-norm; if None, computed from the log-transformed image
        epsilon_for_z_norm: small constant to prevent division by zero in z-norm

    Returns:
        Log-normalized tensor of the same shape.
    """
    mode = "torch"
    if isinstance(image, np.ndarray):
        image = torch.from_numpy(image)
        mode = "numpy"
    abs_image = torch.abs(image)
    scaled = abs_image * lin_scale_factor if lin_scale_factor is not None else abs_image
    result = torch.sgn(image) * torch.log1p(scaled)
    if print_m:
        print(f"Applied log1p transform with lin_scale_factor={lin_scale_factor}.")

    if z_norm:
        mean = channel_mean if channel_mean is not None else result.mean()
        std = channel_std if channel_std is not None else result.std()
        result = (result - mean) / (std + epsilon_for_z_norm)
        if print_m:
            print(f"Also Applied z-score normalization with mean={mean:.4f}, std={std:.4f}, epsilon={epsilon_for_z_norm}.")
   
    if mode == "numpy":
        return result.numpy()
    return result



def clamp_and_rescale_hmi_channel(hmi_channel: torch.Tensor | np.ndarray, 
    clamp_value: float =300.0, 
    print_m: bool = False,
    ) -> torch.Tensor:
        """Clamps extreme pixel values in HMI channels to a specified range and then rescales to [-1, 1]."""
        mode = "torch"
        if isinstance(hmi_channel, np.ndarray):
            hmi_channel = torch.from_numpy(hmi_channel)
            mode = "numpy"

        clamped = hmi_channel.clamp(-clamp_value, clamp_value)
        rescaled = clamped / clamp_value
        if print_m:
            print(f"Applied clamp and rescale to HMI channel with clamp_value={clamp_value}.")
        if mode == "numpy":
            return rescaled.numpy()
        return rescaled



def apply_additive_noise_standardization_to_channel_image(
    image: torch.Tensor | np.ndarray,
    channel_name: str,
    noise_los: float = DEFAULT_NOISE_LOS,
    noise_transverse: float = DEFAULT_NOISE_TRANSVERSE,
    print_m: bool = False,
) -> dict:
    """Standardize channel pixel values

    For each HMI channel the effective std is:
        sigma_eff = sqrt(sigma_noise^2 + sigma_distr^2)
    where sigma_distr and the channel mean are loaded from CHANNEL_MEANS / CHANNEL_STDS
    just applies std z-norm to EUV-images, where the noise is assumed to be negligible


    Args:
        image:           Input image tensor.
        channel_name:   Channel name.


    Returns:
        New image with transformed bin_edges, mean, and std.
    """

    if channel_name in ("hmi_m", "hmi_bz"):
        sigma_noise = noise_los
    elif channel_name in ("hmi_bx", "hmi_by"):
        sigma_noise = noise_transverse
    else:
        sigma_noise = 0.0 #euv/aia channels, assume noise is negligible

    sigma_distr = float(CHANNEL_STDS[channel_name])
    sigma_eff = np.sqrt(sigma_noise ** 2 + sigma_distr ** 2)
    ch_mean = float(CHANNEL_MEANS[channel_name])

    image = (image - ch_mean) / sigma_eff

    if print_m:
        print(
            f"  {channel_name}: mean={ch_mean}, sigma_distr={sigma_distr:.4g}, "
            f"sigma_noise={sigma_noise}, sigma_eff={sigma_eff:.4g}",
            flush=True,
    )

    return image


def get_custom_rescale_mean_for_channel(ch: str) -> float:
    """Rescale custom before log1p to squish noisy range.
    Returns mean,  for the given channel."""
    if ch in ["hmi_m", "hmi_bz"]:
        return CHANNEL_100th_LOG1P_Means[ch]#, CHANNEL_100th_LOG1P_STDs[ch] 
    elif ch in ["hmi_bx", "hmi_by"]:
        return CHANNEL_1000th_LOG1P_Means[ch]#, CHANNEL_1000th_LOG1P_STDs[ch]
    else:
        return CHANNEL_LOG1P_MEANS[ch]#, CHANNEL_LOG1P_STDS[ch]

def get_custom_rescale_std_for_channel(ch: str) -> float:
    """Rescale custom before log1p to squish noisy range.
    Returns mean, std as a tuple (mean, std) for the given channel."""
    if ch in ["hmi_m", "hmi_bz"]:
        return CHANNEL_100th_LOG1P_STDs[ch] 
    elif ch in ["hmi_bx", "hmi_by"]:
        return  CHANNEL_1000th_LOG1P_STDs[ch]
    else:
        return  CHANNEL_LOG1P_STDS[ch]


def get_custom_rescale_factor_for_channel(ch: str) -> float:
    """returns the custom rescaling factor to apply to a channel before log1p in the custom log1p + z-norm method"""
    if ch in ("hmi_m", "hmi_bz"):
        return CUSTOM_RESCALE_LOG1P_Z_NORM_CHANNELS.get("hmi_los", 1.0)
    elif ch in ("hmi_bx", "hmi_by"):
        return CUSTOM_RESCALE_LOG1P_Z_NORM_CHANNELS.get("hmi_transverse", 1.0)
    else:
        return 1.0

    




####----------------------Cutouts/Crops/Pads for variable-size images----------------------####

def get_cutout_max_unsigned_flux(hmi_m_image: torch.Tensor, cutout_size: int = 512) -> tuple[int, int]:
    """
    Image is bigger than cutout size,
    decide which cutout to use based on which has the largest unsigned flux.
    Unsigned flux is the sum of absolute pixel values in the cutout(hmi_m channel).

    Args:
        hmi_m_image: ( H, W) tensor

    Returns:
        max_x, max_y: Extract coordinates for the crop location(top-left corner) of the cutout with the largest unsigned flux.
    """
    # Add batch and channel dimensions for conv2d: (1, 1, H, W)
    img_abs = torch.abs(hmi_m_image).unsqueeze(0).unsqueeze(0).float()
    
    # A convolution with a kernel of '1's computes the sum of the window
    weight = torch.ones((1, 1, cutout_size, cutout_size), dtype=img_abs.dtype, device=img_abs.device)
    
    # Calculate sums for all boxes strided by cutout_size
    flux_sums = F.conv2d(img_abs, weight, stride=cutout_size)
    
    # Find the flat index of the maximum sum
    max_idx = torch.argmax(flux_sums.view(-1))
    
    # Convert flat index back to 2D grid coordinates
    out_w = flux_sums.shape[-1]
    max_y = int((max_idx // out_w).item() * cutout_size)
    max_x = int((max_idx % out_w).item() * cutout_size)
    
    return max_x, max_y


def crop_or_pad_to_fixed_size(image: torch.Tensor, target_size: int = 512) -> torch.Tensor:
    """Crop or zero-pad an image to a fixed size (target_size x target_size) while keeping the original image centered.
       If the image is larger than target_size in either dimension, it will be cropped based on max unsigned flux.
       If the image is smaller than target_size in either dimension, it will be zero-padded.
       Assume first channel is hmi_m and use it to decide the crop location based on max unsigned flux if cropping is needed.
    Args:
        image: (C, H, W) tensor
        target_size: desired output size (target_size x target_size)
    """
    # Pad any dimension that is smaller than target_size
    image = zero_pad_to_fixed_size(image, target_size=target_size)
    
    C, H, W = image.shape
    # Crop any dimension that is larger than target_size
    if H > target_size or W > target_size:
        max_x, max_y = get_cutout_max_unsigned_flux(image[0], cutout_size=target_size)
        image = image[:, max_y : max_y + target_size, max_x : max_x + target_size]
        
    return image


def zero_pad_to_fixed_size(image: torch.Tensor, target_size: int = 512) -> torch.Tensor:
    """ Zero-pad an image up to a fixed size (target_size x target_size) while keeping the original image centered.
        Only pads dimensions that are strictly smaller than the target_size.

    Args:        
        image: (C, H, W) tensor
        target_size: desired output size (target_size x target_size)
    """
    C, H, W = image.shape
    
    pad_h = max(0, target_size - H)
    pad_w = max(0, target_size - W)
    
    if pad_h == 0 and pad_w == 0:
        return image

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    padding = (pad_left, pad_right, pad_top, pad_bottom)  # (left, right, top, bottom)
    padded_image = torch.nn.functional.pad(image, padding)
    return padded_image



def _normalize_custom_rescale_log1p_z_norm(image: torch.Tensor, channel_list: list, epsilon: float = 1e-8) -> torch.Tensor:
        """applies custom rescaling + log1p + z-score normalization to all channels using pre-computed global means and stds
        Uses factor 10e-2 for HMI_LOS, 10e-3 for HMI_transverse, and 1.0 for AIA channels, applied before log1p to squish the noisy range of HMI channels and allow for better normalization;
        all parameteters are loaded as tensors to ensure they are on the same device as the image and can be applied in a vectorized way
        
        returns rescaled image across all channels, with log1p and z-norm applied using the provided means and stds for each channel
        """
        
        scale_factors = torch.tensor(
            [get_custom_rescale_factor_for_channel(ch) for ch in channel_list],
            dtype=image.dtype,
            device=image.device,
        ).view(-1, 1, 1)  # (C, 1, 1) — broadcasts over H and W
        means = torch.tensor([get_custom_rescale_mean_for_channel(ch) for ch in channel_list], 
            dtype=image.dtype,
            device=image.device
            ).view(-1, 1, 1)
        stds = torch.tensor([get_custom_rescale_std_for_channel(ch) for ch in channel_list],
            dtype=image.dtype, 
            device=image.device
            ).view(-1, 1, 1)


        scaled = torch.abs(image) * scale_factors
        signed_log = torch.sgn(image) * torch.log1p(scaled)
        return (signed_log - means) / (stds + epsilon)

"""
plot_aarp.py
------------------
Visualize one AARP .h5 record created by AARPs/get_aarps.py.

The script:
  1. Loads all channel datasets from the .h5 file.
  2. Reads saved cutout coordinates from file attributes.
  3. Plots all channels in one figure with subplots.
  4. Overlays the original (unpadded) cutout rectangle on each subplot.

Usage
-----
    uv run python AARPs/plot_aarp.py AARPs/AARPs_output/2012/03/SHARP_1449_20120306_2300.h5
    uv run python AARPs/plot_aarp.py <aarp_file.h5> -o my_plot.png
"""

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional

from surya.utils.visualization_utils import CHANNEL_COLORMAPS, compute_vmin_vmax
from dataloader.normalization import (
    # apply_z_norm,
    log1p_norm_single_channel,
    clamp_and_rescale_hmi_channel,
    hist_norm_on_channel_image,
)
from dataloader.paths import DATA_ROOT, REPO_ROOT


DEFAULT_OUTPUT_DIR = (REPO_ROOT / "data_visualization/AARPs_output")
DEFAULT_AARP_ROOT = (DATA_ROOT / "AARPs")
ZERO_OUT_HMI_DEFAULTS = {"los": 10, "transverse": 100}


def _resolve_aarp_path(
    sharp_num: str,
    timestamp: str,
    aarp_root: str | Path = DEFAULT_AARP_ROOT,
) -> Path:
    """Resolve an AARP .h5 path from a SHARP number and a yyyymmdd_hhmm timestamp.

    e.g. sharp_num=1449, timestamp=20120308_1100 ->
    <aarp_root>/2012/03/1449/SHARP_1449_20120308_1100.h5
    """
    try:
        date_part, time_part = timestamp.split("_")
        year, month = date_part[:4], date_part[4:6]
        if len(date_part) != 8 or len(time_part) != 4:
            raise ValueError
    except ValueError:
        raise ValueError(
            f"Timestamp {timestamp!r} is not in the expected format yyyymmdd_hhmm."
        )

    aarp_root = Path(aarp_root)
    path = (
        aarp_root
        / year
        / month
        / str(sharp_num)
        / f"SHARP_{sharp_num}_{timestamp}.h5"
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find AARP file for SHARP {sharp_num} at {timestamp}: {path}"
        )
    return path


#these defaults are for:
#hmi; clamp to +-300, then rescale to [0,1].
# For AIA EUV channels, just apply log1p normalization. Then z-norm

def zero_out_level_for_channel(channel: str) -> float:
    if channel == "hmi_m" or channel == "hmi_bz":
        return ZERO_OUT_HMI_DEFAULTS["los"]
    elif channel == "hmi_bx" or channel == "hmi_by":
        return ZERO_OUT_HMI_DEFAULTS["transverse"]
    elif "aia" in channel:
        return 0.0  # default is to not zero out any AIA pixels
    else:
       raise ValueError(f"No default zero-out threshold specified for channel {channel}. Please add an entry to ZERO_OUT_HMI_DEFAULTS or specify a threshold via the --zero-out-hmi argument.")


def _channel_sort_key(channel: str) -> tuple[int, str]:
    """Keep HMI first, then AIA channels in ascending wavelength-like order."""
    if channel.startswith("hmi"):
        return (0, channel)
    if channel.startswith("aia"):
        digits = "".join(ch for ch in channel if ch.isdigit())
        return (1, digits)
    return (2, channel)


def _get_norm(channel: str, data: np.ndarray) -> mcolors.Normalize:
    """Use similar display conventions as sharps/check_alignment.py."""
    # if "hmi" in channel:
    #     return mcolors.Normalize(vmin=-300, vmax=300)
    vmin, vmax = compute_vmin_vmax(data)  # default = 99 percentile
    return mcolors.Normalize(vmin=vmin, vmax=vmax)


def _infer_output_path(
    input_path: Path,
    output: str | None,
    zero_out_hmi: bool = False,
    gaussian_noise: bool = False,
    channel_normalization: str = "none",
) -> Path:
    if output:
        return Path(output)
    suffix = "_plot.png"
    if zero_out_hmi:
        suffix = "_plot_zero_out_hmi.png"
    elif gaussian_noise:
        suffix = "_plot_noisy_hmi_gaussian_noise.png"
    if channel_normalization != "none":
        suffix = suffix.replace(".png", f"_{channel_normalization}.png")

    return (
        DEFAULT_OUTPUT_DIR
        / input_path.with_suffix("").with_name(input_path.stem + suffix).name
    )
    # return input_path.with_suffix("").with_name(input_path.stem + "_plot.png")


def _read_aarp(aarp_path: Path) -> tuple[dict[str, np.ndarray], dict]:
    if not aarp_path.exists():
        raise FileNotFoundError(f"AARP file not found: {aarp_path}")

    with h5py.File(aarp_path, "r") as f:
        channels = sorted(list(f.keys()), key=_channel_sort_key)
        print(f"Channels found in AARP file: {channels}")
        if not channels:
            raise ValueError(f"No channel datasets found in {aarp_path}")

        data = {ch: f[ch][()] for ch in channels}
        attrs = {k: f.attrs[k] for k in f.attrs.keys()}

    return data, attrs


def _draw_channel(
    ax,
    img: np.ndarray,
    ch: str,
    rect_x: int | None,
    rect_y: int | None,
    rect_w: int | None,
    rect_h: int | None,
    zero_threshold: int | None = None,
    gaussian_noise_level: Optional[float] = None, #only for labelling
    colorbar: bool = True,
) -> None:
    """Draw one channel image on the given axis with appropriate colormap, normalization, 
        and optional original cutout rectangle and extra gaussian noise."""
    cmap = CHANNEL_COLORMAPS.get(ch, "gray")
    norm = _get_norm(ch, img)

    if gaussian_noise_level is not None:    
        scale = get_noise_level_for_channel(ch)
        noise = np.random.normal(loc=0.0, scale=scale, size=img.shape)
        img = img + noise
        print(f"Added Gaussian noise with std={scale} to channel {ch}.")

    ax.imshow(img, origin="lower", interpolation="nearest", cmap=cmap, norm=norm)
    if rect_x is not None:
        rect = mpatches.Rectangle(
            (rect_x, rect_y),
            rect_w,
            rect_h,
            linewidth=1.8,
            edgecolor="cyan",
            facecolor="none",
            linestyle="--",
            label="Original cutout",
        )
        ax.add_patch(rect)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.7)
    
    title = f"{ch.upper()} ({img.shape[1]}x{img.shape[0]})"
    if zero_threshold is not None:
        title += f" | Zeroed out pixels |v| < {zero_threshold}"
    if gaussian_noise_level is not None:
        title += f" | Gaussian noise (std={gaussian_noise_level})"
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x [pixel]", fontsize=9)
    ax.set_ylabel("y [pixel]", fontsize=9)

    colorbar = plt.colorbar(
        mappable=plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )
    colorbar.ax.tick_params(labelsize=8)
    # ax._colorbars(fraction=0.046, pad=0.04)


def _plot_layout_with_gaussian_noise(
    data_by_channel: dict,
    channels: list,
    attrs: dict,
    rect_x: int | None,
    rect_y: int | None,
    rect_w: int | None,
    rect_h: int | None,
    #gaussian_noise: bool = False,
    colorbar: bool = True,
):
    """Four-row layout: HMI original | HMI denoised | AIA channels. | AIA denoised channels."""
    hmi_channels = [ch for ch in channels if ch.startswith("hmi")]
    aia_channels = [ch for ch in channels if ch.startswith("aia")]

    n_cols = max(len(hmi_channels), len(aia_channels), 1)
    fig_w = 5.2 * n_cols
    fig_h = 3.5 * 4
    fig, axes = plt.subplots(4, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    fig.subplots_adjust(hspace=0.35, top=0.885)

    #if gaussian_noise:
    row_labels = ["HMI (original)", "HMI (+gaussian noise)", "AIA (EUV original)", "AIA (+gaussian noise)"]
    for r, label in enumerate(row_labels):
        axes[r][0].set_ylabel(label, fontsize=11, labelpad=40, rotation=90, va="center")

    for c, ch in enumerate(hmi_channels):
        img = data_by_channel[ch]
        #original image
        _draw_channel(axes[0][c], img, ch, rect_x, rect_y, rect_w, rect_h)
        # noisy image
        _draw_channel(
            axes[1][c],
            img,
            ch,
            rect_x,
            rect_y,
            rect_w,
            rect_h,
            gaussian_noise_level=get_noise_level_for_channel(ch) #only for label,
        )

    for c in range(len(hmi_channels), n_cols):
        axes[0][c].axis("off")
        axes[1][c].axis("off")

    for c, ch in enumerate(aia_channels):
        #original image
        img = data_by_channel[ch]
        _draw_channel(axes[2][c], img, ch, rect_x, rect_y, rect_w, rect_h)
        #noisy image
        _draw_channel(
            axes[3][c],
            img,
            ch,
            rect_x,
            rect_y,
            rect_w,
            rect_h,
            gaussian_noise_level=get_noise_level_for_channel(ch) #only for label,
        )

    for c in range(len(aia_channels), n_cols):
        axes[2][c].axis("off")
        axes[3][c].axis("off")

    return fig, axes


def plot_aarp_file(
    aarp_path: str | Path,
    output: str | None = None,
    zero_out_hmi: bool=False,
    gaussian_noise: bool = False,
    channel_normalization: str = "none",
    colorbar: bool = True,
    original_cutout_rect: bool = False,
) -> Path:
    """Create a multi-panel channel plot from one AARP .h5 file."""
    aarp_path = Path(aarp_path)
    data_by_channel, attrs = _read_aarp(aarp_path)
    if zero_out_hmi:
        for ch in data_by_channel:
            img = data_by_channel[ch]
            threshold = zero_out_level_for_channel(ch)
            data_by_channel[ch] = np.where(
                np.abs(img) < threshold, 0, img
            )
            print(
                f"Zeroed out pixels with |value| < {threshold} in channel {ch}."
            )

    if channel_normalization == "clamp_hmi_log_aia_euv":
        print(f"Applying channel normalization: {channel_normalization}")
        for ch, img in data_by_channel.items():
            if "hmi" in ch:
                data_by_channel[ch] = clamp_and_rescale_hmi_channel(img)

            elif "aia" in ch:
                data_by_channel[ch] = log1p_norm_single_channel(img)
            else:
                raise ValueError(
                    f"Unexpected channel name {ch} for normalization method {channel_normalization}."
                )
        print(
            "Applied clamp and rescale to HMI channels and log1p normalization to AIA EUV channels."
        )
    elif channel_normalization == "hist_norm":
        for ch, img in data_by_channel.items():
            data_by_channel[ch] = hist_norm_on_channel_image(img)
        print("Applied histogram normalization to all channels.")

    elif channel_normalization == "none":
        print("No channel normalization applied.")
    else:
        raise NotImplementedError(
            f"Channel normalization method {channel_normalization} not implemented yet. Available options: 'none', 'clamp_hmi_log_aia_euv',       "
        )

        # sgn_log1p+z_norm":
    required = ["x1", "y1", "x2", "y2", "x1_pad", "y1_pad", "x2_pad", "y2_pad"]
    missing = [k for k in required if k not in attrs]
    if missing:
        raise ValueError(f"Missing required attributes in AARP file: {missing}")

    x1 = int(attrs["x1"])
    y1 = int(attrs["y1"])
    x2 = int(attrs["x2"])
    y2 = int(attrs["y2"])
    x1_pad = int(attrs["x1_pad"])
    y1_pad = int(attrs["y1_pad"])

    if original_cutout_rect:
        print("Overlaying original cutout rectangle on each subplot.")
        # Original (unpadded) box in the padded-cutout coordinate frame.
        rect_x = x1 - x1_pad
        rect_y = y1 - y1_pad
        rect_w = x2 - x1
        rect_h = y2 - y1
    else:
        rect_x = rect_y = rect_w = rect_h = None  # dummy values; won't be plotted

    channels = list(data_by_channel.keys())
    sharp_num = attrs.get("sharp_num", "?")
    timestamp = attrs.get("timestamp", "?")

    if zero_out_hmi and gaussian_noise:
        raise ValueError(
            "Cannot specify both --zero-out-hmi and --noise-level at the same time."
        )

    elif gaussian_noise:
        fig, axes = _plot_layout_with_gaussian_noise(
            data_by_channel,
            channels,
            attrs,
            rect_x,
            rect_y,
            rect_w,
            rect_h,
            # gaussian_noise=True #get applied to some of the images
        )
    else:
        n = len(channels)
        n_cols = min(4, n)
        n_rows = int(np.ceil(n / n_cols))

        fig_w = 5.2 * n_cols
        fig_h = 3.5 * n_rows
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
        fig.subplots_adjust(hspace=0.08, top=0.885)

        for i, ch in enumerate(channels):
            r = i // n_cols
            c = i % n_cols
            ax = axes[r][c]
            img = data_by_channel[ch]
            _draw_channel(ax, img, ch, rect_x, rect_y, rect_w, rect_h)

        for j in range(n, n_rows * n_cols):
            axes[j // n_cols][j % n_cols].axis("off")

    fig.suptitle(
        f"AARP SHARP {sharp_num}  |  {timestamp}\n",
        # f"Original box: ({x1},{y1}) to ({x2},{y2})  |  "
        # f"Padded box: ({attrs['x1_pad']},{attrs['y1_pad']}) to ({attrs['x2_pad']},{attrs['y2_pad']})",
        fontsize=16,
        y=0.85,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925])

    out_path = _infer_output_path(
        aarp_path, output, zero_out_hmi=zero_out_hmi, gaussian_noise=gaussian_noise, channel_normalization=channel_normalization
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot one AARP .h5 file with channel subplots and original cutout overlay."
    )
    parser.add_argument(
        "--aarp_file",
        "-af",
        type=str,
        default=None,
        help="Path to one AARP .h5 file. If omitted, --sharp-num and --timestamp are used "
        "to automatically locate the file under --aarp-root.",
    )
    parser.add_argument(
        "--sharp-num",
        "-sn",
        type=str,
        default="1449",
        help="AARP/SHARP number, e.g. 1449. Used together with --timestamp to locate the "
        "file automatically when --aarp_file is not given.",
    )
    parser.add_argument(
        "--timestamp",
        "-ts",
        type=str,
        default="20120308_1100",
        help="Timestamp in the format yyyymmdd_hhmm, e.g. 20120308_1100. Used together "
        "with --sharp-num to locate the file automatically when --aarp_file is not given.",
    )
    parser.add_argument(
        "--aarp-root",
        type=str,
        default=str(DEFAULT_AARP_ROOT),
        help="Root directory of the AARPs archive, used for automatic file lookup.",
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None, help="Output image path (.png)"
    )
    parser.add_argument(
        "--zero-out-hmi",
        type=bool,
        default=False,
        help="Zero out HMI pixels with |value| < THRESHOLD before plotting (e.g. 10).",
    )
    parser.add_argument(
        "--gaussian-noise",
        action= "store_true",
        help="Add gaussian noise to the data before plotting (e.g. 100).",
    )
    parser.add_argument(
        "--channel-normalization",
        "-cn",
        type=str,
        choices=["none", "clamp_hmi_log1p_z_norm_EUV", "sgn_log1p+z_norm", "hist_norm"],
        default="none",
        help="Apply Normalization method to channels before plotting.",
    )
    parser.add_argument(
        "--colorbar",
        type=bool,
        default=True,
        help="Whether to use different colormaps for different channels (True) or just grayscale (False).",
    )
    parser.add_argument(
        "--original-cutout-rect",
        "-ocr",
        type=bool,
        default=False,
        help="Whether to overlay the original (unpadded) cutout rectangle on each subplot.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    aarp_file = args.aarp_file
    if aarp_file is None:
        aarp_file = _resolve_aarp_path(args.sharp_num, args.timestamp, args.aarp_root)
        print(f"Resolved AARP file for SHARP {args.sharp_num} at {args.timestamp} -> {aarp_file}")
    out = plot_aarp_file(
        aarp_file,
        args.output,
        zero_out_hmi=args.zero_out_hmi,
        gaussian_noise=args.gaussian_noise,
        channel_normalization=args.channel_normalization,
        colorbar=args.colorbar,
        original_cutout_rect=args.original_cutout_rect,
    )
    print(f"Saved plot -> {out}")


if __name__ == "__main__":
    main()

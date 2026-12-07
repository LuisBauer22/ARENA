"""
plot_aggregate_aarp.py
----------------------
Visualize one aggregate-AARP .h5 file created by the ar_aggregate pipeline.

Unlike single-AR AARP files, aggregate files contain multiple SHARP groups
(e.g. ``sharp_104``, ``sharp_107``) under one timestamp, mirroring the
structure expected by ``dataloader/aggregate_dataset.py``.

The script produces a single figure where
  - each ROW is one active region (SHARP group)
  - each COLUMN is one image channel

Usage
-----
    uv run python data_visualization/plot_aggregate_aarp.py \\
        data/tiny_test_datasets/ar_aggregate/2010/08/20100806_1500.h5

    uv run python data_visualization/plot_aggregate_aarp.py <file.h5> -o my_plot.png
    uv run python data_visualization/plot_aggregate_aarp.py <file.h5> --channel-normalization clamp_hmi_log_aia_euv
    uv run python data_visualization/plot_aggregate_aarp.py <file.h5> --original-cutout-rect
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

from surya.utils.visualization_utils import CHANNEL_COLORMAPS, compute_vmin_vmax
from dataloader.normalization import (
    log1p_norm_single_channel,
    clamp_and_rescale_hmi_channel,
    hist_norm_on_channel_image,
)
from dataloader.paths import DATA_ROOT, REPO_ROOT


DEFAULT_OUTPUT_DIR = (REPO_ROOT / "data_visualization/AARPs_output")
AARP_TIMESTAMP_BASE = (DATA_ROOT / "AARPs_by_timestamp")


CHANNEL_SORT_ORDER = ["hmi_m", "hmi_bx", "hmi_by", "hmi_bz", "aia131", "aia171", "aia304"]


def _channel_sort_key(channel: str) -> tuple[int, str]:
    if channel in CHANNEL_SORT_ORDER:
        return (0, str(CHANNEL_SORT_ORDER.index(channel)).zfill(3))
    if channel.startswith("hmi"):
        return (1, channel)
    if channel.startswith("aia"):
        digits = "".join(c for c in channel if c.isdigit())
        return (2, digits.zfill(6))
    return (3, channel)


def _get_norm(channel: str, data: np.ndarray) -> mcolors.Normalize:
    vmin, vmax = compute_vmin_vmax(data)
    return mcolors.Normalize(vmin=vmin, vmax=vmax)


def _draw_channel(
    ax,
    img: np.ndarray,
    ch: str,
    rect_x: int | None,
    rect_y: int | None,
    rect_w: int | None,
    rect_h: int | None,
    title: str | None = None,
    norm: mcolors.Normalize | None = None,
) -> None:
    cmap = CHANNEL_COLORMAPS.get(ch, "gray")
    if norm is None:
        norm = _get_norm(ch, img)
    ax.imshow(img, origin="lower", interpolation="nearest", cmap=cmap, norm=norm)

    if rect_x is not None:
        rect = mpatches.Rectangle(
            (rect_x, rect_y),
            rect_w,
            rect_h,
            linewidth=1.5,
            edgecolor="cyan",
            facecolor="none",
            linestyle="--",
            label="Original cutout",
        )
        ax.add_patch(rect)
        ax.legend(loc="upper right", fontsize=7, framealpha=0.6)

    ax.set_title(title or f"{ch.upper()} ({img.shape[1]}×{img.shape[0]})", fontsize=9)
    ax.set_xlabel("x [px]", fontsize=8)
    ax.set_ylabel("y [px]", fontsize=8)
    ax.tick_params(labelsize=7)

    cb = plt.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )
    cb.ax.tick_params(labelsize=7)


def _apply_normalization(data: dict[str, np.ndarray], method: str) -> dict[str, np.ndarray]:
    if method == "none":
        return data
    if method == "clamp_hmi_log_aia_euv":
        for ch, img in data.items():
            if "hmi" in ch:
                data[ch] = clamp_and_rescale_hmi_channel(img)
            elif "aia" in ch:
                data[ch] = log1p_norm_single_channel(img)
    elif method == "hist_norm":
        for ch, img in data.items():
            data[ch] = hist_norm_on_channel_image(img)
    else:
        raise NotImplementedError(
            f"Normalization method {method!r} not implemented. "
            "Available: 'none', 'clamp_hmi_log_aia_euv', 'hist_norm'."
        )
    return data


def _read_aggregate(h5_path: Path) -> tuple[dict[str, dict], dict, list[str]]:
    """Return per-SHARP data dicts, file-level attrs, and sorted channel list."""
    if not h5_path.exists():
        print(f"Aggregate file not found in dir: {h5_path.parent}")
        raise FileNotFoundError(f"Aggregate file not found:    {h5_path}")

    sharps: dict[str, dict] = {}
    with h5py.File(h5_path, "r") as f:
        file_attrs = {k: f.attrs[k] for k in f.attrs}
        sharp_keys = sorted(k for k in f.keys() if k.startswith("sharp_"))
        if not sharp_keys:
            raise ValueError(f"No sharp_* groups found in {h5_path}")

        all_channels: set[str] = set()
        for key in sharp_keys:
            grp = f[key]
            if not isinstance(grp, h5py.Group):
                continue
            grp_attrs = {k: grp.attrs[k] for k in grp.attrs}
            channel_data = {
                ch: grp[ch][()] for ch in grp.keys() if isinstance(grp[ch], h5py.Dataset)
            }
            all_channels.update(channel_data.keys())
            sharps[key] = {"attrs": grp_attrs, "channels": channel_data}

    channels = sorted(all_channels, key=_channel_sort_key)
    return sharps, file_attrs, channels


def plot_aggregate_file(
    h5_path: str | Path,
    output: str | None = None,
    channel_normalization: str = "none",
    original_cutout_rect: bool = False,
    channels: list[str] | None = None,
) -> Path:
    """Create a multi-row, multi-column channel plot from one aggregate AARP .h5 file.

    Layout: rows = SHARP groups, columns = channels.
    """
    h5_path = Path(h5_path)
    sharps, file_attrs, file_channels = _read_aggregate(h5_path)

    if channels is None:
        channels = sorted(file_channels)

    timestamp = str(file_attrs.get("timestamp", h5_path.stem))
    sharp_keys = sorted(sharps.keys())
    n_sharps = len(sharp_keys)
    n_channels = len(channels)

    print(f"Aggregate file: {h5_path.name}")
    print(f"  Timestamp : {timestamp}")
    print(f"  SHARPs    : {n_sharps}  ({', '.join(sharp_keys)})")
    print(f"  Channels  : {channels}")

    # Apply normalization per SHARP
    for key in sharp_keys:
        sharps[key]["channels"] = _apply_normalization(
            sharps[key]["channels"], channel_normalization
        )

    # Compute one shared norm per channel across all SHARPs so that the
    # colorbar scale is consistent down each column.
    channel_norms: dict[str, mcolors.Normalize] = {}
    for ch in channels:
        all_pixels = [
            sharps[key]["channels"][ch].astype(np.float32)
            for key in sharp_keys
            if ch in sharps[key]["channels"]
        ]
        if all_pixels:
            combined = np.concatenate([a.ravel() for a in all_pixels])
            combined = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
            vmin, vmax = compute_vmin_vmax(combined)
            channel_norms[ch] = mcolors.Normalize(vmin=vmin, vmax=vmax)

    fig_w = 5.0 * n_channels
    fig_h = 4.0 * n_sharps
    fig, axes = plt.subplots(n_sharps, n_channels, figsize=(fig_w, fig_h), squeeze=False)
    fig.subplots_adjust(hspace=0.45, wspace=0.35, top=0.93)

    for r, key in enumerate(sharp_keys):
        grp_data = sharps[key]
        attrs = grp_data["attrs"]
        sharp_num = int(attrs.get("sharp_num", attrs.get("HARPNUM", -1)))

        # Compute rectangle coordinates in padded-frame
        if original_cutout_rect and all(
            k in attrs for k in ("x1", "y1", "x2", "y2", "x1_pad", "y1_pad")
        ):
            rect_x = int(attrs["x1"]) - int(attrs["x1_pad"])
            rect_y = int(attrs["y1"]) - int(attrs["y1_pad"])
            rect_w = int(attrs["x2"]) - int(attrs["x1"])
            rect_h = int(attrs["y2"]) - int(attrs["y1"])
        else:
            rect_x = rect_y = rect_w = rect_h = None

        # Row label — annotated to the left of the first column so it isn't
        # overwritten by _draw_channel's ax.set_ylabel("y [px]").
        axes[r][0].annotate(
            sharp_keys[r],
            xy=(0.0, 0.5),
            xycoords="axes fraction",
            xytext=(-60, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            rotation=90,
        )

        for c, ch in enumerate(channels):
            ax = axes[r][c]
            ch_data = grp_data["channels"]
            if ch in ch_data:
                img = ch_data[ch].astype(np.float32)
                img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
                title = f"{img.shape[1]}×{img.shape[0]} px"
            else:
                # Channel absent for this SHARP — show blank panel
                ax.axis("off")
                ax.set_title("(missing)", fontsize=9)
                continue

            _draw_channel(
                ax, img, ch, rect_x, rect_y, rect_w, rect_h,
                title=title, norm=channel_norms.get(ch),
            )

            # Column header — only on the first row
            if r == 0:
                ax.annotate(
                    ch.upper(),
                    xy=(0.5, 1.0),
                    xycoords="axes fraction",
                    xytext=(0, 28),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=12,
                    fontweight="bold",
                )

    fig.suptitle(
        f"Aggregate AARP  |  {timestamp}"
        + (f"\nNormalization: {channel_normalization}" if channel_normalization != "none" else ""),
        fontsize=14,
        y=0.97,
    )

    out_path = _infer_output_path(h5_path, output, channel_normalization)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")
    return out_path


def _resolve_timestamp_path(timestamp: str) -> Path:
    """Convert a timestamp string 'yyyymmdd_hh_mm' to its aggregate HDF5 path.

    Example: '20100806_15_00' -> $BZ_DATA_ROOT/AARPs_by_timestamp/2010/08/20100806_15_00.h5
    """
    ts = timestamp.strip()
    if len(ts) < 8 or not ts[:8].isdigit():
        raise ValueError(
            f"Timestamp {ts!r} must start with 8 digits (yyyymmdd), e.g. '20100806_15_00'."
        )
    year = ts[:4]
    month = ts[4:6]
    return AARP_TIMESTAMP_BASE / year / month / f"{ts}.h5"


def _infer_output_path(
    h5_path: Path, output: str | None, channel_normalization: str
) -> Path:
    if output:
        return Path(output)
    stem = h5_path.stem
    suffix = "_aggregate_plot"
    if channel_normalization != "none":
        suffix += f"_{channel_normalization}"
    suffix += ".png"
    year_month = h5_path.parts[-3:-1]  # e.g. ('2010', '08')
    return DEFAULT_OUTPUT_DIR / Path(*year_month) / (stem + suffix)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot one aggregate AARP .h5 file (multiple SHARPs per timestamp)."
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--timestamp",
        "-t",
        type=str,
        default=None,
        help=(
            "Timestamp in the format 'yyyymmdd_hh_mm' (e.g. '20100806_15_00'). "
            "Resolves to %(base)s/<yyyy>/<mm>/<timestamp>.h5."
        )
        % {"base": AARP_TIMESTAMP_BASE},
    )
    src.add_argument(
        "--h5_file",
        "-f",
        type=str,
        default=None,
        help="Explicit path to an aggregate .h5 file.",
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None, help="Output image path (.png)."
    )
    parser.add_argument(
        "--channel-normalization",
        "-cn",
        type=str,
        choices=["none", "clamp_hmi_log_aia_euv", "hist_norm",],
        default="none",
        help="Normalization to apply to channels before plotting.",
    )
    parser.add_argument(
        "--channels", "-c", type=str, action="append", default=["hmi_m",], help="Channel(s) to plot."
    )
    parser.add_argument(
        "--original-cutout-rect",
        "-ocr",
        action="store_true",
        help="Overlay the original (unpadded) cutout rectangle on each subplot.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.timestamp is not None:
        h5_path = _resolve_timestamp_path(args.timestamp)
        print(f"Resolved timestamp {args.timestamp!r} -> {h5_path}")
    elif args.h5_file is not None:
        h5_path = Path(args.h5_file)
    else:
        # fall back to the tiny test file for quick sanity checks
        h5_path = REPO_ROOT / "data/tiny_test_datasets/ar_aggregate/2010/08/20100806_1500.h5"
        print(f"No input specified — using default test file: {h5_path}")

    plot_aggregate_file(
        h5_path,
        output=args.output,
        channel_normalization=args.channel_normalization,
        original_cutout_rect=args.original_cutout_rect,
        channels=args.channels,
    )


if __name__ == "__main__":
    main()

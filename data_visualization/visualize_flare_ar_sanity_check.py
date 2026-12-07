"""Sanity-check one flare AR sample before and after the dataloader transform.

This script does two things for a single sample selected from a per-HARP index
directory:
  1. Reads the original HDF5 cutout and plots it using the same plotting
     conventions as ``plot_aarp.py``.
  2. Pulls the transformed tensor from the lower-level ``ARDataset`` path used
     by ``FlareARDataset`` and plots the resized tensor for the same sample.

The goal is to quickly verify that the raw file and the dataloader output have
the expected channel order, shape, and cutout alignment.

Usage
-----
    uv run python data_visualization/visualize_flare_ar_sanity_check.py \
        --index-dir index_files/TINIER_TEST_flare_ar_24h_lookahead \
        --sample-index 0

    uv run python data_visualization/visualize_flare_ar_sanity_check.py \
        --index-dir index_files/TINIER_TEST_flare_ar_24h_lookahead \
        --harp-id 12
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from dataloader.flare_ar_dataset import DEFAULT_CHANNELS, FlareARDataset
from dataloader.transforms import no_norm_resize_transform
from data_visualization.plot_aarp import (
    CHANNEL_COLORMAPS,
    _channel_sort_key,
    _get_norm,
    _read_aarp,
)
from dataloader.paths import DATA_ROOT, REPO_ROOT


DEFAULT_INDEX_DIR = (REPO_ROOT / "data/index_files/TINIER_TEST_flare_ar_24h_lookahead")
DEFAULT_AARP_BASE = (DATA_ROOT / "AARPs")
DEFAULT_OUTPUT_DIR = (REPO_ROOT / "data_visualization/AARP_sanity_checks")


def _parse_channels(value: str | None) -> list[str] | None:
    if value is None:
        return None
    channels = [channel.strip() for channel in value.split(",") if channel.strip()]
    return channels or None


def _select_sample(
    dataset: FlareARDataset,
    sample_index: int | None,
    harp_id: int | None,
    timestamp: str | None,
) -> int:
    if sample_index is not None:
        if sample_index < 0 or sample_index >= len(dataset):
            raise IndexError(
                f"sample-index {sample_index} is out of range for dataset length {len(dataset)}"
            )
        return sample_index

    mask = np.ones(len(dataset.df), dtype=bool)
    if harp_id is not None:
        mask &= dataset.df["harp_id"].to_numpy() == harp_id
    if timestamp is not None:
        mask &= dataset.df["timestamp"].astype(str).to_numpy() == timestamp

    matches = np.flatnonzero(mask)
    if len(matches) == 0:
        raise ValueError(
            "No sample matched the requested harp-id and timestamp filters"
        )
    return int(matches[0])


def _build_channel_dict(
    array_stack: np.ndarray, channels: list[str]
) -> dict[str, np.ndarray]:
    return {channel: array_stack[i] for i, channel in enumerate(channels)}


def _plot_channel_grid(
    data_by_channel: dict[str, np.ndarray],
    attrs: dict,
    output_path: Path,
    title: str,
    source_shape: tuple[int, int] | None = None,
) -> None:
    channels = sorted(data_by_channel.keys(), key=_channel_sort_key)
    n_channels = len(channels)
    if n_channels == 0:
        raise ValueError("No channels available to plot")

    n_cols = min(4, n_channels)
    n_rows = int(np.ceil(n_channels / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5.2 * n_cols, 3.5 * n_rows), squeeze=False
    )
    fig.subplots_adjust(hspace=0.08, top=0.885)

    required = ["x1", "y1", "x2", "y2", "x1_pad", "y1_pad"]
    missing = [key for key in required if key not in attrs]
    if missing:
        raise ValueError(f"Missing required attributes in AARP file: {missing}")

    x1 = int(attrs["x1"])
    y1 = int(attrs["y1"])
    x2 = int(attrs["x2"])
    y2 = int(attrs["y2"])
    x1_pad = int(attrs["x1_pad"])
    y1_pad = int(attrs["y1_pad"])

    rect_x = x1 - x1_pad
    rect_y = y1 - y1_pad
    rect_w = x2 - x1
    rect_h = y2 - y1

    display_h, display_w = next(iter(data_by_channel.values())).shape
    if source_shape is None:
        source_h, source_w = display_h, display_w
    else:
        source_h, source_w = source_shape

    x_scale = display_w / max(source_w, 1)
    y_scale = display_h / max(source_h, 1)

    for i, channel in enumerate(channels):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row][col]
        image = data_by_channel[channel]

        cmap = CHANNEL_COLORMAPS.get(channel, "gray")
        norm = _get_norm(channel, image)
        ax.imshow(image, origin="lower", interpolation="nearest", cmap=cmap, norm=norm)

        rect = mpatches.Rectangle(
            (rect_x * x_scale, rect_y * y_scale),
            rect_w * x_scale,
            rect_h * y_scale,
            linewidth=1.8,
            edgecolor="cyan",
            facecolor="none",
            linestyle="--",
            label="Original cutout",
        )
        ax.add_patch(rect)

        ax.set_title(
            f"{channel.upper()} ({image.shape[1]}x{image.shape[0]})", fontsize=10
        )
        ax.set_xlabel("x [pixel]", fontsize=9)
        ax.set_ylabel("y [pixel]", fontsize=9)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.7)

    for i in range(n_channels, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row][col].axis("off")

    fig.suptitle(title, fontsize=15, y=0.85)
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_raw_sample(h5_path: Path, output_path: Path) -> None:
    raw_by_channel, attrs = _read_aarp(h5_path)
    _plot_channel_grid(
        raw_by_channel,
        attrs,
        output_path,
        title=f"Raw AARP sample: {h5_path.name}",
    )


def _plot_transformed_sample(
    dataset: FlareARDataset, sample_index: int, output_path: Path
) -> None:
    image, meta = dataset._ar_dataset[sample_index]
    row = dataset.df.iloc[sample_index]
    h5_path = Path(row["abs_h5_path"])
    raw_by_channel, attrs = _read_aarp(h5_path)

    transformed_by_channel = _build_channel_dict(image.cpu().numpy(), dataset.channels)
    source_shape = next(iter(raw_by_channel.values())).shape
    _plot_channel_grid(
        transformed_by_channel,
        attrs,
        output_path,
        title=(
            f"Transformed dataloader sample: harp {meta.get('sharp_num', '?')} | "
            f"{meta.get('timestamp', row['timestamp'])} | {h5_path.name}"
        ),
        source_shape=source_shape,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot one flare AR sample before and after the dataloader transform."
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default=str(DEFAULT_INDEX_DIR),
        help="Directory with per-HARP CSVs",
    )
    parser.add_argument(
        "--aarp-base",
        type=str,
        default=str(DEFAULT_AARP_BASE),
        help="Root directory that contains the HDF5 cutouts",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for the generated PNG files",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=None,
        help="Global sample index into the flattened dataset",
    )
    parser.add_argument(
        "--harp-id", type=int, default=None, help="Optional HARP id filter"
    )
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
        help="Optional exact timestamp filter, e.g. '2010-05-13 01:00:00'",
    )
    parser.add_argument(
        "--channels",
        type=str,
        default=",".join(DEFAULT_CHANNELS),
        help="Comma-separated channel list",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Resize target for the dataloader image",
    )
    parser.add_argument(
        "--skip-raw", action="store_true", help="Skip saving the raw AARP plot"
    )
    parser.add_argument(
        "--skip-transformed",
        action="store_true",
        help="Skip saving the transformed dataloader plot",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    channels = _parse_channels(args.channels)
    if isinstance(args.image_format, int):
        transform = no_norm_resize_transform(args.image_format)
    else:
        raise NotImplementedError(
            "Only integer image_format (resize) is currently supported"
        )
    dataset = FlareARDataset(
        index_dir=args.index_dir,
        aarp_base=args.aarp_base,
        channels=channels,
        transform=transform,
        load_images=True,
    )

    sample_index = _select_sample(
        dataset, args.sample_index, args.harp_id, args.timestamp
    )
    row = dataset.df.iloc[sample_index]
    h5_path = Path(row["abs_h5_path"])

    output_dir = Path(args.output_dir)
    raw_output = output_dir / f"{h5_path.stem}_raw.png"
    transformed_output = output_dir / f"{h5_path.stem}_dataloader.png"

    print(f"Selected sample index: {sample_index}")
    print(f"Selected AARP file: {h5_path}")
    print(f"Channels: {dataset.channels}")

    if not args.skip_raw:
        _plot_raw_sample(h5_path, raw_output)
        print(f"Saved raw plot -> {raw_output}")

    if not args.skip_transformed:
        _plot_transformed_sample(dataset, sample_index, transformed_output)
        print(f"Saved transformed plot -> {transformed_output}")


if __name__ == "__main__":
    main()

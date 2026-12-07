#!/usr/bin/env python3
"""Visualize the 224x224 bilinear downsampling applied in FullDiskARDataset.

Builds two FullDiskARDataset instances from the same config/index_dir — one
with the real training transform (Resize -> 224x224, via
dataloader.transforms.no_norm_resize_transform, exactly as wired up in
training/train.py::build_full_disk) and one with transform=None (raw
resolution, e.g. 4096x4096) — and plots a few example timestamps at both
resolutions, for a chosen channel. This shows exactly what the network sees
after FullDiskARDataset.__getitem__ + the training transform.

Usage:
    uv run python data_visualization/full_disk/visualize_full_disk_downsampling.py
    uv run python data_visualization/full_disk/visualize_full_disk_downsampling.py \\
        --config config/full_disk_images/cme_bz_full_disk.yaml --n_samples 4 --channel hmi_m
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dataloader.full_disk_dataset import FullDiskARDataset
from dataloader.transforms import no_norm_resize_transform
from surya.utils.visualization_utils import CHANNEL_COLORMAPS, compute_vmin_vmax

DEFAULT_CONFIG = "config/full_disk_images/cme_bz_full_disk.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--n_samples", type=int, default=6, help="Number of example timestamps to plot.")
    p.add_argument("--channel", default="hmi_m", help="Channel to visualize (must be in data.channels).")
    p.add_argument("--mode", choices=["train", "val"], default="train")
    p.add_argument("--seed", type=int, default=0, help="Seed for picking which samples to show.")
    p.add_argument("--output", default=None, help="Output PNG path (default: alongside this script).")
    return p.parse_args()


def build_datasets(cfg: dict, mode: str) -> tuple[FullDiskARDataset, FullDiskARDataset]:
    """Build raw-resolution and 224x224 FullDiskARDataset instances from the same rows.

    Mirrors training/train.py::build_full_disk's dataset construction exactly,
    except no augmentation/undersampling (so the two datasets stay index-aligned
    with each other and the plotted "before" is the true pre-transform image).
    """
    data_cfg = cfg["data"]
    aarp_base = data_cfg["aarp_base"]
    index_dir = data_cfg["index_dir"]
    channels = data_cfg.get("channels", None)
    date_range = data_cfg.get("date_range", ["2010-01-01", "2024-12-31"])
    image_format = data_cfg.get("image_format", 224)
    split_key = "train_date_range" if mode == "train" else "val_date_range"

    common_kwargs = dict(
        index_dir=index_dir,
        aarp_base=aarp_base,
        date_range=tuple(date_range),
        split=data_cfg.get(split_key, None),
        channels=channels,
        load_images=True,
        zero_out_hmi_noise=data_cfg.get("zero_out_hmi_noise", False),
        channel_normalization=data_cfg.get("channel_normalization", None),
        mode=mode,
    )

    raw_ds = FullDiskARDataset(transform=None, **common_kwargs)
    resized_ds = FullDiskARDataset(
        transform=no_norm_resize_transform(image_format) if isinstance(image_format, int) else None,
        **common_kwargs,
    )
    return raw_ds, resized_ds


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(f"Config: {args.config}", flush=True)

    raw_ds, resized_ds = build_datasets(cfg, args.mode)
    assert len(raw_ds) == len(resized_ds), "raw/resized datasets became misaligned"

    n_available = len(raw_ds)
    if n_available == 0:
        sys.exit(f"No samples found for mode={args.mode} in {args.config}.")
    n_samples = min(args.n_samples, n_available)

    rng = np.random.default_rng(args.seed)
    indices = rng.choice(n_available, size=n_samples, replace=False)
    indices.sort()

    channel = args.channel
    if channel not in raw_ds.channel_list:
        sys.exit(f"Channel {channel!r} not in dataset channels {raw_ds.channel_list}.")
    channel_idx = raw_ds.channel_list.index(channel)
    cmap = CHANNEL_COLORMAPS.get(channel, "gray")

    fig, axes = plt.subplots(2, n_samples, figsize=(4 * n_samples, 8))
    if n_samples == 1:
        axes = axes.reshape(2, 1)

    for col, idx in enumerate(indices):
        raw_image, _, raw_meta = raw_ds[idx]
        resized_image, _, resized_meta = resized_ds[idx]
        assert raw_meta["filepath"] == resized_meta["filepath"], "index misalignment between raw/resized datasets"

        raw_channel = raw_image[channel_idx].numpy()
        resized_channel = resized_image[channel_idx].numpy()
        vmin, vmax = compute_vmin_vmax(raw_channel)

        ax_raw = axes[0, col]
        ax_raw.imshow(raw_channel, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
        ax_raw.set_title(f"{raw_meta['timestamp']}\nraw {tuple(raw_channel.shape)}", fontsize=9)
        ax_raw.axis("off")

        ax_resized = axes[1, col]
        ax_resized.imshow(resized_channel, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
        ax_resized.set_title(f"resized {tuple(resized_channel.shape)} (network input)", fontsize=9)
        ax_resized.axis("off")

    fig.suptitle(
        f"FullDiskARDataset — channel={channel!r}, mode={args.mode} "
        f"(bilinear resize to {cfg['data'].get('image_format')}x{cfg['data'].get('image_format')})",
        fontsize=12,
    )
    fig.tight_layout()

    output = Path(args.output) if args.output else Path(__file__).resolve().parent / f"full_disk_downsampling_{channel}.png"
    fig.savefig(output, dpi=150)
    print(f"Saved figure to {output}", flush=True)


if __name__ == "__main__":
    main()

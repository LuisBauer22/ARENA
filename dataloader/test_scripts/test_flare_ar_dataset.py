"""Check the Flare AR dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

#import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
#import torch
import yaml
#from torch.utils.data import DataLoader, Dataset
#from tqdm import tqdm


sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dataloader.flare_ar_dataset import (
    DEFAULT_CHANNELS,
    SWANFlareDataset,
)
from dataloader.transforms import no_norm_resize_transform
from dataloader.paths import REPO_ROOT
from surya.utils.visualization_utils import CHANNEL_COLORMAPS

DEFAULT_CONFIG = str(REPO_ROOT / "config/flare_per_ar/flare_per_ar_tiny_dataset.yaml")


def plot_dataset_sample(dataset: Dataset, dataset_name, sample_idx=0):
    """Visualize all channels of a dataset sample.

    Args:
        dataset: Dataset instance
        dataset_name: name for the plot title
        sample_idx: which sample to visualize
    """
    image, label, meta = dataset[sample_idx]  # directly from dataset

    channels = dataset.channel_list
    ch_to_idx = {ch: idx for idx, ch in enumerate(channels)}
    hmi_channels = [ch for ch in channels if ch.startswith("hmi_")]
    euv_channels = [ch for ch in channels if ch.startswith("aia")]
    ordered_channels = hmi_channels + euv_channels

    fig = plt.figure(figsize=(20, 10))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.3)

    for plot_idx, ch_name in enumerate(ordered_channels):
        row = 0 if plot_idx < 4 else 1
        col = plot_idx if plot_idx < 4 else plot_idx - 4
        ax = fig.add_subplot(gs[row, col])
        channel_data = image[ch_to_idx[ch_name]].numpy()

        # Skip if all zeros (shouldn't happen, but just in case)
        if channel_data.max() == 0:
            im = ax.imshow(channel_data, cmap=CHANNEL_COLORMAPS.get(ch_name, 'viridis'))
        else:
            im = ax.imshow(channel_data, cmap=CHANNEL_COLORMAPS.get(ch_name, 'viridis'))

        ax.set_title(f"Channel: {ch_name}\n"
                    #+ f"Min: {channel_data.min():.3f}, Max: {channel_data.max():.3f}, " +
                    #f"Mean: {channel_data.mean():.3f}, Std: {channel_data.std():.3f}"
                    )
        ax.set_xlabel("Width")
        ax.set_ylabel("Height")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if len(euv_channels) == 3:
        ax_unused = fig.add_subplot(gs[1, 3])
        ax_unused.axis("off")

    fig.suptitle(
        f"{dataset_name} - Sample #{sample_idx} | Label: {int(label.item())} | "
        f"HARP ID: {meta['harp_id']} | Timestamp: {meta['timestamp']}",
        fontsize=14,
        fontweight='bold',
    )

    return fig

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize FlareARDataset samples.")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument(
        "--sample-idx",
        type=int,
        default=1,
        help="Index of the sample to visualize from each dataset split.",
    )
    p.add_argument(
        "--save-dir",
        type=Path,
        default=Path("./normalized_images"),
        help="Directory to save output plots.",
    )
    p.add_argument(
        "--mode",
        choices=["train", "val", "both"],
        default="both",
        help="Which split(s) to visualize.",
    )
    p.add_argument(
        "--hmi-dead-zone",
        type=float,
        default=None,
        metavar="THRESHOLD",
        help="Zero out HMI pixels with |value| < THRESHOLD before normalization.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    aarp_base = Path(data_cfg["aarp_base"])
    index_dir = Path(data_cfg["index_dir"])
    date_range = data_cfg.get("date_range", ["2010-01-01", "2018-12-31"])

    image_format = data_cfg.get("image_format")
    if isinstance(image_format, int):
        transform = no_norm_resize_transform(image_format)
    elif image_format == "original" or image_format is None:
        transform = None
    else:
        raise NotImplementedError("Only integer image_format (resize) is currently supported")
    print(f"Loading flare catalog from: {index_dir}")

    normalization_method = data_cfg.get("channel_normalization", None)
    print(f"Normalization method: {normalization_method}")
    if args.hmi_dead_zone is not None:
        print(f"HMI dead zone: |value| < {args.hmi_dead_zone} → 0")

    args.save_dir.mkdir(parents=True, exist_ok=True)

    ds_kwargs = dict(
        index_dir=index_dir,
        aarp_base=aarp_base,
        date_range=tuple(date_range),
        channels=DEFAULT_CHANNELS,
        transform=transform,
        normalize_pixel_values=normalization_method,
        load_images=True,
        hmi_dead_zone=args.hmi_dead_zone,
    )

    splits = ["train", "val"] if args.mode == "both" else [args.mode]
    for mode in splits:
        ds = SWANFlareDataset(mode=mode, **ds_kwargs)
        label_str = "Normalized" if normalization_method else "Raw"
        title = f"{mode.capitalize()} Dataset ({label_str})"
        print(f"\nPlotting {mode} dataset sample #{args.sample_idx}...")
        fig = plot_dataset_sample(ds, title, sample_idx=args.sample_idx)
        dz_suffix = f"_dz{args.hmi_dead_zone:.0f}" if args.hmi_dead_zone is not None else ""
        out = args.save_dir / f"Sample_{args.sample_idx}_{mode}_sample_{normalization_method}_{dz_suffix}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"  Saved to {out}")
        plt.close(fig)

    plt.show()


if __name__ == "__main__":
    main()

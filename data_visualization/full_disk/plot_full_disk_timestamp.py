#!/usr/bin/env python3
"""Load and plot a single channel of a full-disk SDO image at a given timestamp.

root_dir is one of:
    $BZ_DATA_ROOT/Surya_full_disk_hourly/   (default)
    $BZ_DATA_ROOT/Surya_low_res_data/

Both are laid out as <root_dir>/<YYYY>/<MM>/<YYYYMMDD_HH00>.nc, same as
surya.utils.visualization_utils.nc_path_for_dt. By default the raw image is
optionally resized with the same bilinear resize used by FullDiskARDataset's
training transform (dataloader.transforms.no_norm_resize_transform); pass
--size 0 to plot at native resolution. Uses the same per-channel colormap as
data_visualization/full_disk/visualize_full_disk_downsampling.py
(surya.utils.visualization_utils.CHANNEL_COLORMAPS).

Usage:
    uv run python data_visualization/full_disk/plot_full_disk_timestamp.py \\
        --timestamp 20140827_1700 --channel hmi_m
    uv run python data_visualization/full_disk/plot_full_disk_timestamp.py \\
        --root_dir $BZ_DATA_ROOT/Surya_low_res_data --timestamp 20140827_1700 --size 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dataloader.transforms import no_norm_resize_transform
from dataloader.paths import DATA_ROOT
from surya.utils.visualization_utils import (
    CHANNEL_COLORMAPS,
    compute_vmin_vmax,
    nc_path_for_dt,
    str_to_datetime,
)

DEFAULT_ROOT_DIR = str(DATA_ROOT / "Surya_full_disk_hourly") + "/"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timestamp", default="20140827_1700", help="Timestamp, e.g. 20140827_1700 or 2014-08-27T17:00")
    p.add_argument("--channel", default="hmi_m", help="Channel to plot (e.g. hmi_m, aia171, ...)")
    p.add_argument(
        "--root_dir",
        default=DEFAULT_ROOT_DIR,
        help="Base dir containing the yearly/monthly .nc files "
        "(Surya_full_disk_hourly or Surya_low_res_data)",
    )
    p.add_argument("--size", type=int, default=224, help="Output resolution (size x size); 0 to skip resizing")
    p.add_argument("--output", default=None, help="Output PNG path (default: alongside this script)")
    return p.parse_args()


def load_full_disk_image(root_dir: str, timestamp_dt, channel: str):
    filepath = nc_path_for_dt(timestamp_dt, sdo_dir=root_dir)
    if not filepath.exists():
        raise FileNotFoundError(f"Full-disk data file not found: {filepath}")

    with xr.open_dataset(filepath, engine="h5netcdf", chunks=None, cache=False) as ds:
        if channel not in ds.data_vars:
            available = list(ds.data_vars.keys())
            raise ValueError(f"Channel '{channel}' not found in {filepath}. Available channels: {available}")
        image_data = ds[channel].values

    return image_data, filepath


def main():
    args = parse_args()
    timestamp_dt = str_to_datetime(args.timestamp)

    image_data, filepath = load_full_disk_image(args.root_dir, timestamp_dt, args.channel)
    print(f"Loaded {args.channel} from {filepath}, shape={image_data.shape}", flush=True)

    cmap = CHANNEL_COLORMAPS.get(args.channel, "gray")
    vmin, vmax = compute_vmin_vmax(image_data)

    if args.size:
        raw_tensor = torch.from_numpy(image_data).float().unsqueeze(0)  # (1, H, W)
        plot_data = no_norm_resize_transform(args.size)(raw_tensor)[0].numpy()
    else:
        plot_data = image_data

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(plot_data, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    ax.set_title(f"{args.timestamp}\n{args.channel} — {plot_data.shape[0]}x{plot_data.shape[1]}", fontsize=10)
    ax.axis("off")
    fig.tight_layout()

    output = (
        Path(args.output)
        if args.output
        else Path(__file__).resolve().parent / f"full_disk_{args.channel}_{args.timestamp}.png"
    )
    fig.savefig(output, dpi=150)
    print(f"Saved figure to {output}", flush=True)


if __name__ == "__main__":
    main()

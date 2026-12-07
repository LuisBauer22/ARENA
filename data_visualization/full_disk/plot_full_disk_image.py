#!/usr/bin/env python3
"""Load and plot a single-channel full-disk SDO image from a given root_dir at a given timestamp.

root_dir is one of:
    $BZ_DATA_ROOT/Surya_full_disk_hourly/   (default)
    $BZ_DATA_ROOT/Surya_low_res_data/

Both are laid out as <root_dir>/<YYYY>/<MM>/<YYYYMMDD_HH00>.nc, same as
surya.utils.visualization_utils.nc_path_for_dt. No resizing is applied — the
image is plotted at its native resolution.

Usage:
    uv run python data_visualization/full_disk/plot_full_disk_image.py \\
        --timestamp 20140827_1700 --channel hmi_m
    uv run python data_visualization/full_disk/plot_full_disk_image.py \\
        --root_dir $BZ_DATA_ROOT/Surya_low_res_data --timestamp 20140827_1700
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from surya.utils.visualization_utils import (
    CHANNEL_COLORMAPS,
    compute_vmin_vmax,
    nc_path_for_dt,
    str_to_datetime,
)
from dataloader.paths import DATA_ROOT

DEFAULT_ROOT_DIR = str(DATA_ROOT / "Surya_full_data_hourly")
#DEFAULT_ROOT_DIR = "$BZ_DATA_ROOT/Surya_low_res_data/"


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
    p.add_argument("--output", default=None, help="Output PNG path (default: alongside this script)")
    return p.parse_args()


def load_full_disk_image(root_dir: str, timestamp_dt, channel: str):
    filepath = nc_path_for_dt(timestamp_dt, sdo_dir=root_dir)
    if not filepath.exists():
        raise FileNotFoundError(f"Full-disk data file not found: {filepath}")
    print(f"Loading {channel} from filepath ", flush=True)
    print(f"  {filepath}", flush=True)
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

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image_data, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    ax.set_title(f"{args.timestamp}\n{args.channel} — {image_data.shape[0]}x{image_data.shape[1]}", fontsize=10)
    ax.axis("off")
    fig.tight_layout()

    output = (
        Path(args.output)
        if args.output
        else Path(__file__).resolve().parent / f"full_disk_image_{args.channel}_{args.timestamp}_{image_data.shape[0]}x{image_data.shape[1]}.png"
    )
    fig.savefig(output, dpi=150)
    print(f"Saved figure to {output}", flush=True)


if __name__ == "__main__":
    main()

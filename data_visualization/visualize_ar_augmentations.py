#!/usr/bin/env python3
"""Visualize multiple augmentations for one or more AR cutouts.

Each AR is a row; columns are original + one per augmentation.

Usage:
    uv run python data_visualization/visualize_ar_augmentations.py --augs flip_x flip_y rot90 rot180
    uv run python data_visualization/visualize_ar_augmentations.py --augs rot+5 rot-5 --channel aia171 --sharp_idxs 0 2 4
    uv run python data_visualization/visualize_ar_augmentations.py --augs rot90 noise blur --sharp_idxs 0 1 2 3
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
import os

import h5py
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from dataloader.flare_ar_dataset import _apply_aug

from surya.utils.visualization_utils import (
    CHANNEL_COLORMAPS,
    compute_vmin_vmax,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataloader.ar_dataset import (
    AUG_CODE_MAP,
    AUG_ROT5, AUG_ROT355, AUG_ROT10, AUG_ROT350,
)
from dataloader.paths import DATA_ROOT

CHANNELS = ["hmi_m", "hmi_bx", "hmi_by", "hmi_bz", "aia131", "aia171", "aia304"]
_BILINEAR_ROT_TYPES = {AUG_ROT5, AUG_ROT355, AUG_ROT10, AUG_ROT350}


def _load_sample(h5_path: Path, channels: list[str], sharp_idx: int) -> tuple[dict, list[str]]:
    with h5py.File(h5_path, "r") as f:
        timestamp = str(f.attrs.get("timestamp", h5_path.stem))
        sharp_keys = sorted(k for k in f.keys() if k.startswith("sharp_"))
        if not sharp_keys:
            sys.exit(f"No sharp_ groups found in {h5_path}.")
        if sharp_idx >= len(sharp_keys):
            sys.exit(
                f"--sharp_idxs value {sharp_idx} out of range; "
                f"file has {len(sharp_keys)} AR(s) (0-indexed)."
            )
        grp = f[sharp_keys[sharp_idx]]
        channel_list = [ch for ch in channels if ch in grp]
        arrays = [
            np.nan_to_num(grp[ch][()].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            for ch in channel_list
        ]
        image = torch.from_numpy(np.stack(arrays, axis=0))
        cx = (float(grp.attrs["x2_pad"]) + float(grp.attrs["x1_pad"])) / 2.0
        cy = (float(grp.attrs["y2_pad"]) + float(grp.attrs["y1_pad"])) / 2.0
        sample = {
            "image":     image,
            "center_x":  cx,
            "center_y":  cy,
            "x_dim":     int(grp.attrs["x2_pad"]) - int(grp.attrs["x1_pad"]),
            "y_dim":     int(grp.attrs["y2_pad"]) - int(grp.attrs["y1_pad"]),
            "sharp_num": int(grp.attrs.get("sharp_num", grp.attrs.get("HARPNUM", 0))),
            "timestamp": timestamp,
        }
    return sample, channel_list


def _show_panel(
    ax: plt.Axes,
    img_2d: np.ndarray,
    orig_2d: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    title: str,
    show_empty_corners: bool = False,
):
    cmap_obj = copy.copy(matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    rgba = cmap_obj(norm(img_2d))
    if show_empty_corners:
        empty = (img_2d == 0.0) & (np.abs(orig_2d) > 1.0)
        rgba[empty] = [0.9, 0.15, 0.15, 1.0]
    im = ax.imshow(rgba, origin="lower")
    ax.set_title(title, fontsize=10, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize multiple augmentations for one or more ARs")
    parser.add_argument(
        "--augs", nargs="+", required=True,
        choices=list(AUG_CODE_MAP.keys()),
        help="One or more augmentation names to compare against the original",
    )
    parser.add_argument(
        "--sharp_idxs", nargs="+", type=int, default=[0],
        help="0-based indices of ARs to show as rows (default: 0)",
    )
    parser.add_argument(
        "--channel", default="hmi_m", choices=list(CHANNEL_COLORMAPS.keys()),
        help="Channel to display (default: hmi_m)",
    )
    parser.add_argument(
        "--file_path",
        default=str(DATA_ROOT / "AARPs_by_timestamp/2020/05/20200501_0000.h5"),
        #$BZ_DATA_ROOT/AARPs_by_timestamp/2014/08/20140827_1700.h5 (Aparna first slide)
        #$BZ_DATA_ROOT/AARPs_by_timestamp/2015/12/20151228_2100.h5 (2nd slide, 1)
        # $BZ_DATA_ROOT/AARPs_by_timestamp/2015/06/20150620_0000.h5 (3rd slide, 4)
        help="Path to .h5 file",
    )
    parser.add_argument(
        "--output_dir", default="data_visualization/augmentations_position",
        help="Output directory for PNG files",
    )
    args = parser.parse_args()

    if not (os.path.isfile(args.file_path) and args.file_path.endswith(".h5")):
        sys.exit(f"Invalid file path: {args.file_path}. Must be a .h5 file.")
    timestamp_str = Path(args.file_path).stem

    h5_file = Path(args.file_path)
    aug_types = [AUG_CODE_MAP[a] for a in args.augs]
    n_cols = len(aug_types) + 1   # original + one per aug
    n_rows = len(args.sharp_idxs)
    cmap = CHANNEL_COLORMAPS.get(args.channel, "gray")

    samples: list[dict] = []
    channel_list: list[str] = []
    for idx in args.sharp_idxs:
        sample, ch_list = _load_sample(h5_file, CHANNELS, idx)
        samples.append(sample)
        if not channel_list:
            channel_list = ch_list

    if args.channel not in channel_list:
        sys.exit(f"Channel '{args.channel}' not found. Available: {channel_list}")
    ch_idx = channel_list.index(args.channel)

    print(
        f"Loaded {n_rows} AR(s), channels={channel_list}, "
        f"augmentations={args.augs}, displaying: {args.channel}"
    )

    fig = plt.figure(figsize=(2.8 * n_cols, 3.8 * n_rows), facecolor="white")
    gs = gridspec.GridSpec(
        n_rows, n_cols,
        hspace=0.45,
        wspace=0.28,
        left=0.03, right=0.97, top=0.94, bottom=0.04,
    )

    for row_i, sample in enumerate(samples):
        orig_2d = sample["image"][ch_idx].numpy()
        vmin, vmax = -300.0, 300.0  # compute_vmin_vmax(orig_2d)
        label = f"SHARP {sample['sharp_num']}  {sample['timestamp']}"

        # Original
        ax_orig = fig.add_subplot(gs[row_i, 0])
        im_ref = ax_orig.imshow(orig_2d, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax_orig.set_title(f"Original\n{label}", fontsize=10, pad=4)
        ax_orig.set_xticks([])
        ax_orig.set_yticks([])

        # Augmented panels
        row_axes = [ax_orig]
        for col_i, (aug_name, aug_type) in enumerate(zip(args.augs, aug_types), start=1):
            ax_aug = fig.add_subplot(gs[row_i, col_i])
            aug_2d = _apply_aug(channel_list, sample["image"], aug_type)[ch_idx].numpy()
            show_corners = aug_type in _BILINEAR_ROT_TYPES
            corner_note = " (red=corners)" if show_corners else ""
            _show_panel(
                ax_aug, aug_2d, orig_2d, cmap, vmin, vmax,
                title=f"{aug_name}{corner_note}\n{label}",
                show_empty_corners=show_corners,
            )
            row_axes.append(ax_aug)

        # Per-row colorbar
        cbar = fig.colorbar(im_ref, ax=row_axes, fraction=0.025, pad=0.02)
        cbar.ax.tick_params(labelsize=7)
        cbar.outline.set_linewidth(0.6)

    aug_str = "_".join(args.augs)
    sharp_str = "_".join(str(s["sharp_num"]) for s in samples)
    fig.suptitle(
        f"channel: {args.channel}  |  augs: {', '.join(args.augs)}",
        fontsize=13, y=0.98,
    )

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parent.parent / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"ar_augs_sharp{sharp_str}_{args.channel}_{aug_str}_{timestamp_str}.png"
    fig.savefig(out_dir / fname, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved → {out_dir / fname}")
    plt.close(fig)


if __name__ == "__main__":
    main()

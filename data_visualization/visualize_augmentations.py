#!/usr/bin/env python3
"""Visualize position-aware augmentations for AR cutouts.

For each AR sample shows the original, augmented, and |diff| panels side by side,
plus a single full-disk summary panel (4096×4096, solar disk r=976 px)
with original (●) and augmented (★) center positions connected by arrows.

Usage:
    uv run python data_visualization/visualize_augmentations.py --aug rot90
    uv run python data_visualization/visualize_augmentations.py --aug flip_x --n_samples 6 --channel aia171
    uv run python data_visualization/visualize_augmentations.py --aug rot180 --output rot180.png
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
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from dataloader.flare_ar_dataset import _apply_aug

from surya.utils.visualization_utils import (
    CHANNEL_COLORMAPS,
    compute_vmin_vmax
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataloader.ar_dataset import (
    AUG_CODE_MAP, AUG_FLIP_X, AUG_ROT5, AUG_ROT355, AUG_ROT10, AUG_ROT350,
    _FULL_DISK_SIZE, transform_position_meta,
)
from dataloader.paths import DATA_ROOT, REPO_ROOT

_BILINEAR_ROT_TYPES = {AUG_ROT5, AUG_ROT355, AUG_ROT10, AUG_ROT350}

_DISK_CENTER = _FULL_DISK_SIZE / 2.0   # 2048
_R_SUN_DEG    = 976.0   # solar radius in arcseconds
_R_SUN_PX     = _R_SUN_DEG / 0.6   # 1626.666... px

CHANNELS = ["hmi_m", "hmi_bx", "hmi_by", "hmi_bz", "aia131", "aia171", "aia304"]


def _load_samples(h5_path: Path, channels: list[str], sharp_idxs: list[int]) -> tuple[list[dict], list[str]]:
    """Load specific AR cutouts by index from an H5 file."""
    samples: list[dict] = []
    channel_list: list[str] = []
    with h5py.File(h5_path, "r") as f:
        timestamp = str(f.attrs.get("timestamp", h5_path.stem))
        sharp_keys = sorted(k for k in f.keys() if k.startswith("sharp_"))
        if not sharp_keys:
            sys.exit(f"No sharp_ groups found in {h5_path}.")
        for idx in sharp_idxs:
            if idx >= len(sharp_keys):
                sys.exit(
                    f"--sharp_idxs value {idx} out of range; "
                    f"file has {len(sharp_keys)} AR(s) (0-indexed)."
                )
            grp = f[sharp_keys[idx]]
            if not channel_list:
                channel_list = [ch for ch in channels if ch in grp]
            arrays = [
                np.nan_to_num(grp[ch][()].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                for ch in channel_list
            ]
            image = torch.from_numpy(np.stack(arrays, axis=0))
            cx = (float(grp.attrs["x2_pad"]) + float(grp.attrs["x1_pad"])) / 2.0
            cy = (float(grp.attrs["y2_pad"]) + float(grp.attrs["y1_pad"])) / 2.0
            samples.append({
                "image":     image,
                "center_x":  cx,
                "center_y":  cy,
                "x_dim":     int(grp.attrs["x2_pad"]) - int(grp.attrs["x1_pad"]),
                "y_dim":     int(grp.attrs["y2_pad"]) - int(grp.attrs["y1_pad"]),
                "sharp_num": int(grp.attrs.get("sharp_num", grp.attrs.get("HARPNUM", 0))),
                "timestamp": timestamp,
            })
    return samples, channel_list


def _imshow_with_empty_corners(
    ax: plt.Axes,
    orig_2d: np.ndarray,
    aug_2d: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    title: str,
    show_empty_corners: bool = False,
):
    """Display the augmented image; if show_empty_corners is True, pixels that
    are zero-padded by bilinear rotation are tinted red. Only pass True for
    small-angle rotations (_rotate_bilinear); flips and 90°-step rotations
    never produce empty corners."""
    cmap_obj = copy.copy(matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    rgba = cmap_obj(norm(aug_2d))  # (H, W, 4)

    if show_empty_corners:
        empty = (aug_2d == 0.0) & (np.abs(orig_2d) > 1.0)
        rgba[empty] = [0.9, 0.15, 0.15, 1.0]  # red tint

    im = ax.imshow(rgba, origin="lower")
    ax.set_title(title, fontsize=7.5, pad=3)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize position-aware augmentations")
    parser.add_argument(
        "--aug", required=True, choices=list(AUG_CODE_MAP.keys()),
        help="Augmentation type to visualize",
    )
    parser.add_argument("--sharp_idxs", nargs="+", type=int, default=[0, 1, 2],
                        help="0-based indices of ARs to show as rows (default: 0 1 2)")
    parser.add_argument(
        "--channel", default="hmi_m", choices=list(CHANNEL_COLORMAPS.keys()),
        help="Channel to display (default: hmi_m)",
    )
    parser.add_argument(
        "--file_path",
        #default=str(REPO_ROOT / "data/tiny_test_datasets/ar_aggregate/2011/02/20110201_0100.h5"),
        default = str(DATA_ROOT / "AARPs_by_timestamp/2020/05/20200501_0000.h5"),
        help="Path to .h5 file containing several cutouts for the same timestamp",
    )
    parser.add_argument("--output_dir", default="data_visualization/augmentations_position", help="Output directory for PNG files")
    args = parser.parse_args()

    aug_type = AUG_CODE_MAP[args.aug]

    if os.path.isfile(args.file_path) and args.file_path.endswith(".h5"):
        h5_file = Path(args.file_path)
    else:
        raise ValueError(f"Invalid file path: {args.file_path}. Must be a .h5 file.")

    samples, channel_list = _load_samples(h5_file, CHANNELS, args.sharp_idxs)

    if not samples:
        sys.exit(f"No AR samples found in {h5_file}.")
    if args.channel not in channel_list:
        sys.exit(f"Channel '{args.channel}' not found in file. Available: {channel_list}")

    ch_idx = channel_list.index(args.channel)
    timestamp = samples[0]["timestamp"]
    n = len(samples)
    print(f"Loaded {n} AR(s) with channels {channel_list}, augmentation: {args.aug!r}, displaying: {args.channel}")

    # ── Figure layout ──────────────────────────────────────────────────────────
    # flip_x: [original | plain x-flip (no polarity inv.) | flip_x (polarity inv.) | full-disk]
    # others: [original | augmented (red = empty corners) | full-disk]
    show_plain_flip = (aug_type == AUG_FLIP_X)
    n_img_cols = 3 if show_plain_flip else 2
    disk_col   = n_img_cols  # full-disk is always the last column

    width_ratios = ([1, 1, 1, 1.6] if show_plain_flip else [1, 1, 1.6])
    fig = plt.figure(figsize=(16 if show_plain_flip else 13, max(3.2 * n, 5)), facecolor="white")
    gs = gridspec.GridSpec(
        n, n_img_cols + 1,
        width_ratios=width_ratios,
        hspace=0.45,
        wspace=0.25,
        left=0.04, right=0.95, top=0.93, bottom=0.04,
    )
    ax_disk = fig.add_subplot(gs[:, disk_col])
    ax_disk.set_facecolor("white")

    global_vmin = np.inf
    global_vmax = -np.inf
    for sample in samples:
        vmin, vmax = compute_vmin_vmax(sample["image"][ch_idx].numpy())
        global_vmin = min(global_vmin, vmin)
        global_vmax = max(global_vmax, vmax)

    cmap = CHANNEL_COLORMAPS.get(args.channel, "gray")

    for i, sample in enumerate(samples):
        ax_orig = fig.add_subplot(gs[i, 0])
        ax_aug  = fig.add_subplot(gs[i, 2 if show_plain_flip else 1])

        # Apply aug to the full (C, H, W) tensor exactly as the dataloader does
        img_aug = _apply_aug(channel_list, sample["image"], aug_type)

        orig_2d = sample["image"][ch_idx].numpy()
        aug_2d  = img_aug[ch_idx].numpy()

        # Compute augmented position
        pos_meta = {
            "center_x": sample["center_x"],
            "center_y": sample["center_y"],
            "x_dim":    sample["x_dim"],
            "y_dim":    sample["y_dim"],
        }
        transform_position_meta(pos_meta, aug_type)
        cx_aug, cy_aug = pos_meta["center_x"], pos_meta["center_y"]

        label    = f"SHARP {sample['sharp_num']}  {sample['timestamp']}"
        orig_txt = f"pos ({sample['center_x']:.0f}, {sample['center_y']:.0f})"
        aug_txt  = f"pos ({cx_aug:.0f}, {cy_aug:.0f})"

        # Original
        im_orig = ax_orig.imshow(orig_2d, origin="lower", cmap=cmap, vmin=global_vmin, vmax=global_vmax)
        ax_orig.set_title(f"Original\n{label}\n{orig_txt}", fontsize=7.5, pad=3)
        ax_orig.set_xticks([])
        ax_orig.set_yticks([])

        # Middle column: plain x-flip (no polarity inversion) — only for flip_x aug
        cbar_axes = [ax_orig, ax_aug]
        if show_plain_flip:
            ax_plain = fig.add_subplot(gs[i, 1])
            plain_2d = torch.flip(sample["image"], dims=[1])[ch_idx].numpy()
            _imshow_with_empty_corners(
                ax_plain, orig_2d, plain_2d, cmap, global_vmin, global_vmax,
                title=f"plain x-flip\n(no polarity inv.)\n{label}",
            )
            cbar_axes = [ax_orig, ax_plain, ax_aug]

        # Augmented — red pixels mark zero-filled rotation corners (bilinear only)
        show_corners = aug_type in _BILINEAR_ROT_TYPES
        corner_note = " (red=empty corners)" if show_corners else ""
        pol_note = "\n(+polarity inversion HMI)" if show_plain_flip else ""
        _imshow_with_empty_corners(ax_aug, orig_2d, aug_2d, cmap, global_vmin, global_vmax,
                                   title=f"{args.aug}{corner_note}{pol_note}\n{label}\n{aug_txt}",
                                   show_empty_corners=show_corners)

        # Shared colorbar spanning all image columns
        cbar = fig.colorbar(im_orig, ax=cbar_axes, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=6)
        cbar.outline.set_linewidth(0.6)

        # Full-disk: one colour per AR, circle = original, star = augmented
        color = f"C{i % 10}"
        ax_disk.scatter(
            sample["center_x"], sample["center_y"],
            color=color, marker="o", s=90, zorder=5, linewidths=0.5, edgecolors="white",
        )
        ax_disk.scatter(
            cx_aug, cy_aug,
            color=color, marker="*", s=160, zorder=5, linewidths=0.5, edgecolors="white",
        )
        ax_disk.annotate(
            "",
            xy=(cx_aug, cy_aug),
            xytext=(sample["center_x"], sample["center_y"]),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.3, shrinkA=6, shrinkB=8),
        )

    # ── Full-disk panel ───────────────────────────────────────────────────
    disk_circle = mpatches.Circle(
        (_DISK_CENTER, _DISK_CENTER), radius=_R_SUN_PX,
        fill=False, edgecolor="#aaaaaa", linewidth=1.5, linestyle="--", zorder=3,
    )
    ax_disk.add_patch(disk_circle)

    ax_disk.axhline(_DISK_CENTER, color="#444444", lw=0.6, zorder=2)
    ax_disk.axvline(_DISK_CENTER, color="#444444", lw=0.6, zorder=2)

    ax_disk.set_xlim(0, _FULL_DISK_SIZE)
    ax_disk.set_ylim(0, _FULL_DISK_SIZE)
    ax_disk.set_facecolor("white")
    ax_disk.set_aspect("equal")
    ax_disk.set_xlabel("x  (px)", fontsize=8)
    ax_disk.set_ylabel("y  (px)", fontsize=8)
    ax_disk.tick_params(labelsize=7)
    ax_disk.set_title(
        f"Full-disk positions\n● original   ★ {args.aug}",
        fontsize=9, pad=6,
    )

    legend_handles = [
        mpatches.Patch(color=f"C{i % 10}", label=f"SHARP {s['sharp_num']}")
        for i, s in enumerate(samples)
    ]
    ax_disk.legend(handles=legend_handles, fontsize=7, loc="lower right", framealpha=0.6)

    fig.suptitle(
        f"Augmentation: {args.aug}   |   channel: {args.channel}",
        fontsize=12, y=0.97,
    )

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parent.parent / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    filename_suffix = f"{args.aug}_{args.channel}_{timestamp}"
    fig.savefig(out_dir / f"augmentation_vis_{filename_suffix}.png", dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved → {out_dir / f'augmentation_vis_{filename_suffix}.png'}")
    plt.close(fig)


if __name__ == "__main__":
    main()

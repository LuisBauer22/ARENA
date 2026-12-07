"""
plot_full_disk_aarp_pair.py
----------------------------
For a given timestamp, plots the full-disk image with AARP bounding
rectangles overlaid, and below it shows just two example AARP cutouts
(left-most and right-most by default) with "..." in between to indicate
the remaining (unshown) AARPs. The full-disk image and both cutouts use
the same channel.

Reuses AARP discovery/loading helpers from check_alignment_aarps.py.

Usage
-----
    uv run python data_visualization/plot_full_disk_aarp_pair.py -t 20130201_0000 -c aia171
    uv run python data_visualization/plot_full_disk_aarp_pair.py -t 20130201_0000 -c hmi_m -sn 1449 1450 1451
"""

import argparse
import os
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from data_visualization.check_alignment_aarps import (
    AARP_BASE,
    AARPRecord,
    find_aarps_for_timestamp,
)
from surya.utils.visualization_utils import (
    CHANNEL_COLORMAPS,
    compute_vmin_vmax,
    load_sdo_image,
    str_to_datetime,
)


def _load_aarp_channel_cutout(path: Path, channel: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        if channel not in f:
            raise KeyError(f"Missing dataset '{channel}' in {path}")
        return np.asarray(f[channel])


def plot_full_disk_with_aarp_pair(
    aarp_list: list[AARPRecord],
    full_map: np.ndarray,
    centroid: tuple[float, float],
    dt_timestamp,
    timestamp: str,
    channel: str,
    left_sharp_num: int | None = None,
    right_sharp_num: int | None = None,
    output_dir: str = "./AARPs_full_disk_pair",
    full_disk_alpha: float = 0.45,
    full_disk_downsample: int = 4,
) -> None:
    if not aarp_list:
        print("No AARPs to plot - exiting.")
        return

    if "hmi" in channel:
        cmap = CHANNEL_COLORMAPS.get(channel, "gray")
        norm = mcolors.Normalize(-300, 300)
    else:
        cmap = CHANNEL_COLORMAPS.get(channel, "gray")
        vmin, vmax = compute_vmin_vmax(full_map)
        norm = mcolors.Normalize(vmin, vmax)

    # pick which two AARPs to show below the full-disk image
    by_sharp = {rec.sharp_num: rec for rec in aarp_list}
    left_rec = by_sharp[left_sharp_num] if left_sharp_num is not None else aarp_list[0]
    right_rec = (
        by_sharp[right_sharp_num] if right_sharp_num is not None else aarp_list[-1]
    )

    fig = plt.figure(figsize=(12, 14))
    gs = gridspec.GridSpec(
        2, 3, figure=fig, height_ratios=[2.2, 1.0], hspace=0.35, wspace=0.25
    )

    # ── Full-disk panel with AARP rectangles ────────────────────────────────
    ax_fd = fig.add_subplot(gs[0, :])
    height, width = full_map.shape[:2]
    factor = max(1, int(full_disk_downsample))
    full_map_small = full_map[::factor, ::factor]
    ax_fd.imshow(
        full_map_small,
        cmap=cmap,
        norm=norm,
        origin="lower",
        interpolation="nearest",
        alpha=full_disk_alpha,
        extent=(0, width, 0, height),
    )

    channel_str = channel.upper()
    if "hmi" in channel.lower():
        channel_str += " Magnetogram"
    ax_fd.set_title(
        f"{channel_str}  ·  {dt_timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
        fontsize=14,
        pad=10,
    )
    ax_fd.set_xticks([])
    ax_fd.set_yticks([])

    for rec in aarp_list:
        is_selected = rec is left_rec or rec is right_rec
        rect = mpatches.Rectangle(
            (rec.x1, rec.y1),
            rec.x2 - rec.x1,
            rec.y2 - rec.y1,
            lw=2.4 if is_selected else 1.3,
            edgecolor=rec.color,
            facecolor="none",
            linestyle="-" if is_selected else "--",
            alpha=1.0 if is_selected else 0.6,
        )
        ax_fd.add_patch(rect)

    # ── Two example AARP cutouts, with "..." in between ─────────────────────
    ax_left = fig.add_subplot(gs[1, 0])
    ax_mid = fig.add_subplot(gs[1, 1])
    ax_right = fig.add_subplot(gs[1, 2])

    for ax, rec in ((ax_left, left_rec), (ax_right, right_rec)):
        cutout = _load_aarp_channel_cutout(rec.path, channel)
        ax.imshow(cutout, cmap=cmap, norm=norm, origin="lower", interpolation="nearest")
        ax.set_title(
            f"HARP {rec.sharp_num}\n{channel} ({cutout.shape[0]}x{cutout.shape[1]})",
            fontsize=10,
        )
        ax.set_xlabel("x [pixel]", fontsize=8)
        ax.set_ylabel("y [pixel]", fontsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(rec.color)
            spine.set_linewidth(2.2)

    n_hidden = max(0, len(aarp_list) - 2)
    ax_mid.axis("off")
    ax_mid.text(
        0.5,
        0.5,
        "..." if n_hidden == 0 else f"...\n({n_hidden} more)",
        ha="center",
        va="center",
        fontsize=28,
        transform=ax_mid.transAxes,
    )

    year = dt_timestamp.strftime("%Y")
    month = dt_timestamp.strftime("%m")
    outfile = f"full_disk_aarp_pair_{timestamp}_{channel}_sharps={left_rec.sharp_num}-{right_rec.sharp_num}.png"
    out_path = os.path.join(output_dir, year, month, outfile)
    os.makedirs(Path(out_path).parent, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved -> {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Plot the full-disk image with AARP rectangles overlaid, and show "
            "two example AARP cutouts below (left/right, with '...' in between)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  uv run python data_visualization/plot_full_disk_aarp_pair.py -t 20130201_0000 -c aia171\n"
            "  uv run python data_visualization/plot_full_disk_aarp_pair.py -t 20130201_0000 -c hmi_m -sn 1449 1450 1451\n"
        ),
    )
    parser.add_argument("--timestamp", "-t", type=str, default="20120306_2300")
    parser.add_argument(
        "--channel",
        "-c",
        type=str,
        default="hmi_m",
        help="Channel used for both the full-disk image and the AARP cutouts.",
    )
    parser.add_argument(
        "--sharp_nums",
        "-sn",
        nargs="+",
        type=int,
        default=None,
        metavar="SHARP",
        help="Optional subset of HARP numbers to consider.",
    )
    parser.add_argument(
        "--max_sharps",
        type=int,
        default=24,
        help="Maximum number of AARPs to draw rectangles for.",
    )
    parser.add_argument(
        "--left_sharp",
        type=int,
        default=None,
        help="HARP number to show in the left cutout panel (default: first found).",
    )
    parser.add_argument(
        "--right_sharp",
        type=int,
        default=None,
        help="HARP number to show in the right cutout panel (default: last found).",
    )
    parser.add_argument(
        "--aarp_base",
        type=str,
        default=str(AARP_BASE),
        help=f"Root AARP directory (default: {AARP_BASE})",
    )
    parser.add_argument(
        "--invert-crpix",
        "-ic",
        type=bool,
        default=False,
        help="Invert CRPIX1/CRPIX2 values (testing option).",
    )
    parser.add_argument(
        "--output_dir",
        "-o",
        type=str,
        default="./AARPs_full_disk_pair",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dt_timestamp = str_to_datetime(args.timestamp)

    aarp_list = find_aarps_for_timestamp(
        timestamp_str=args.timestamp,
        sharp_nums=args.sharp_nums,
        max_sharps=args.max_sharps,
        aarp_base=Path(args.aarp_base),
    )
    if not aarp_list:
        print("No AARPs to plot - exiting.")
        return

    centroid_x = float(aarp_list[0].centroid_x)
    centroid_y = float(aarp_list[0].centroid_y)
    print(f"\nUsing centroid from AARP cutout: [{centroid_x:.2f}, {centroid_y:.2f}]")

    full_map, _, _, _, _header = load_sdo_image(
        timestamp_dt=dt_timestamp,
        channel=args.channel,
        invert_crpix=args.invert_crpix,
    )

    plot_full_disk_with_aarp_pair(
        aarp_list=aarp_list,
        full_map=full_map,
        centroid=(centroid_x, centroid_y),
        dt_timestamp=dt_timestamp,
        timestamp=args.timestamp,
        channel=args.channel,
        left_sharp_num=args.left_sharp,
        right_sharp_num=args.right_sharp,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

"""
check_alignment_aarps.py
------------------------
Verifies alignment between full-disk SDO/HMI images (from .nc/.npz data) and
precomputed AARP cutouts (saved by AARPs/get_aarps.py).

For a given timestamp the script:
  1. Loads the requested full-disk channel image and computes/uses centroid info.
  2. Discovers all AARP .h5 files active at that timestamp.
  3. Produces a multi-panel figure:
     - Top-left: full-disk image with stored AARP bounding rectangles overlaid.
     - For each AARP: HMI cutout (top) and requested channel cutout (bottom).

Usage
-----
    uv run python AARPs/check_alignment_aarps.py -t 20130201_0000 -c aia171
    uv run python AARPs/check_alignment_aarps.py -t 20130201_0000 -c aia304 -sn 1449 1450
"""

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import os

import h5py
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

from data_visualization.sharps.check_alignment import get_ar_rectangle_colors
from surya.utils.visualization_utils import (
    CHANNEL_COLORMAPS,
    # SDO_BASE,
    compute_vmin_vmax,
    load_sdo_image,
    str_to_datetime,
)
from dataloader.paths import DATA_ROOT
# from sdo_ml.plot_npz_from_tar import (
#     #get_full_path_from_timestamp,
#     #get_tar_from_timestamp,
#     #load_array_from_tar,
#     #load_npz,
# )


AARP_BASE = (DATA_ROOT / "AARPs")
DEFAULT_HMI_CHANNEL = "hmi_m"
AVAILABLE_AARP_CHANNELS = {"hmi_m", "aia131", "aia171", "aia304"}


@dataclass
class AARPRecord:
    sharp_num: int
    idx: int
    color: str
    path: Path
    x1: int
    y1: int
    x2: int
    y2: int
    x1_pad: int
    y1_pad: int
    x2_pad: int
    y2_pad: int
    centroid_x: float
    centroid_y: float


def _attr_int(attrs: h5py.AttributeManager, key: str, default: int = 0) -> int:
    val = attrs.get(key, default)
    if isinstance(val, np.ndarray):
        val = val.item()
    return int(val)


def _attr_float(
    attrs: h5py.AttributeManager, key: str, default: float = float("nan")
) -> float:
    val = attrs.get(key, default)
    if isinstance(val, np.ndarray):
        val = val.item()
    return float(val)


def find_aarps_for_timestamp(
    timestamp_str: str,
    sharp_nums: list[int] | None,
    max_sharps: int,
    aarp_base: Path,
) -> list[AARPRecord]:
    dt_timestamp = str_to_datetime(timestamp_str)
    year = dt_timestamp.strftime("%Y")
    month = dt_timestamp.strftime("%m")
    search_root = aarp_base / year / month

    if not search_root.exists():
        print(f"AARP directory not found: {search_root}")
        return []

    print(f"\nSearching AARPs for timestamp {timestamp_str} in {search_root} ...")
    matches = sorted(search_root.glob(f"*/SHARP_*_{timestamp_str}.h5"))
    if not matches:
        print("  No AARP files found for this timestamp.")
        return []

    if sharp_nums:
        sharp_set = set(sharp_nums)
        filtered: list[Path] = []
        for p in matches:
            try:
                with h5py.File(p, "r") as f:
                    sharp_num = int(f.attrs.get("sharp_num", p.parent.name))
            except OSError:
                continue
            if sharp_num in sharp_set:
                filtered.append(p)
        matches = filtered

    if max_sharps > 0:
        matches = matches[:max_sharps]

    colors = get_ar_rectangle_colors(len(matches))
    records: list[AARPRecord] = []

    for idx, path in enumerate(matches):
        try:
            with h5py.File(path, "r") as f:
                attrs = f.attrs
                sharp_num = int(attrs.get("sharp_num", path.parent.name))
                x1 = _attr_int(attrs, "x1")
                y1 = _attr_int(attrs, "y1")
                x2 = _attr_int(attrs, "x2")
                y2 = _attr_int(attrs, "y2")
                x1_pad = _attr_int(attrs, "x1_pad", x1)
                y1_pad = _attr_int(attrs, "y1_pad", y1)
                x2_pad = _attr_int(attrs, "x2_pad", x2)
                y2_pad = _attr_int(attrs, "y2_pad", y2)
                centroid_x = _attr_float(attrs, "centroid_x")
                centroid_y = _attr_float(attrs, "centroid_y")
                # if idx ==0:
                #     print(f" Loading first aarp: {sharp_num}")
                #     print(f" Metadata:")
                #     for key, val in attrs.items():
                #         print(f"  {key}: {val}")

        except OSError as exc:
            print(f"  Skipping unreadable AARP file {path}: {exc}")
            continue

        if not np.isfinite(centroid_x) or not np.isfinite(centroid_y):
            print(f"  Skipping {path}: missing centroid_x/centroid_y attrs")
            continue

        records.append(
            AARPRecord(
                sharp_num=sharp_num,
                idx=idx,
                color=colors[idx % len(colors)] if colors else "#d7191c",
                path=path,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                x1_pad=x1_pad,
                y1_pad=y1_pad,
                x2_pad=x2_pad,
                y2_pad=y2_pad,
                centroid_x=centroid_x,
                centroid_y=centroid_y,
            )
        )

    print(f"  Found {len(records)} AARP cutout(s).")
    return records


def _load_aarp_cutouts(
    path: Path, hmi_channel: str, channel: str
) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        if hmi_channel not in f:
            raise KeyError(f"Missing dataset '{hmi_channel}' in {path}")
        if channel not in f:
            raise KeyError(f"Missing dataset '{channel}' in {path}")
        hmi_cutout = np.asarray(f[hmi_channel])
        other_cutout = np.asarray(f[channel])
    return hmi_cutout, other_cutout


def plot_alignment_image_aarps(
    aarp_list: list[AARPRecord],
    full_map: np.ndarray,
    header: dict,
    centroid: tuple[float | float],
    dt_timestamp: datetime,
    timestamp: str,
    sharp_nums: list[int] | None,
    channel: str,
    hmi_channel: str,
    image_category: str = "surya_sdo",
    plot_cutouts: bool = True,
    legend: bool = True,
    plot_center: bool = True,
) -> None:
    n_ar = len(aarp_list)
    if n_ar <= 3:
        n_double_rows = 1
        n_cols = n_ar + 1
    else:
        n_double_rows = 1 + int(np.ceil((n_ar - 3) / 4.0))
        n_cols = 4

    n_rows = max(2, 2 * n_double_rows)
    fig_w = 5.4 * n_cols
    fig_h = 6.0 * n_double_rows

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(
        n_rows,
        n_cols,
        figure=fig,
        hspace=0.55,
        wspace=0.30,
        width_ratios=[1.9] + [1.0] * (n_cols - 1),
    )

    x_dim, y_dim = full_map.shape[1], full_map.shape[0]
    ax_fd = fig.add_subplot(gs[0:2, 0])

    if "hmi" in channel:
        cmap = CHANNEL_COLORMAPS.get(channel, "gray")
        norm = mcolors.Normalize(-300, 300)
    else:
        cmap = CHANNEL_COLORMAPS.get(channel, "gray")
        vmin, vmax = compute_vmin_vmax(full_map)
        norm = mcolors.Normalize(vmin, vmax)

    ax_fd.imshow(
        full_map, cmap=cmap, norm=norm, origin="lower", interpolation="nearest"
    )

    channel_str = channel.upper()
    if "hmi" in channel.lower():
        channel_str += " Magnetogram"
    ax_fd.set_title(
        f"{channel_str} ({x_dim}x{y_dim})  ·  {dt_timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
        fontsize=13,
        pad=10,
    )

    fixed_handles = []
    fixed_labels = []
    ar_handles = []
    ar_labels = []

    rsun_fix = header.get("rsun_fix_as", 976.0)
    cdelt1 = header.get("cdelt1", 0.6)
    if image_category == "sdo_ml":
        cdelt1 = 4.8

    rsun_px = rsun_fix / cdelt1
    # centroid_x, centroid_y = header.get("crpix1", x_dim / 2.0), header.get("crpix2", y_dim / 2.0)
    centroid_x, centroid_y = centroid

    circle_centroid = plt.Circle(
        (centroid_x, centroid_y),
        rsun_px,
        color="cyan",
        linewidth=1.5,
        linestyle="-",
        facecolor="none",
        alpha=0.6,
        fill=False,
        label=f"Solar limb (Centroid), r = {rsun_px:.0f} px",
    )
    ax_fd.add_patch(circle_centroid)
    fixed_handles.append(circle_centroid)
    fixed_labels.append(f"Solar limb (Centroid), r = {rsun_px:.0f} px")

    centroid_handle = ax_fd.plot(
        centroid_x,
        centroid_y,
        "w+",
        markersize=12,
        markeredgewidth=1.5,
        alpha=0.8,
        color="cyan",
    )[0]
    fixed_handles.append(centroid_handle)
    fixed_labels.append(f"Solar center centroid [{centroid_x:.0f}, {centroid_y:.0f}]")

    if plot_center:
        pixel_center_handle = ax_fd.plot(
            x_dim / 2.0,
            y_dim / 2.0,
            "w+",
            markersize=12,
            markeredgewidth=1.5,
            alpha=0.8,
            color="red",
        )[0]
        fixed_handles.append(pixel_center_handle)
        fixed_labels.append(f"{x_dim / 2:.0f}, {y_dim / 2:.0f} image center")

        circle_image_center = plt.Circle(
            (x_dim / 2.0, y_dim / 2.0),
            rsun_px,
            color="red",
            linewidth=1.5,
            linestyle="-",
            facecolor="none",
            alpha=0.6,
            fill=False,
            label=f"Solar limb (image center), r = {rsun_px:.0f} px",
        )
        ax_fd.add_patch(circle_image_center)
        fixed_handles.append(circle_image_center)
        fixed_labels.append(f"Solar limb (image center), r = {rsun_px:.0f} px")

    ax_fd.set_xlabel("x [pixel]", fontsize=10)
    ax_fd.set_ylabel("y [pixel]", fontsize=10)

    for i, rec in enumerate(aarp_list):
        if i < 3:
            row_base = 0
            col = i + 1
        else:
            block_idx = (i - 3) // 4
            row_base = 2 * (block_idx + 1)
            col = (i - 3) % 4

        # rect in full disk image
        rect = mpatches.Rectangle(
            (rec.x1, rec.y1),
            rec.x2 - rec.x1,
            rec.y2 - rec.y1,
            lw=1.8,
            edgecolor=rec.color,
            facecolor="none",
            linestyle="--",
            label=f"{rec.sharp_num} ({rec.idx})",
        )
        ax_fd.add_patch(rect)
        ar_handles.append(rect)
        ar_labels.append(f"{rec.sharp_num} ({rec.idx})")

        if not plot_cutouts:
            continue

        try:
            hmi_cutout, other_cutout = _load_aarp_cutouts(
                rec.path, hmi_channel=hmi_channel, channel=channel
            )
        except (OSError, KeyError) as exc:
            print(f"Skipping {rec.path}: {exc}")
            continue

        ax_hmi = fig.add_subplot(gs[row_base, col])

        hmi_norm = mcolors.Normalize(vmin=-300, vmax=300)
        ax_hmi.imshow(
            hmi_cutout,
            cmap=CHANNEL_COLORMAPS.get(hmi_channel, "gray"),
            norm=hmi_norm,
            origin="lower",
            interpolation="nearest",
        )
        ax_hmi.set_title(
            f"{rec.sharp_num} idx {rec.idx}\n{hmi_channel} ({hmi_cutout.shape[0]}x{hmi_cutout.shape[1]})",
            fontsize=9,
        )
        # Mirror check_alignment.py behavior: draw original (unpadded) box inside padded cutouts.
        original_w = rec.x2 - rec.x1
        original_h = rec.y2 - rec.y1
        original_offset_x = rec.x1 - rec.x1_pad
        original_offset_y = rec.y1 - rec.y1_pad
        if original_w > 0 and original_h > 0:
            original_rect_hmi = mpatches.Rectangle(
                (original_offset_x, original_offset_y),
                original_w,
                original_h,
                lw=1.8,
                edgecolor=rec.color,
                facecolor="none",
                linestyle="--",
            )
            ax_hmi.add_patch(original_rect_hmi)
        ax_hmi.set_xlabel("x [pixel]", fontsize=8)
        ax_hmi.set_ylabel("y [pixel]", fontsize=8)
        for spine in ax_hmi.spines.values():
            spine.set_edgecolor(rec.color)
            spine.set_linewidth(1.8)

        ax_ch = fig.add_subplot(gs[row_base + 1, col])

        ax_ch.imshow(
            other_cutout,
            cmap=CHANNEL_COLORMAPS.get(channel, "gray"),
            norm=norm,
            origin="lower",
            interpolation="nearest",
        )
        ax_ch.set_title(
            f"{rec.sharp_num} idx {rec.idx}\n{channel} ({other_cutout.shape[0]}x{other_cutout.shape[1]})",
            fontsize=9,
        )
        if original_w > 0 and original_h > 0:
            original_rect_ch = mpatches.Rectangle(
                (original_offset_x, original_offset_y),
                original_w,
                original_h,
                lw=1.8,
                edgecolor=rec.color,
                facecolor="none",
                linestyle="--",
            )
            ax_ch.add_patch(original_rect_ch)
        ax_ch.set_xlabel("x [pixel]", fontsize=8)
        ax_ch.set_ylabel("y [pixel]", fontsize=8)
        for spine in ax_ch.spines.values():
            spine.set_edgecolor(rec.color)
            spine.set_linewidth(1.8)

    if legend:
        leg1 = ax_fd.legend(
            fixed_handles, fixed_labels, loc="upper left", fontsize=7, framealpha=0.7
        )
        ax_fd.add_artist(leg1)
        if ar_handles:
            ax_fd.legend(
                ar_handles,
                ar_labels,
                loc="upper right",
                fontsize=7,
                ncol=max(1, n_ar // 6),
                framealpha=0.7,
            )

    year = dt_timestamp.strftime("%Y")
    month = dt_timestamp.strftime("%m")
    outfile_stem = (
        f"alignment_AARP_{timestamp}_full={channel}_cutouts={hmi_channel}-{channel}"
    )
    if sharp_nums:
        sharp_nums_str = "-".join(str(n) for n in sharp_nums)
        outfile_stem += f"_sharps={sharp_nums_str}"
    if image_category == "sdo_ml":
        outfile_stem += "_sdo_ml"
    outfile = outfile_stem + ".png"

    out_path = os.path.join(f"./AARPs_alignment_checks/{year}/{month}", outfile)
    os.makedirs(Path(out_path).parent, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved -> {out_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check alignment between full-disk SDO images and AARP cutouts at the same timestamp."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  uv run python AARPs/check_alignment_aarps.py -t 20130201_0000 -c aia171\n"
            "  uv run python AARPs/check_alignment_aarps.py -t 20130201_0000 -c aia304 -sn 1449 1450\n"
            "  uv run python AARPs/check_alignment_aarps.py -t 20130201_0000 --sdo_ml -c hmi_bz\n"
        ),
    )

    parser.add_argument(
        "-c",
        "--channel",
        default="hmi_m",
        help="Full-disk plotting channel and second cutout channel from AARP.",
    )
    parser.add_argument(
        "--hmi_channel",
        default=DEFAULT_HMI_CHANNEL,
        help="AARP dataset key used for the first cutout panel (default: hmi_m).",
    )
    parser.add_argument(
        "--sharp_nums",
        "-sn",
        nargs="+",
        type=int,
        default=None,
        metavar="SHARP",
        help="Optional subset of HARP numbers (e.g. -sn 1449 1450 1451)",
    )
    parser.add_argument(
        "--timestamp",
        "-t",
        type=str,
        default="20120306_2300",
        help="Timestamp, format '%Y%m%d_%H%M'",
    )
    parser.add_argument(
        "--invert-crpix",
        "-ic",
        type=bool,
        default=False,
        help="Invert CRPIX1/CRPIX2 values (testing option).",
    )
    parser.add_argument(
        "--max_sharps",
        type=int,
        default=7,
        help="Maximum number of AARP cutouts to plot.",
    )
    parser.add_argument(
        "--sdo_ml",
        action="store_true",
        help="Use 512x512 data if available.",
    )
    parser.add_argument(
        "--use_aia_crpix",
        "-uac",
        action="store_true",
        help="Use CRPIX values from AIA171 for centroid computation.",
    )
    parser.add_argument(
        "--aarp_base",
        type=str,
        default=str(AARP_BASE),
        help=f"Root AARP directory (default: {AARP_BASE})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.hmi_channel not in AVAILABLE_AARP_CHANNELS:
        raise ValueError(
            f"Unsupported --hmi_channel '{args.hmi_channel}'. "
            f"Expected one of {sorted(AVAILABLE_AARP_CHANNELS)}"
        )
    if args.channel not in AVAILABLE_AARP_CHANNELS and not args.sdo_ml:
        # In sdo_ml mode users may intentionally choose hmi_bz as full map channel.
        raise ValueError(
            f"Unsupported --channel '{args.channel}' for AARP cutouts. "
            f"Expected one of {sorted(AVAILABLE_AARP_CHANNELS)}"
        )

    dt_timestamp = str_to_datetime(args.timestamp)
    if args.channel == "hmi_m" and args.sdo_ml:
        full_map_channel = "hmi_bz"
    else:
        full_map_channel = args.channel

    aarp_list = find_aarps_for_timestamp(
        timestamp_str=args.timestamp,
        sharp_nums=args.sharp_nums,
        max_sharps=args.max_sharps,
        aarp_base=Path(args.aarp_base),
    )
    if not aarp_list:
        print("No AARPs to plot - exiting.")
        return

    # Use only the centroid stored during AARP extraction.
    centroid_x = float(aarp_list[0].centroid_x)
    centroid_y = float(aarp_list[0].centroid_y)
    print(f"\nUsing centroid from AARP cutout: [{centroid_x:.2f}, {centroid_y:.2f}]")

    if args.sdo_ml:
        raise NotImplementedError(
            "Loading from SDO-ML .npz files is not implemented yet. Please use --sdo_ml option with --channel set to a non-HMI channel to load the full map from SDO-ML but still use the AARP cutouts from Surya SDO data for now."
        )

    else:
        full_map, _, _, _, header = load_sdo_image(
            timestamp_dt=dt_timestamp,
            channel=full_map_channel,
            invert_crpix=args.invert_crpix,
        )
        header["crpix1"] = centroid_x
        header["crpix2"] = centroid_y
        # header["original_crpix1"] = centroid_x
        # header["original_crpix2"] = centroid_y

    plot_alignment_image_aarps(
        aarp_list=aarp_list,
        full_map=full_map,
        header=header,
        centroid=(centroid_x, centroid_y),
        dt_timestamp=dt_timestamp,
        timestamp=args.timestamp,
        sharp_nums=args.sharp_nums,
        channel=args.channel,
        hmi_channel=args.hmi_channel,
        image_category="sdo_ml" if args.sdo_ml else "surya_sdo",
        plot_cutouts=False,  # only rectangles
        legend=False,
        plot_center=False,
    )


if __name__ == "__main__":
    main()


# ###an you a) create a second, optimized version of @AARPs/get_aarps.py (faster, less memory usage if possible, clean up redundancies...) b) create a script that takes in a starting month, and an ending month (both betwenn 05-2010 and
#   12-2024, then iterates over the months, for each timestamp within one month, it calls the optimized  @AARPs/get_aarps.py . It should be able to parallize different timestamps across different cpus if available, only let the main
#   process print debug updates, the others should only print, when they are finished for the timestamps
#   ##

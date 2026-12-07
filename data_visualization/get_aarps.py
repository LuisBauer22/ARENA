"""
get_aarps.py
------------------
Extracts cut-out boxes from Surya-SDO HMI Magnetograms and AIA EUV images across
channels HMI_M, AIA131, AIA171, and AIA304, using the HMI_M centroid for alignment
and applying AARP-style padding (size-based + longitude-based, see get_aarp_padding()).

For a given timestamp the script:
  1. Loads the HMI_M channel from the nc file and computes the solar disk centroid.
  2. Loads the corresponding SHARPs for that timestamp.
  3. For each SHARP, computes the padded cutout coordinates (same coords for all channels).
  4. Extracts cutouts from HMI_M, AIA131, AIA171, AIA304 using those coordinates.
  5. Saves each SHARP/timestamp as a separate .h5 file (float32).

Output file naming:  <output_dir>/<year>/<month>/SHARP_<harp_num>_<timestamp>.h5
HDF5 layout:
  /hmi_m      (H, W) float32
  /aia131     (H, W) float32
  /aia171     (H, W) float32
  /aia304     (H, W) float32
  attrs:  sharp_num, timestamp, x1, x2, y1, y2 (original), x1_pad, x2_pad, y1_pad, y2_pad

Usage
-----
    uv run python AARPs/get_aarps.py -t 20130201_0000
    uv run python AARPs/get_aarps.py -t 20120315_1200 --sharp_nums 1449 1450
    uv run python AARPs/get_aarps.py -t 20140315_1200 -o /path/to/output
"""

import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import h5py

from sharps.sharp_utils import (
    find_matching_sharps,
    get_short_sharp_dicts,
    resolve_paths,
    SHARP_BASE,
    # mirror_coords_across_center,
    load_sharp_map,
    datetime_to_sharp_str,
)
from sharps.centroid_utils import compute_threshold_centroid
from sharps.check_alignment import (
    get_ar_dict,
    get_ar_rectangle_colors,
    get_rectangle_corners_notebook,
    get_aarp_padding,
    AR_DICT,
)
from surya.utils.visualization_utils import (
    SDO_BASE,
    str_to_datetime,
    load_sdo_image,
)
from dataloader.paths import DATA_ROOT


CHANNELS = ["hmi_m", "aia131", "aia171", "aia304"]
DEFAULT_OUTPUT_DIR = str(DATA_ROOT / "AARPs")  # "./AARPs_output"


# ---------------------------------------------------------------------------
# Core extraction helpers
# ---------------------------------------------------------------------------


def load_hmi_with_centroid(dt_timestamp: datetime) -> tuple[np.ndarray, dict, float]:
    """Load the HMI_M image and compute the solar disk centroid.

    Returns
    -------
    hmi_full : (H, W) ndarray
    header   : dict with at minimum 'crpix1', 'crpix2', 'rsun_obs', 'cdelt1'
    image_scale : float  arcsec / pixel
    """
    hmi_full, _, _, _, header = load_sdo_image(
        timestamp_dt=dt_timestamp, channel="hmi_m", invert_crpix=False
    )

    print(
        f"  Header rsun_fix_as: {int(header['rsun_fix_as'])}  rsun_obs: {int(header['rsun_obs'])}"
    )
    circle_rad = header["rsun_fix_as"]

    # Override cdelt1 to the nominal HMI plate scale (consistent with SHARP CEA metadata)
    header["cdelt1"] = 0.6
    header["cdelt2"] = 0.6

    signal_centroid = compute_threshold_centroid(
        data=hmi_full,
        header=header,
        timestamp=dt_timestamp,
        plot=False,
        channel="hmi_m",
        circle_rad=circle_rad,
        invert_crpix=False,
    )

    header["crpix1"] = signal_centroid["centroid_px"][0]
    header["crpix2"] = signal_centroid["centroid_px"][1]

    image_scale = header["cdelt1"]
    return hmi_full, header, image_scale


def build_ar_list(
    dt_timestamp: datetime,
    sharp_month_dir: Path,
    sharp_nums: list[int] | None,
    max_sharps: int,
) -> list[AR_DICT]:
    """Discover active HARPs and build the AR metadata list."""
    print(f"\nSearching HARPs for {dt_timestamp.strftime('%Y-%m-%d %H:%M')} …")
    harp_dirs = find_matching_sharps(sharp_month_dir, sharp_nums=sharp_nums)
    harps = get_short_sharp_dicts(harp_dirs, dt_timestamp)
    print(f"  Found {len(harps)} active region(s).")

    if not harps:
        return []

    ar_list: list[AR_DICT] = []
    colors = get_ar_rectangle_colors(len(harps))
    for idx, harp in enumerate(harps):
        ar = get_ar_dict(harp, colors[idx % len(colors)], idx)
        if ar is not None:
            ar_list.append(ar)
        if len(ar_list) >= max_sharps:
            print(f"  Reached max_sharps={max_sharps}, stopping.")
            break

    return ar_list


def compute_cutout_coords(
    ar: AR_DICT,
    full_map_center: tuple[float, float],
    image_scale: float,
    rsun_obs: float,
    image_width: int,
    image_height: int,
    index: int,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Return original and padded cutout pixel coordinates for one SHARP.

    Returns (x1, y1, x2, y2, x1_pad, y1_pad, x2_pad, y2_pad).
    All coordinates are clamped to image bounds.
    """
    x1, y1, x2, y2, _cx, _cy = get_rectangle_corners_notebook(
        sharp_map_meta=ar,
        full_map_center=full_map_center,
        image_scale=image_scale,
        channel="hmi_m",
        mode="scale_rsun_obs",
        pad=0,
        rsun_obs=rsun_obs,
        index=index,
        image_category="surya_sdo",
    )

    x1_pad, x2_pad, y1_pad, y2_pad = get_aarp_padding(
        x1,
        x2,
        y1,
        y2,
        image_center_x=image_width / 2.0,
        image_center_y=image_height / 2.0,
    )

    # Clamp to valid image range
    x1_pad = max(0, x1_pad)
    y1_pad = max(0, y1_pad)
    x2_pad = min(image_width, x2_pad)
    y2_pad = min(image_height, y2_pad)

    return x1, y1, x2, y2, x1_pad, y1_pad, x2_pad, y2_pad


def _to_h5_attr(val):
    """Convert a value to an h5py-storable scalar (str → bytes, None → 'N/A')."""
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return val
    return str(val)


def save_aarp(
    out_path: Path,
    cutouts: dict[str, np.ndarray],
    sharp_num: int,
    timestamp_str: str,
    coords: dict,
    sharp_header: dict,
) -> None:
    """Write one AARP record to an HDF5 file (float32, gzip-compressed)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        for ch, data in cutouts.items():
            f.create_dataset(
                ch, data=data.astype(np.float32), compression="gzip", compression_opts=4
            )
        f.attrs["sharp_num"] = sharp_num
        f.attrs["timestamp"] = timestamp_str
        for key, val in coords.items():
            f.attrs[key] = _to_h5_attr(val)
        for key, val in sharp_header.items():
            if not key:  # skip blank FITS keys
                continue
            try:
                f.attrs[key] = _to_h5_attr(val)
            except Exception as e:
                print(f"    Warning: skipping header key '{key}' ({e})")
    print(f"    Saved → {out_path}")


# ---------------------------------------------------------------------------
# Main extraction function
# ---------------------------------------------------------------------------


def extract_aarps_for_timestamp(
    timestamp_str: str,
    sharp_nums: list[int] | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    max_sharps: int = 50,
) -> None:
    """Extract and save AARP cutouts for all (or selected) SHARPs at one timestamp.

    Parameters
    ----------
    timestamp_str : str
        Timestamp in '%Y%m%d_%H%M' format, e.g. '20130201_0000'.
    sharp_nums : list[int] | None
        If given, only process these HARP numbers. Default: all active HARPs.
    output_dir : str | Path
        Root directory for output .h5 files.
    max_sharps : int
        Safety cap on the number of HARPs processed per timestamp.
    """
    dt = str_to_datetime(timestamp_str)
    year = dt.strftime("%Y")
    month = dt.strftime("%m")

    # ── 1. HMI_M image + centroid ─────────────────────────────────────────
    print(f"\n[{timestamp_str}] Loading HMI_M and computing centroid …")
    hmi_full, header, image_scale = load_hmi_with_centroid(dt)

    image_height, image_width = hmi_full.shape
    full_map_center = (header["crpix1"], header["crpix2"])
    rsun_obs = header["rsun_obs"]
    print(
        f"  Centroid: ({full_map_center[0]:.1f}, {full_map_center[1]:.1f}),  "
        f"rsun_obs={rsun_obs:.1f} arcsec"
    )

    # ── 2. Discover SHARPs ────────────────────────────────────────────────
    sharp_month_dir, _ = resolve_paths(dt, SHARP_BASE, SDO_BASE)
    ar_list = build_ar_list(dt, sharp_month_dir, sharp_nums, max_sharps)
    if not ar_list:
        print("  No valid SHARPs found – skipping timestamp.")
        return

    # ── 3. Load all EUV channels (same nc file, one call per channel) ─────
    print(f"\n[{timestamp_str}] Loading EUV channels …")
    channel_images: dict[str, np.ndarray] = {"hmi_m": hmi_full}
    for ch in ["aia131", "aia171", "aia304"]:
        print(f"  Loading {ch} …")
        img, _, _, _, _ = load_sdo_image(timestamp_dt=dt, channel=ch)
        channel_images[ch] = img

    # ── 4. Extract and save one .h5 per SHARP ─────────────────────────────
    print(f"\n[{timestamp_str}] Extracting {len(ar_list)} SHARP cutout(s) …")
    for i, ar in enumerate(ar_list):
        x1, y1, x2, y2, x1_pad, y1_pad, x2_pad, y2_pad = compute_cutout_coords(
            ar=ar,
            full_map_center=full_map_center,
            image_scale=image_scale,
            rsun_obs=rsun_obs,
            image_width=image_width,
            image_height=image_height,
            index=i,
        )

        if x2_pad <= x1_pad or y2_pad <= y1_pad:
            print(f"  SHARP {ar.sharp_num}: degenerate box after clamping, skipping.")
            continue

        print(
            f"  SHARP {ar.sharp_num}: box ({x1},{y1})→({x2},{y2})  "
            f"padded ({x1_pad},{y1_pad})→({x2_pad},{y2_pad})"
        )

        cutouts: dict[str, np.ndarray] = {}
        for ch, img in channel_images.items():
            cutouts[ch] = img[y1_pad:y2_pad, x1_pad:x2_pad].copy()

        out_path = (
            Path(output_dir)
            / year
            / month
            / str(ar.sharp_num)
            / f"SHARP_{ar.sharp_num}_{timestamp_str}.h5"
        )
        coords = dict(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            x1_pad=x1_pad,
            y1_pad=y1_pad,
            x2_pad=x2_pad,
            y2_pad=y2_pad,
        )
        t_rec_str = datetime_to_sharp_str(dt)
        harp_dir = sharp_month_dir / str(ar.sharp_num)
        _, sharp_header = load_sharp_map(
            harp_dir=harp_dir,
            num=ar.sharp_num,
            t_rec_str=t_rec_str,
            idx=i,
            params=ar.params,
            get_data=False,
            get_header=True,
        )
        if sharp_header is None:
            raise ValueError(
                f"Failed to load SHARP header for HARP {ar.sharp_num} at T_REC {t_rec_str}. Cannot proceed without SHARP metadata."
            )
            # print(f"  Warning: Failed to load SHARP header for HARP {ar.sharp_num} at T_REC {t_rec_str}. Proceeding without SHARP metadata.")
            # sharp_header = {}

        #     def load_sharp_map(
        # harp_dir: Path, num: int, t_rec_str: str, idx: int,
        # params: dict | None = None

        coords["centroid_x"] = full_map_center[0]
        coords["centroid_y"] = full_map_center[1]

        save_aarp(
            out_path,
            cutouts,
            sharp_num=ar.sharp_num,
            timestamp_str=timestamp_str,
            coords=coords,
            sharp_header=sharp_header,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract AARP multi-channel cutouts (.h5) for a given SDO timestamp.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  uv run python AARPs/get_aarps.py -t 20130201_0000\n"
            "  uv run python AARPs/get_aarps.py -t 20130201_0000 --sharp_nums 1449 1450\n"
            "  uv run python AARPs/get_aarps.py -t 20130201_0000 -o /scratch/aarps\n"
        ),
    )
    parser.add_argument(
        "--timestamp",
        "-t",
        type=str,
        default="20120306_2300",
        help="Timestamp in %%Y%%m%%d_%%H%%M format (default: 20120306_2300)",
    )
    parser.add_argument(
        "--sharp_nums",
        "-sn",
        nargs="+",
        type=int,
        default=None,
        metavar="HARP",
        help="Optional subset of HARP numbers to extract (e.g. -sn 1449 1450)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Root output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--max_sharps",
        type=int,
        default=50,
        help="Maximum number of SHARPs to process per timestamp (default: 50)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extract_aarps_for_timestamp(
        timestamp_str=args.timestamp,
        sharp_nums=args.sharp_nums,
        output_dir=args.output,
        max_sharps=args.max_sharps,
    )

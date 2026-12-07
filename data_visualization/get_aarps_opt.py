"""
get_aarps_opt.py  –  optimised AARP cutout extractor
-----------------------------------------------------
Same interface as get_aarps.py but faster and lighter:

  • Opens the .nc file exactly ONCE per timestamp — all 4 channels loaded
    in a single xarray pass (vs. 4 separate file opens in the original).
  • SHARP metadata comes from CSV + a single lightweight FITS header read
    (astropy getheader — header bytes only, no image data). NAXIS1/NAXIS2
    are only available there; all other WCS keys come from the CSV.
  • sunpy is not imported in the hot path.

Returns the number of SHARPs saved (useful for the batch runner).

Usage (identical to get_aarps.py):
    uv run python AARPs/get_aarps_opt.py -t 20140611_0000
    uv run python AARPs/get_aarps_opt.py -t 20140611_0000 --sharp_nums 4186
    uv run python AARPs/get_aarps_opt.py -t 20140611_0000 -o /path/to/output
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import h5py
import xarray as xr
from astropy.io import fits as astropy_fits
from dataloader.paths import DATA_ROOT

from sharps.sharp_utils import (
    find_matching_sharps,
    get_short_sharp_dicts,
    resolve_paths,
    SHARP_BASE,
    # mirror_coords_across_center,
    datetime_to_sharp_str,
    fits_filename_from_trec,
)
from sharps.centroid_utils import compute_threshold_centroid
from sharps.check_alignment import get_aarp_padding
from surya.utils.visualization_utils import (
    SDO_BASE,
    str_to_datetime,
    nc_path_for_dt,
    get_nc_header,
    # NC_META_DEFAULT,
)


CHANNELS = ["hmi_m", "aia131", "aia171", "aia304"]
DEFAULT_OUTPUT_DIR = str(DATA_ROOT / "AARPs")
_RSUN_FIX_AS = 976.0
_HMI_SCALE = 0.6  # arcsec/px (nominal, override from file)


# ---------------------------------------------------------------------------
# HDF5 attribute serialisation
# ---------------------------------------------------------------------------


def _to_h5_attr(val):
    """Convert any value to an h5py-storable scalar."""
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return val
    return str(val)


# ---------------------------------------------------------------------------
# Single-pass NC loader
# ---------------------------------------------------------------------------


def load_all_sdo_channels(
    dt: datetime,
    channels: list[str] = CHANNELS,
) -> tuple[dict[str, np.ndarray], dict]:
    """Open the SDO .nc file once and return all channel images + HMI header.

    Returns
    -------
    images : channel_name → (H, W) float32 ndarray
    hmi_header : WCS/observer dict extracted from the HMI_M variable metadata
    """
    filepath = nc_path_for_dt(dt)
    if not filepath.exists():
        raise FileNotFoundError(f"SDO file not found: {filepath}")

    images: dict[str, np.ndarray] = {}
    hmi_header: dict = {}

    with xr.open_dataset(
        str(filepath), engine="h5netcdf", chunks=None, cache=False
    ) as ds:
        for ch in channels:
            if ch not in ds.data_vars:
                raise ValueError(
                    f"Channel '{ch}' not in {filepath}. Available: {list(ds.data_vars)}"
                )
            images[ch] = ds[ch].values.astype(np.float32)

            if ch == "hmi_m":
                var = ds[ch]
                wcs_meta: dict | None = None
                for meta_key in ("meta_1", "meta_0"):
                    if meta_key in var.attrs:
                        try:
                            raw = var.attrs[meta_key]
                            wcs_meta = (
                                json.loads(raw) if isinstance(raw, str) else dict(raw)
                            )
                            break
                        except Exception:
                            continue
                if wcs_meta is None:
                    wcs_meta = {}
                hmi_header = get_nc_header(
                    wcs_meta, images["hmi_m"], invert_crpix=False
                )

    return images, hmi_header


# ---------------------------------------------------------------------------
# Centroid computation
# ---------------------------------------------------------------------------


def compute_hmi_centroid(
    hmi_data: np.ndarray,
    header: dict,
    dt: datetime,
) -> tuple[float, float]:
    """Compute the solar disk centroid from HMI_M and return (cx, cy) in pixels.

    Also normalises cdelt to 0.6 arcsec/px (in-place on *header*).
    """
    header["cdelt1"] = _HMI_SCALE
    header["cdelt2"] = _HMI_SCALE

    circle_rad = header.get("rsun_fix_as") or _RSUN_FIX_AS
    print(
        f"  Header rsun_fix_as: {int(circle_rad)}  rsun_obs: {int(header.get('rsun_obs', _RSUN_FIX_AS))}"
    )

    result = compute_threshold_centroid(
        data=hmi_data,
        header=header,
        timestamp=dt,
        plot=False,
        channel="hmi_m",
        circle_rad=circle_rad,
        invert_crpix=False,
    )
    cx, cy = result["centroid_px"]
    header["crpix1"] = cx
    header["crpix2"] = cy
    return cx, cy


# ---------------------------------------------------------------------------
# Fast FITS header-only load (for NAXIS1/NAXIS2 — not in the CSV)
# ---------------------------------------------------------------------------


def _load_fits_naxis(
    harp_dir: Path, sharp_num: int, t_rec_str: str
) -> tuple[int, int] | None:
    """Read NAXIS1/NAXIS2 from the FITS header without loading image data.

    Returns (naxis1, naxis2) or None if the file is not found.
    astropy.io.fits.getheader reads only the header block — typically < 10 KB.
    """
    filename = fits_filename_from_trec(sharp_num, t_rec_str)
    path = harp_dir / filename
    if not path.exists():
        print(f"  SHARP FITS not found: {path}")
        return None
    try:
        hdr = astropy_fits.getheader(str(path), ext=1)
        return int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
    except Exception as e:
        print(f"  Could not read FITS header for HARP {sharp_num}: {e}")
        return None


# ---------------------------------------------------------------------------
# AR discovery (CSV + lightweight FITS header for dimensions)
# ---------------------------------------------------------------------------


def build_ar_params(
    sharp_month_dir: Path,
    dt: datetime,
    sharp_nums: list[int] | None,
    max_sharps: int,
) -> list[dict]:
    """Return enriched param dicts for active HARPs at *dt*.

    Each element is the CSV row (DictReader) augmented with:
      _naxis1, _naxis2   – patch pixel dimensions (from FITS header, header-only read)
      _harp_dir          – Path to the HARP directory
    """
    print(f"\nSearching HARPs for {dt.strftime('%Y-%m-%d %H:%M')} …")
    harp_dirs = find_matching_sharps(sharp_month_dir, sharp_nums=sharp_nums)
    harps = get_short_sharp_dicts(harp_dirs, dt)
    print(f"  Found {len(harps)} active region(s).")

    t_rec_str = datetime_to_sharp_str(dt)
    results = []
    for harp in harps:
        p = dict(harp["params"])  # copy so we don't mutate the csv row
        sharp_num = int(p.get("HARPNUM", 0)) or int(harp["harp_dir"].name)

        naxis = _load_fits_naxis(harp["harp_dir"], sharp_num, t_rec_str)
        if naxis is None:
            print(f"  SHARP {sharp_num}: FITS not found, skipping.")
            continue
        p["_naxis1"], p["_naxis2"] = naxis
        p["_harp_dir"] = harp["harp_dir"]
        results.append(p)

        if len(results) >= max_sharps:
            print(f"  Reached max_sharps={max_sharps}, stopping.")
            break

    return results


# ---------------------------------------------------------------------------
# Coordinate math (inlined from get_rectangle_corners_notebook / scale_rsun_obs)
# ---------------------------------------------------------------------------


def _cutout_coords(
    p: dict,
    centroid: tuple[float, float],
    image_scale: float,
    rsun_obs: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Return (x1, y1, x2, y2, x1_pad, y1_pad, x2_pad, y2_pad).

    Replicates get_rectangle_corners_notebook(mode='scale_rsun_obs',
    image_category='surya_sdo') + get_aarp_padding, fully inlined so that
    no AR_DICT / sunpy object is needed.
    """
    naxis1 = float(p["_naxis1"])
    naxis2 = float(p["_naxis2"])
    crpix1 = float(p["CRPIX1"])
    crpix2 = float(p["CRPIX2"])
    cdelt1 = float(p["CDELT1"])

    # scale_rsun_obs, surya_sdo branch: imcrpix = centroid (always, because
    # the condition scale_factor > 49/0.6 AND < 0.51/0.6 is never satisfied)
    cx, cy = centroid
    scale_factor = (cdelt1 / image_scale) * (_RSUN_FIX_AS / rsun_obs)

    x1 = int(cx + scale_factor * (crpix1 - naxis1))
    y1 = int(cy + scale_factor * (crpix2 - naxis2))
    x2 = int(cx + scale_factor * crpix1)
    y2 = int(cy + scale_factor * crpix2)

    x1_pad, x2_pad, y1_pad, y2_pad = get_aarp_padding(
        x1,
        x2,
        y1,
        y2,
        image_center_x=image_width / 2.0,
        image_center_y=image_height / 2.0,
    )

    x1_pad = max(0, x1_pad)
    y1_pad = max(0, y1_pad)
    x2_pad = min(image_width, x2_pad)
    y2_pad = min(image_height, y2_pad)

    return x1, y1, x2, y2, x1_pad, y1_pad, x2_pad, y2_pad


# ---------------------------------------------------------------------------
# HDF5 save
# ---------------------------------------------------------------------------


def save_aarp(
    out_path: Path,
    cutouts: dict[str, np.ndarray],
    sharp_num: int | str,
    timestamp_str: str,
    coords: dict,
    sharp_meta: dict,
) -> None:
    """Write one AARP record to a gzip-compressed HDF5 file (float32)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        for ch, data in cutouts.items():
            f.create_dataset(
                ch,
                data=data.astype(np.float32),
                compression="gzip",
                compression_opts=4,
            )
        f.attrs["sharp_num"] = int(sharp_num)
        f.attrs["timestamp"] = timestamp_str
        for key, val in coords.items():
            f.attrs[key] = _to_h5_attr(val)
        for key, val in sharp_meta.items():
            if not key or key.startswith("_"):
                continue  # skip blank FITS keys and internal fields
            try:
                f.attrs[key] = _to_h5_attr(val)
            except Exception as e:
                print(f"    Warning: skipping metadata key '{key}': {e}")
    print(f"    Saved → {out_path}")


# ---------------------------------------------------------------------------
# Main extraction
# ---------------------------------------------------------------------------


def extract_aarps_for_timestamp(
    timestamp_str: str,
    sharp_nums: list[int] | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    max_sharps: int = 50,
) -> int:
    """Extract and save AARP cutouts for all (or selected) SHARPs at one timestamp.

    Returns the number of SHARP cutouts successfully saved.

    Parameters
    ----------
    timestamp_str : str   '%Y%m%d_%H%M' format, e.g. '20140611_0000'.
    sharp_nums    : list[int] | None   Restrict to these HARP numbers (default: all).
    output_dir    : str | Path         Root output directory.
    max_sharps    : int                Safety cap per timestamp.
    """
    dt = str_to_datetime(timestamp_str)
    year, month = dt.strftime("%Y"), dt.strftime("%m")

    # ── 1. Load all channels in a single NC open ──────────────────────────
    print(f"\n[{timestamp_str}] Loading all SDO channels …")
    images, hmi_header = load_all_sdo_channels(dt, CHANNELS)

    # ── 2. Compute HMI centroid ───────────────────────────────────────────
    print(f"[{timestamp_str}] Computing HMI centroid …")
    cx, cy = compute_hmi_centroid(images["hmi_m"], hmi_header, dt)
    rsun_obs = hmi_header.get("rsun_obs") or _RSUN_FIX_AS
    image_height, image_width = images["hmi_m"].shape
    print(f"  Centroid: ({cx:.1f}, {cy:.1f}),  rsun_obs={rsun_obs:.1f} arcsec")

    # ── 3. Discover SHARPs from CSV (no FITS load) ────────────────────────
    sharp_month_dir, _ = resolve_paths(dt, SHARP_BASE, SDO_BASE)
    ar_params = build_ar_params(
        dt=dt,
        sharp_month_dir=sharp_month_dir,
        sharp_nums=sharp_nums,
        max_sharps=max_sharps,
    )
    if not ar_params:
        print("  No valid SHARPs found – skipping timestamp.")
        return 0

    # ── 4. Extract and save one .h5 per SHARP ─────────────────────────────
    print(f"\n[{timestamp_str}] Extracting {len(ar_params)} SHARP cutout(s) …")
    n_saved = 0
    for p in ar_params:
        try:
            sharp_num = int(p["HARPNUM"])
        except (KeyError, ValueError):
            sharp_num = int(Path(p["_harp_dir"]).name)

        try:
            x1, y1, x2, y2, x1_pad, y1_pad, x2_pad, y2_pad = _cutout_coords(
                p,
                centroid=(cx, cy),
                image_scale=_HMI_SCALE,
                rsun_obs=rsun_obs,
                image_width=image_width,
                image_height=image_height,
            )
        except (KeyError, ValueError) as e:
            print(f"  SHARP {sharp_num}: coord error ({e}), skipping.")
            continue

        if x2_pad <= x1_pad or y2_pad <= y1_pad:
            print(f"  SHARP {sharp_num}: degenerate box after clamping, skipping.")
            continue

        print(
            f"  SHARP {sharp_num}: box ({x1},{y1})→({x2},{y2})"
            f"  padded ({x1_pad},{y1_pad})→({x2_pad},{y2_pad})"
        )

        cutouts = {
            ch: images[ch][y1_pad:y2_pad, x1_pad:x2_pad].copy() for ch in CHANNELS
        }

        coords = dict(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            x1_pad=x1_pad,
            y1_pad=y1_pad,
            x2_pad=x2_pad,
            y2_pad=y2_pad,
            centroid_x=cx,
            centroid_y=cy,
        )

        out_path = (
            Path(output_dir)
            / year
            / month
            / str(sharp_num)
            / f"SHARP_{sharp_num}_{timestamp_str}.h5"
        )
        save_aarp(
            out_path,
            cutouts,
            sharp_num=sharp_num,
            timestamp_str=timestamp_str,
            coords=coords,
            sharp_meta=p,
        )
        n_saved += 1

    return n_saved


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract AARP multi-channel cutouts (.h5) for a given SDO timestamp.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  uv run python AARPs/get_aarps_opt.py -t 20140611_0000\n"
            "  uv run python AARPs/get_aarps_opt.py -t 20140611_0000 --sharp_nums 4186\n"
            "  uv run python AARPs/get_aarps_opt.py -t 20140611_0000 -o /scratch/aarps\n"
        ),
    )
    parser.add_argument(
        "--timestamp",
        "-t",
        type=str,
        default="20140611_0000",
        help="Timestamp in %%Y%%m%%d_%%H%%M format",
    )
    parser.add_argument(
        "--sharp_nums",
        "-sn",
        nargs="+",
        type=int,
        default=None,
        metavar="HARP",
        help="Restrict to these HARP numbers",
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
        help="Max SHARPs per timestamp (default: 50)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    n = extract_aarps_for_timestamp(
        timestamp_str=args.timestamp,
        sharp_nums=args.sharp_nums,
        output_dir=args.output,
        max_sharps=args.max_sharps,
    )
    print(f"\nDone — {n} SHARP cutout(s) saved.")

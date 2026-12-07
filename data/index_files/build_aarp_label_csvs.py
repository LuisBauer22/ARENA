#!/usr/bin/env python3
"""Build per-HARP label CSVs by scanning AARP .h5 files.

Reads normalized flare catalogs, scans $BZ_DATA_ROOT/AARPs for HDF5 files,
and writes one CSV per HARP with:
- harp_id
- timestamp
- filepath (relative to root directory)
- label (binary)
- lookahead_hours

Label rule:
    label = 1 iff any flare of selected class is in (t, t + lookahead]
    label = 0 otherwise
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from dataloader.paths import DATA_ROOT, REPO_ROOT

# Filename convention: SHARP_<harp_id>_<YYYYMMDD>_<HHMM>.h5
H5_NAME_RE = re.compile(r"^SHARP_(\d+)_(\d{8})_(\d{4})\.h5$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create per-HARP CSVs with binary flare labels from AARP .h5 files."
    )
    parser.add_argument(
        "--swan-csv",
        default=str(REPO_ROOT / "data/Flare_dataset/per_AR_dataset/all_flare_entries_SWAN_normalized.csv"),
        help="Path to all_flare_entries_SWAN_normalized.csv",
    )
    parser.add_argument(
        "--flaredb-csv",
        default=str(REPO_ROOT / "data/Flare_dataset/per_AR_dataset/Flare_DB_normalized.csv"),
        help="Path to Flare_DB_normalized.csv",
    )
    parser.add_argument(
        "--aarp-root",
        default=str(DATA_ROOT / "AARPs"),
        help="Root directory containing AARP .h5 files",
    )
    parser.add_argument(
        "--out-dir",
        default="./aarps",
        help="Output directory for per-HARP CSV files",
    )
    parser.add_argument(
        "--lookahead-hours",
        type=float,
        default=24.0,
        help="Prediction horizon in hours (default: 24)",
    )

    #https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/multi/l2/data/xrsf-l2-flrpt_science/
    parser.add_argument(
        "--flare-classes",
        nargs="+",
        default=["M", "X"],
        help="Flare classes considered positive (default: M X)",
    )
    return parser.parse_args()


def load_catalog(path: Path, flare_classes: set[str]) -> pd.DataFrame:
    df = pd.read_csv(path)

    required_cols = {"harp_id", "flare_start", "flare_class"}
    missing = required_cols - set(df.columns)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"{path} is missing required columns: {missing_str}")

    df["harp_id"] = pd.to_numeric(df["harp_id"], errors="coerce")
    df["flare_start"] = pd.to_datetime(df["flare_start"], errors="coerce")
    df["flare_class"] = df["flare_class"].astype(str).str.strip().str.upper()

    df = df.dropna(subset=["harp_id", "flare_start", "flare_class"])
    df["harp_id"] = df["harp_id"].astype(int)
    df = df[df["flare_class"].isin(flare_classes)]

    return df[["harp_id", "flare_start", "flare_class"]]


def build_flare_index(flares: pd.DataFrame) -> dict[int, np.ndarray]:
    """Return {harp_id: sorted flare_start_ns} for fast window queries."""
    out: dict[int, np.ndarray] = {}
    for harp_id, grp in flares.groupby("harp_id"):
        ns = grp["flare_start"].values.astype("datetime64[ns]").astype("int64")
        out[int(harp_id)] = np.sort(ns)
    return out


def parse_h5_metadata(h5_path: Path) -> tuple[int | None, pd.Timestamp | None]:
    match = H5_NAME_RE.match(h5_path.name)
    if match is None:
        return None, None

    harp_from_name = int(match.group(1))
    ts = pd.to_datetime(
        f"{match.group(2)}_{match.group(3)}",
        format="%Y%m%d_%H%M",
        errors="coerce",
    )
    if pd.isna(ts):
        return None, None

    # Prefer directory name when possible, then fall back to filename value.
    try:
        harp_id = int(h5_path.parent.name)
    except ValueError:
        harp_id = harp_from_name

    return harp_id, ts


def has_flare_in_window(ts_ns: int, lookahead_ns: int, flare_times_ns: np.ndarray) -> int:
    """Return 1 if any flare lies in (t, t + lookahead], else 0."""
    lo = np.searchsorted(flare_times_ns, ts_ns + 1, side="left")
    hi = np.searchsorted(flare_times_ns, ts_ns + lookahead_ns, side="right")
    return int(lo < hi)


def main() -> None:
    args = parse_args()

    swan_csv = Path(args.swan_csv)
    flaredb_csv = Path(args.flaredb_csv)
    aarp_root = Path(args.aarp_root)
    out_dir = Path(args.out_dir)
    flare_classes = {c.strip().upper() for c in args.flare_classes}

    if not swan_csv.exists():
        raise FileNotFoundError(f"Missing SWAN catalog: {swan_csv}")
    if not flaredb_csv.exists():
        raise FileNotFoundError(f"Missing Flare_DB catalog: {flaredb_csv}")
    if not aarp_root.exists():
        raise FileNotFoundError(f"Missing AARP root: {aarp_root}")

    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading normalized flare catalogs...")
    flares = pd.concat(
        [
            load_catalog(swan_csv, flare_classes),
            load_catalog(flaredb_csv, flare_classes),
        ],
        ignore_index=True,
    )
    flares = flares.drop_duplicates(subset=["harp_id", "flare_start", "flare_class"])
    flares = flares.sort_values(["harp_id", "flare_start"]).reset_index(drop=True)
    flare_index = build_flare_index(flares)

    lookahead_ns = int(args.lookahead_hours * 3600 * 1_000_000_000)

    print(f"Catalog flare rows after filtering/dedup: {len(flares):,}")
    print(f"HARPs with flares: {len(flare_index):,}")
    print(f"Scanning AARP files under: {aarp_root}")

    by_harp_rows: dict[int, list[dict[str, object]]] = {}
    total_h5 = 0
    parsed_h5 = 0
    skipped_h5 = 0

    for h5_path in aarp_root.rglob("*.h5"):
        relative_path = h5_path.relative_to(aarp_root)
        print(f"Processing {relative_path}...", end=" ")
        total_h5 += 1

        harp_id, ts = parse_h5_metadata(h5_path)
        if harp_id is None or ts is None:
            skipped_h5 += 1
            continue
        parsed_h5 += 1

        flare_times = flare_index.get(harp_id)
        if flare_times is None or len(flare_times) == 0:
            label = 0
        else:
            label = has_flare_in_window(int(ts.value), lookahead_ns, flare_times)

        by_harp_rows.setdefault(harp_id, []).append(
            {
                "harp_id": harp_id,
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "filepath": str(relative_path),
                "label": label,
                "lookahead_hours": args.lookahead_hours,
            }
        )

    print(f"Total .h5 files found: {total_h5:,}")
    print(f"Successfully parsed: {parsed_h5:,}")
    print(f"Skipped (unexpected filename format): {skipped_h5:,}")
    print(f"HARPs with .h5 files: {len(by_harp_rows):,}")

    files_written = 0
    rows_written = 0
    positives = 0

    for harp_id, rows in by_harp_rows.items():
        df = pd.DataFrame(rows).sort_values("timestamp")
        out_csv = out_dir / f"flare_ar_{int(args.lookahead_hours)}h_lookahead" / f"{harp_id}.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f"Wrote {len(df):,} rows to \n {out_csv}")

        files_written += 1
        rows_written += len(df)
        positives += int(df["label"].sum())

    print(f"Wrote {files_written:,} CSV files to {out_dir}")
    print(f"Total rows written: {rows_written:,}")
    if rows_written > 0:
        print(f"Positive labels: {positives:,} ({100.0 * positives / rows_written:.2f}%)")


if __name__ == "__main__":
    main()

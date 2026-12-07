#!/usr/bin/env python3
"""Build a single total.csv index for the per-AR flare dataset.

Historically the per-AR pipeline consumed pre-split train_by_date_direct.csv /
val_by_date_direct.csv (excludes a 5-day calendar buffer around February) and
train_by_first_AR_timestamp.csv / val_by_first_AR_timestamp.csv (split by each
active region's first-occurrence date, no buffer applied — see
split_train_val_by_calendar.py). This script instead builds ONE always-current
catalog with every available AARP image (no calendar buffer excluded at build
time) plus a per-row ``ar_first_seen`` column giving each active region's first
occurrence timestamp, so the train/val split can be done dynamically at dataset
load time (by row timestamp, or by ar_first_seen to keep a whole AR's history
in one split) instead of being baked into static, buffer-excluded files.

Source: concatenates every per-HARP CSV under
    data/index_files/flare_ar_24h_lookahead_abs_path/per_sharp_files/*.csv
(one CSV per HARP, produced by build_aarp_label_csvs.py). Verified 1:1 against
data/index_files/image_files_indices/AARPs/index.csv, the full raw AARP file
catalog scanned from $BZ_DATA_ROOT/AARPs (same 861,133 rows, same paths).

Output: data/index_files/flare_ar_24h_lookahead/total.csv
Columns: harp_id, timestamp, filepath, label, lookahead_hours, ar_first_seen
``filepath`` is relative to the AARP root ($BZ_DATA_ROOT/AARPs). Rows are
sorted by timestamp.

The existing train_by_date_direct.csv / val_by_date_direct.csv /
train_by_first_AR_timestamp*.csv / val_by_first_AR_timestamp*.csv files are
left untouched — this script only adds total.csv alongside them.

Usage:
    uv run python data/index_files/build_per_ar_total_csv.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from dataloader.paths import DATA_ROOT

AARP_BASE_PREFIX = str(DATA_ROOT / "AARPs") + "/"

DEFAULT_PER_SHARP_DIR = (
    Path(__file__).resolve().parent / "flare_ar_24h_lookahead_abs_path" / "per_sharp_files"
)
DEFAULT_OUT_CSV = Path(__file__).resolve().parent / "flare_ar_24h_lookahead" / "total.csv"


def build_total_csv(per_sharp_dir: Path, out_csv: Path, aarp_base_prefix: str) -> None:
    csv_files = sorted(per_sharp_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No per-HARP CSVs found in {per_sharp_dir}")
    print(f"Concatenating {len(csv_files):,} per-HARP CSVs from {per_sharp_dir}")

    df = pd.concat((pd.read_csv(p) for p in csv_files), ignore_index=True)

    required = {"harp_id", "timestamp", "h5_path", "label", "lookahead_hours"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in per-HARP CSVs: {missing}")

    df["filepath"] = df["h5_path"].astype(str).str.replace(aarp_base_prefix, "", regex=False)
    df = df.drop(columns=["h5_path"])

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    n_before = len(df)
    df = df.dropna(subset=["timestamp"])
    if len(df) != n_before:
        print(f"[warn] dropped {n_before - len(df):,} rows with unparseable timestamps")

    # First-occurrence timestamp of each active region — lets downstream code
    # group-split by AR history instead of by each row's own timestamp.
    df["ar_first_seen"] = df.groupby("harp_id")["timestamp"].transform("min")

    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["ar_first_seen"] = df["ar_first_seen"].dt.strftime("%Y-%m-%d %H:%M:%S")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_cols = ["harp_id", "timestamp", "filepath", "label", "lookahead_hours", "ar_first_seen"]
    df[out_cols].to_csv(out_csv, index=False)

    n_pos = int((df["label"] == 1).sum())
    n_ars = df["harp_id"].nunique()
    print(
        f"Wrote {len(df):,} rows | {n_ars:,} unique ARs | "
        f"{n_pos:,} positive ({100 * n_pos / max(len(df), 1):.2f}%) -> {out_csv}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-sharp-dir", type=Path, default=DEFAULT_PER_SHARP_DIR)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--aarp-base-prefix", default=AARP_BASE_PREFIX)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_total_csv(args.per_sharp_dir, args.out_csv, args.aarp_base_prefix)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Build total.csv for aggregate_flare_24h_lookahead index.

Strategy:
  1. train.csv and val.csv were built by scanning actual AARP files — every row
     there is guaranteed to have a file on disk.  Use them as the verified base.
  2. The flare catalogue (NOAA_XRS_hourly_labels_MX_Flares_24h_2010-2024.csv)
     may contain timestamps not present in train/val whose AARP files do exist.
     When AARP_ROOT is mounted, we verify each candidate and add found rows.
  3. Timestamps in the catalogue with no AARP file are silently dropped.

Label = 1 iff the catalogue marks that hour as positive (M/X flare within 24 h).

Run this script from a machine where AARP_ROOT is mounted (cluster node).
If AARP_ROOT is not accessible the script still produces total.csv from the
verified train/val base and prints a warning about unverified rows.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from dataloader.paths import DATA_ROOT

REPO_DATA  = Path(__file__).resolve().parent          # …/data/index_files
AARP_ROOT  = (DATA_ROOT / "AARPs_by_timestamp")

INDEX_DIR  = REPO_DATA / "aggregate_flare_24h_lookahead"
TRAIN_CSV  = INDEX_DIR / "train.csv"
VAL_CSV    = INDEX_DIR / "val.csv"
FLARE_CSV  = REPO_DATA.parent / (
    "Flare_dataset/full_disk_dataset/"
    "NOAA_XRS_hourly_labels_MX_Flares_24h_2010-2024.csv"
)
OUT_CSV    = INDEX_DIR / "total.csv"

LOOKAHEAD_H = 24


def ts_to_filepath(ts: pd.Timestamp) -> str:
    return f"{ts.year}/{ts.month:02d}/{ts.strftime('%Y%m%d_%H%M')}.h5"


def main() -> None:
    aarp_available = AARP_ROOT.exists()
    if not aarp_available:
        print(f"WARNING: {AARP_ROOT} not mounted — catalogue timestamps outside "
              f"train/val cannot be verified.  total.csv will contain only the "
              f"verified train + val rows.")

    # ── 1. Verified base: train + val ─────────────────────────────────────────
    print("Loading verified train / val index …")
    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)
    verified = pd.concat([train_df, val_df], ignore_index=True)
    print(f"  Verified rows: {len(verified):,}  "
          f"(train={len(train_df):,}, val={len(val_df):,})")

    # ── 2. Catalogue timestamps not already in train / val ────────────────────
    print("Loading flare catalogue …")
    catalogue = pd.read_csv(FLARE_CSV, parse_dates=["timestamp"])
    print(f"  Catalogue rows: {len(catalogue):,}  "
          f"| Positive: {int(catalogue['label'].sum()):,}")

    verified_ts_set = set(verified["timestamp"])
    extra_rows = catalogue[
        ~catalogue["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").isin(verified_ts_set)
    ].copy()
    print(f"  Catalogue timestamps not in train/val: {len(extra_rows):,}")

    # ── 3. Verify extra timestamps against AARP_ROOT ─────────────────────────
    if aarp_available and len(extra_rows):
        print("Checking extra timestamps against AARP_ROOT …")
        mask_found = extra_rows["timestamp"].apply(
            lambda ts: (AARP_ROOT / ts_to_filepath(ts)).exists()
        )
        found_df   = extra_rows[mask_found].copy()
        missing_n  = (~mask_found).sum()
        print(f"  Extra timestamps found:   {len(found_df):,}")
        print(f"  Extra timestamps missing: {missing_n:,}")

        found_df["filepath"]        = found_df["timestamp"].apply(ts_to_filepath)
        found_df["lookahead_hours"] = float(LOOKAHEAD_H)
        found_df["timestamp"]       = found_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        found_df = found_df[["timestamp", "filepath", "label", "lookahead_hours"]]
    else:
        found_df = pd.DataFrame(columns=verified.columns)
        if not aarp_available:
            print(f"  Skipping file check ({len(extra_rows):,} timestamps unverified)")

    # ── 4. Merge and write ────────────────────────────────────────────────────
    total = pd.concat([verified, found_df], ignore_index=True)
    total["timestamp"] = pd.to_datetime(total["timestamp"])
    total = total.sort_values("timestamp").reset_index(drop=True)
    total["timestamp"] = total["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    total.to_csv(OUT_CSV, index=False)

    n_pos = int(total["label"].sum())
    n_neg = len(total) - n_pos
    print(
        f"\nWrote {OUT_CSV}\n"
        f"  Total rows:          {len(total):,}\n"
        f"    from train/val:    {len(verified):,}\n"
        f"    from catalogue:    {len(found_df):,}\n"
        f"  Positive (1):        {n_pos:,}  ({100*n_pos/len(total):.1f}%)\n"
        f"  Negative (0):        {n_neg:,}  ({100*n_neg/len(total):.1f}%)\n"
    )
    if not aarp_available:
        print("  NOTE: re-run from a cluster node with /ei/scratch mounted to add "
              f"any verified catalogue timestamps.")


if __name__ == "__main__":
    main()

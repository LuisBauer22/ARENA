#!/usr/bin/env python3
"""Create train/val index CSVs in each index_files subdirectory.

For each immediate subdirectory under the given root, this script:
1) Concatenates all CSV files in that directory.
2) Parses timestamps from a configurable column.
3) Writes:
   - val.csv: all rows in February
   - train.csv: all rows in [Mar 05 .. Dec 31] OR [Jan 01 .. Jan 26]

The split leaves a 5-day temporal buffer around February:
- Jan 27-31 are excluded
- Mar 01-04 are excluded
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd




def _collect_csvs(subdir: Path, train_name: str, val_name: str) -> list[Path]:
    csvs = sorted(subdir.glob("*.csv"))
    excluded = {train_name, val_name}
    return [p for p in csvs if p.name not in excluded]


def _build_split_masks(ts: pd.Series, buffer_days: int|None = None) -> tuple[pd.Series, pd.Series]:
    """splits val mask: 01/02-28/02
    train mask: 01/01-26/01, 05/03-31/12"""
    #hard coded date splits
    month = ts.dt.month
    day = ts.dt.day

    val_mask = month == 2

    if buffer_days is None:
        print("[warn] No buffer_days provided, using default of 0 (no buffer)")
        buffer_days = 0

    train_mask = ((month > 3) | ((month == 3) & (day > buffer_days))) | ((month == 1) & (day < 31-buffer_days))

    return train_mask, val_mask


def process_subdir(
    subdir: Path,
    timestamp_col: str,
    train_name: str,
    val_name: str,
    overwrite: bool,
    sort_by_sharp_number: bool,
) -> None:
    per_ar_csv_dir = subdir / "per_sharp_files"
    csv_files = _collect_csvs(per_ar_csv_dir, train_name=train_name, val_name=val_name)
    if not csv_files:
        print(f"[skip] {subdir.name}: no source CSV files found")
        return

    train_path = subdir / train_name
    val_path = subdir / val_name

    if not overwrite and (train_path.exists() or val_path.exists()):
        print(
            f"[skip] {subdir.name}: {train_name} and/or {val_name} already exists "
            f"(use --overwrite to replace)"
        )
        return

    merged = pd.concat((pd.read_csv(path) for path in csv_files), ignore_index=True)

    if timestamp_col not in merged.columns:
        print(
            f"[skip] {subdir.name}: missing timestamp column '{timestamp_col}' "
            f"(columns: {list(merged.columns)})"
        )
        return

    merged = merged.copy()
    merged[timestamp_col] = pd.to_datetime(merged[timestamp_col], errors="coerce")
    invalid_ts = int(merged[timestamp_col].isna().sum())
    if invalid_ts:
        print(f"[warn] {subdir.name}: dropping {invalid_ts} rows with invalid timestamps")
    merged = merged.dropna(subset=[timestamp_col])

    if merged.empty:
        print(f"[skip] {subdir.name}: no rows left after timestamp parsing")
        return

    

    if sort_by_sharp_number and "harp_id" in merged.columns:
        print("Sorting by sharp number and first timestamp within each harp_id group...")
        # Sort by harp_id, then by the first timestamp within each harp_id group
    
        group_min_ts = merged.groupby("harp_id")[timestamp_col].min().sort_values()
        merged["group_min_ts"] = merged["harp_id"].map(group_min_ts)

        merged = merged.sort_values(["group_min_ts"]).reset_index(drop=True)
        train_mask, val_mask = _build_split_masks(merged["group_min_ts"]) 
        #split by the first timestamp of each harp_id group, 
        #=>split by first appearance of each AR, rather than splitting sample
    else:
        merged = merged.sort_values(timestamp_col).reset_index(drop=True)
        train_mask, val_mask = _build_split_masks(merged[timestamp_col], buffer_days=5)

    train_df = merged.loc[train_mask].copy()
    val_df = merged.loc[val_mask].copy()

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)

    print(
        f"[ok] {subdir.name}: source={len(merged):,} | "
        f"train={len(train_df):,} -> {train_path.name} | "
        f"val={len(val_df):,} -> {val_path.name}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build train/val CSVs per index subdirectory using calendar windows."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Root directory containing index subdirectories (default: index_files).",
    )
    parser.add_argument(
        "--timestamp-col",
        default="timestamp",
        help="Timestamp column name to parse (default: timestamp).",
    )
    parser.add_argument(
        "--val-name",
        default="val.csv",
        help="Output filename for validation split (default: val.csv).",
    )
    parser.add_argument(
        "--train-name",
        default="train.csv",
        help="Output filename for training split (default: train.csv).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing train/val files if present.",
    )
    parser.add_argument(
        "--sort_by_sharp_number",
        action="store_true",
        help="Sort files by sharp number.",
    )
    return parser.parse_args()



def main() -> None:
    args = parse_args()

    root = args.root.resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Root directory does not exist or is not a directory: {root}")

    subdirs = sorted(path for path in root.iterdir() if path.is_dir())
    if not subdirs:
        print(f"No subdirectories found under {root}")
        return

    print(f"Processing {len(subdirs)} subdirectories under {root}")
    for subdir in subdirs:
        process_subdir(
            subdir=subdir,
            timestamp_col=args.timestamp_col,
            train_name=args.train_name,
            val_name=args.val_name,
            overwrite=args.overwrite,
            sort_by_sharp_number=args.sort_by_sharp_number,
        )


if __name__ == "__main__":
    main()

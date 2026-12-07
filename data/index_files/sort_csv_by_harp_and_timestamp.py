#!/usr/bin/env python3
"""Sort a CSV by harp_id and timestamp, then write a sibling output file.

This is meant for index CSVs that contain at least these columns:
- harp_id
- timestamp

By default, the script reads the sample training CSV from the tinier test set,
sorts rows by harp_id first and timestamp second, and writes a new file with
"_sorted" inserted before the extension.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_INPUT = Path(__file__).resolve().parent / "TINIER_TEST_flare_ar_24h_lookahead" / "train_by_first_AR_timestamp.csv"


def make_output_path(input_path: Path, output_path: Path | None) -> Path:
    if output_path is not None:
        return output_path
    return input_path.with_name(f"{input_path.stem}_sorted{input_path.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sort a CSV by harp_id and timestamp, then save a new file."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input CSV path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output CSV path. Defaults to <input>_sorted.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_csv = args.input_csv.resolve()
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")

    df = pd.read_csv(input_csv)
    required_cols = {"harp_id", "timestamp"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        missing_str = ", ".join(sorted(missing_cols))
        raise ValueError(f"{input_csv} is missing required columns: {missing_str}")

    sorted_df = df.copy()
    sorted_df["harp_id"] = pd.to_numeric(sorted_df["harp_id"], errors="coerce")
    sorted_df["timestamp"] = pd.to_datetime(sorted_df["timestamp"], errors="coerce")

    invalid_rows = sorted_df[["harp_id", "timestamp"]].isna().any(axis=1)
    invalid_count = int(invalid_rows.sum())
    if invalid_count:
        print(f"[warn] Dropping {invalid_count} rows with invalid harp_id or timestamp values")
    sorted_df = sorted_df.loc[~invalid_rows].copy()

    if sorted_df.empty:
        raise ValueError(f"No rows left after parsing harp_id and timestamp in {input_csv}")

    sorted_df["harp_id"] = sorted_df["harp_id"].astype(int)
    sorted_df = sorted_df.sort_values(["harp_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    sorted_df["timestamp"] = sorted_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    output_csv = make_output_path(input_csv, args.output)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    sorted_df.to_csv(output_csv, index=False)

    print(f"Read:  {input_csv}")
    print(f"Wrote: {output_csv}")
    print(f"Rows:  {len(sorted_df):,}")


if __name__ == "__main__":
    main()
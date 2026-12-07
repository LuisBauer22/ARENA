#!/usr/bin/env python3
"""
Build the 2h-cadence variant of aggregate_flare_24h_lookahead.

Same rows as aggregate_flare_24h_lookahead (train/val/total.csv), but
subsampled to timestamps on even hours (00:00, 02:00, 04:00, ...) instead
of every hour.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_DATA  = Path(__file__).resolve().parent  # …/data/index_files
SRC_DIR    = REPO_DATA / "aggregate_flare_24h_lookahead"
OUT_DIR    = REPO_DATA / "aggregate_flare_24h_lookahead_2h_cadence"


def subsample(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df = df[df["timestamp"].dt.hour % 2 == 0].reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("train.csv", "val.csv", "total.csv"):
        src = SRC_DIR / name
        if not src.exists():
            print(f"  skip {name}: not found in {SRC_DIR}")
            continue
        out_df = subsample(src)
        out_path = OUT_DIR / name
        out_df.to_csv(out_path, index=False)
        n_pos = int(out_df["label"].sum())
        print(f"Wrote {out_path}  rows={len(out_df):,}  positive={n_pos:,} "
              f"({100 * n_pos / max(len(out_df), 1):.1f}%)")


if __name__ == "__main__":
    main()

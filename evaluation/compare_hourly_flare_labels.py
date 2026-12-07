"""Compare the two independently-built 24h-lookahead M/X flare label series.

  - AR-aggregate pipeline's labels (per training timestamp, tied to available AR h5 files):
      data/index_files/aggregate_flare_24h_lookahead/total.csv
  - full-disk NOAA-XRS hourly labels (every hour 2010-2024, no AR/h5 dependency):
      data/Flare_dataset/full_disk_dataset/NOAA_XRS_hourly_labels_MX_Flares_24h_2010-2024.csv

Both are supposed to answer the same question - "does an M+ class flare start in the
24h following this hour?" - just derived by different pipelines (see also
evaluation/compare_flare_catalogs.py, which showed the underlying flare catalogs
these labels are likely built from also disagree). Since both are hourly with no
duplicate timestamps, timestamps present in both are compared directly (no buffer).

Usage
-----
    uv run python evaluation/compare_hourly_flare_labels.py \\
        --output /tmp/hourly_label_discrepancies.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
AGGREGATE_PATH = _REPO_ROOT / "data/index_files/aggregate_flare_24h_lookahead/total.csv"
NOAA_HOURLY_PATH = _REPO_ROOT / "data/Flare_dataset/full_disk_dataset/NOAA_XRS_hourly_labels_MX_Flares_24h_2010-2024.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aggregate", default=str(AGGREGATE_PATH))
    parser.add_argument("--noaa_hourly", default=str(NOAA_HOURLY_PATH))
    parser.add_argument("-o", "--output", default=None, help="CSV path for the full discrepancy list")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    agg = pd.read_csv(args.aggregate)
    agg["timestamp"] = pd.to_datetime(agg["timestamp"])
    agg = agg.rename(columns={"label": "aggregate_label"})

    noaa = pd.read_csv(args.noaa_hourly)
    noaa["timestamp"] = pd.to_datetime(noaa["timestamp"])
    noaa = noaa.rename(columns={"label": "noaa_hourly_label"})

    merged = agg[["timestamp", "filepath", "aggregate_label"]].merge(
        noaa[["timestamp", "noaa_hourly_label"]], on="timestamp", how="inner",
    )
    print(f"aggregate rows: {len(agg)}   NOAA-XRS hourly rows: {len(noaa)}   shared timestamps: {len(merged)}")

    mismatches = merged[merged["aggregate_label"] != merged["noaa_hourly_label"]].copy()
    print(f"\nMismatched timestamps: {len(mismatches)} / {len(merged)} "
          f"({100 * len(mismatches) / max(1, len(merged)):.2f}%)")

    print("\n-- mismatches by direction --")
    by_direction = mismatches.groupby(["aggregate_label", "noaa_hourly_label"]).size().rename("count").reset_index()
    by_direction["direction"] = (
        "aggregate=" + by_direction["aggregate_label"].astype(int).astype(str)
        + " but NOAA-XRS=" + by_direction["noaa_hourly_label"].astype(int).astype(str)
    )
    print(by_direction[["direction", "count"]])

    print("\n-- mismatches by year --")
    print(mismatches["timestamp"].dt.year.value_counts().sort_index())

    out_path = Path(args.output) if args.output else _REPO_ROOT / "data/Flare_dataset/hourly_label_discrepancies.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mismatches.sort_values("timestamp").to_csv(out_path, index=False)
    print(f"\nSaved full mismatch list ({len(mismatches)} rows) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

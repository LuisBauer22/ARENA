"""Systematically compare the two independently-extracted M/X flare catalogs.

  - full-disk / GOES-XRS derived catalog (global, no AR attribution):
      data/Flare_dataset/full_disk_dataset/NOAA_XRS_MX_flares_start_times_and_class.csv
  - per-AR / SWAN derived catalog (per HARP, covers through 2017-10-20):
      data/Flare_dataset/per_AR_dataset/all_flare_entries_SWAN_normalized.csv

Both catalogs are supposed to record the same underlying GOES M/X flares, just
from different pipelines (disk-integrated XRS peak detection vs. SWAN's
per-active-region flare lists). Since SWAN only exists through 2017-10-20, the
comparison is restricted to that overlap window. A flare in one catalog is
considered "matched" if the other catalog has an M/X entry within
--buffer_minutes of its start time (default 120 min, to absorb start-vs-peak
and per-pipeline rounding differences) - anything outside that window is a
genuine discrepancy, not a timestamp quirk.

Usage
-----
    uv run python evaluation/compare_flare_catalogs.py \\
        --buffer_minutes 120 \\
        --output /tmp/flare_catalog_discrepancies.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
NOAA_XRS_PATH = _REPO_ROOT / "data/Flare_dataset/full_disk_dataset/NOAA_XRS_MX_flares_start_times_and_class.csv"
SWAN_PATH = _REPO_ROOT / "data/Flare_dataset/per_AR_dataset/all_flare_entries_SWAN_normalized.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--noaa_xrs", default=str(NOAA_XRS_PATH))
    parser.add_argument("--swan", default=str(SWAN_PATH))
    parser.add_argument("--buffer_minutes", type=int, default=120, help="Matching tolerance around flare start time")
    parser.add_argument("-o", "--output", default=None, help="CSV path for the full discrepancy list")
    return parser.parse_args()


def _load_noaa_xrs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"Flare_Start_Time": "start", "Flare_Class": "flare_class"})
    df["start"] = pd.to_datetime(df["start"])
    df["class_letter"] = df["flare_class"].str[0]
    return df[["start", "flare_class", "class_letter"]].sort_values("start").reset_index(drop=True)


def _load_swan(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"flare_start": "start", "magnitude": "flare_class_full", "flare_class": "class_letter"})
    df["start"] = pd.to_datetime(df["start"])
    df = df.rename(columns={"flare_class_full": "flare_class"})
    return df[["start", "flare_class", "class_letter", "harp_id"]].sort_values("start").reset_index(drop=True)


def _find_unmatched(source: pd.DataFrame, other: pd.DataFrame, tolerance: pd.Timedelta) -> pd.DataFrame:
    """Rows of `source` with no `other` entry within `tolerance` of their start time."""
    matched = pd.merge_asof(
        source, other[["start"]].rename(columns={"start": "other_start"}),
        left_on="start", right_on="other_start", direction="nearest", tolerance=tolerance,
    )
    return source[matched["other_start"].isna()].reset_index(drop=True)


def main() -> int:
    args = parse_args()
    tolerance = pd.Timedelta(minutes=args.buffer_minutes)

    noaa = _load_noaa_xrs(Path(args.noaa_xrs))
    swan = _load_swan(Path(args.swan))

    # SWAN only covers up to its own max timestamp -> restrict the comparison to that
    # overlap window so post-SWAN-coverage NOAA flares aren't reported as "missing".
    overlap_start = max(noaa["start"].min(), swan["start"].min())
    overlap_end = swan["start"].max()
    noaa_overlap = noaa[(noaa["start"] >= overlap_start) & (noaa["start"] <= overlap_end)].reset_index(drop=True)

    print(f"Overlap window: {overlap_start} .. {overlap_end}")
    print(f"NOAA-XRS flares in window: {len(noaa_overlap)}   SWAN flares total: {len(swan)}")
    print(f"Matching buffer: +/-{args.buffer_minutes} min\n")

    missing_from_swan = _find_unmatched(noaa_overlap, swan, tolerance)
    missing_from_noaa = _find_unmatched(swan, noaa, tolerance)

    print(f"NOAA-XRS flares with NO matching SWAN entry: {len(missing_from_swan)} / {len(noaa_overlap)} "
          f"({100 * len(missing_from_swan) / max(1, len(noaa_overlap)):.1f}%)")
    print(f"SWAN flares with NO matching NOAA-XRS entry: {len(missing_from_noaa)} / {len(swan)} "
          f"({100 * len(missing_from_noaa) / max(1, len(swan)):.1f}%)\n")

    print("-- missing_from_swan by year --")
    print(missing_from_swan["start"].dt.year.value_counts().sort_index())
    print("\n-- missing_from_swan by class --")
    print(missing_from_swan["class_letter"].value_counts())

    print("\n-- missing_from_noaa by year --")
    print(missing_from_noaa["start"].dt.year.value_counts().sort_index())
    print("\n-- missing_from_noaa by class --")
    print(missing_from_noaa["class_letter"].value_counts())

    report_rows = []
    for _, row in missing_from_swan.iterrows():
        report_rows.append({
            "start": row["start"], "flare_class": row["flare_class"],
            "in_noaa_xrs": True, "in_swan": False, "harp_id": None,
        })
    for _, row in missing_from_noaa.iterrows():
        report_rows.append({
            "start": row["start"], "flare_class": row["flare_class"],
            "in_noaa_xrs": False, "in_swan": True, "harp_id": row["harp_id"],
        })
    report = pd.DataFrame(report_rows).sort_values("start").reset_index(drop=True)

    out_path = Path(args.output) if args.output else _REPO_ROOT / "data/Flare_dataset/flare_catalog_discrepancies.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out_path, index=False)
    print(f"\nSaved full discrepancy list ({len(report)} rows) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

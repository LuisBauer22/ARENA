#!/usr/bin/env python3
"""
Build a 2017, 2h-cadence index restricted to timestamps whose 24h-lookahead
label is trustworthy at the per-AR level.

Starting from aggregate_flare_24h_lookahead_2h_cadence/total.csv (2017 rows
only), for each timestamp look at the (timestamp, timestamp + 24h] window and
label it against data/Flare_dataset/full_disk_dataset/
NOAA_XRS_MX_flares_covered_by_perAR_labels_1h.csv (global flares that have a
matching per-AR flare label).

Rule (matches data/index_files/aggregate_flare_24h_lookahead_per_AR_confirmed):
  - POSITIVE(1) if at least one covered (confirmed) flare falls in the
                window.
  - NEGATIVE(0) otherwise.

No timestamps are dropped — an unconfirmed (not-covered) flare falling in the
same window as a confirmed one, or on its own, does not remove the row; it
simply doesn't affect the label either way.

Output columns match total.csv: timestamp, filepath, label, lookahead_hours.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_DATA = Path(__file__).resolve().parent  # …/data/index_files
FLARE_DIR = REPO_DATA.parent / "Flare_dataset" / "full_disk_dataset"

TOTAL_CSV = REPO_DATA / "aggregate_flare_24h_lookahead_2h_cadence" / "total.csv"
COVERED_CSV = FLARE_DIR / "NOAA_XRS_MX_flares_covered_by_perAR_labels_1h.csv"

OUT_DIR = REPO_DATA / "flare_2017_per_AR_overlap"
OUT_CSV = OUT_DIR / "total.csv"

YEAR = 2017
LOOKAHEAD_H = 24


def in_any_window(flare_times: pd.Series, starts: pd.Series) -> pd.Series:
    """For each start timestamp, True iff any flare_time falls in (start, start+24h]."""
    flare_times = flare_times.sort_values().to_numpy()
    ends = (starts + pd.Timedelta(hours=LOOKAHEAD_H)).to_numpy()
    starts_arr = starts.to_numpy()

    import numpy as np
    # For each start, count flares with start < flare_time <= end.
    lo = np.searchsorted(flare_times, starts_arr, side="right")
    hi = np.searchsorted(flare_times, ends, side="right")
    return pd.Series((hi - lo) > 0, index=starts.index)


def main() -> None:
    total = pd.read_csv(TOTAL_CSV, parse_dates=["timestamp"])
    total_2017 = total[total["timestamp"].dt.year == YEAR].reset_index(drop=True)
    print(f"2017 rows in {TOTAL_CSV.name} (2h cadence): {len(total_2017):,}")

    covered = pd.read_csv(COVERED_CSV, parse_dates=["Flare_Start_Time"])
    has_covered = in_any_window(covered["Flare_Start_Time"], total_2017["timestamp"])

    out = total_2017.copy()
    out["label"] = has_covered.astype(int).values
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out = out[["timestamp", "filepath", "label", "lookahead_hours"]]

    n_pos = int(out["label"].sum())
    n_neg = len(out) - n_pos

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    print(
        f"\nWrote {OUT_CSV}\n"
        f"  Rows (no drops):                     {len(out):,}\n"
        f"    Positive (confirmed, per-AR match):  {n_pos:,} ({100 * n_pos / max(len(out), 1):.1f}%)\n"
        f"    Negative (no confirmed flare):       {n_neg:,} ({100 * n_neg / max(len(out), 1):.1f}%)\n"
    )


if __name__ == "__main__":
    main()

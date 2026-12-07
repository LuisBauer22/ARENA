#!/usr/bin/env python3
"""Build a per-AR 24h-lookahead index that drops "unsure-origin" negatives.

Motivation: the global NOAA XRS MX-flare catalog contains ~1,900 flares with
no matching entry in the per-AR catalogs (see
data/Flare_dataset/full_disk_dataset/
NOAA_XRS_MX_flares_not_covered_by_perAR_labels_1h.csv). For any per-AR row
whose 24h lookahead window contains one of these "uncovered" flares AND has
no SWAN-catalog flare of its own in that window, we don't know whether this
AR is secretly the (unlabeled) source of that global flare — the negative
label is unreliable, so the row is dropped instead of guessed.

Rule, applied per row (harp_id, timestamp) of the full AARP catalog
(flare_ar_24h_lookahead/total.csv, labeled from SWAN + Flare_DB combined):
  - Positive rows (label == 1) are always kept unchanged — we trust the
    per-AR catalog's own positives.
  - Negative rows (label == 0) are DROPPED iff:
      - no SWAN-catalog flare for this harp_id falls in (timestamp, timestamp + 24h], AND
      - an uncovered global flare (not_covered CSV) falls in (timestamp, timestamp + 24h]
    i.e. there's a real flare somewhere on the Sun in this window, SWAN has
    no record of this AR flaring, and we can't be sure this AR isn't the
    (mis-attributed or missing) source.
  - All other rows (including all positives, and negatives without a
    conflicting uncovered flare) are kept as-is.

Output columns match flare_ar_24h_lookahead/total.csv: harp_id, timestamp,
filepath, label, lookahead_hours, ar_first_seen.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_DATA = Path(__file__).resolve().parent  # data/index_files
FLARE_DIR = REPO_DATA.parent / "Flare_dataset" / "full_disk_dataset"
PER_AR_DIR = REPO_DATA.parent / "Flare_dataset" / "per_AR_dataset"

BASE_CSV = REPO_DATA / "flare_ar_24h_lookahead" / "total.csv"
SWAN_CSV = PER_AR_DIR / "all_flare_entries_SWAN_normalized.csv"
NOT_COVERED_CSV = FLARE_DIR / "NOAA_XRS_MX_flares_not_covered_by_perAR_labels_1h.csv"

OUT_DIR = REPO_DATA / "flare_ar_24h_lookahead_confirmed_only"
OUT_CSV = OUT_DIR / "total.csv"

LOOKAHEAD_H = 24
LOOKAHEAD_NS = int(LOOKAHEAD_H * 3600 * 1_000_000_000)
FLARE_CLASSES = {"M", "X"}


def in_any_window(event_times_ns: np.ndarray, starts_ns: np.ndarray) -> np.ndarray:
    """True at position i iff any event lies in (starts_ns[i], starts_ns[i] + lookahead]."""
    if len(event_times_ns) == 0:
        return np.zeros(len(starts_ns), dtype=bool)
    event_times_ns = np.sort(event_times_ns)
    ends_ns = starts_ns + LOOKAHEAD_NS
    lo = np.searchsorted(event_times_ns, starts_ns + 1, side="left")
    hi = np.searchsorted(event_times_ns, ends_ns, side="right")
    return (hi - lo) > 0


def load_swan(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["harp_id"] = pd.to_numeric(df["harp_id"], errors="coerce")
    df["flare_start"] = pd.to_datetime(df["flare_start"], errors="coerce")
    df["flare_class"] = df["flare_class"].astype(str).str.strip().str.upper()
    df = df.dropna(subset=["harp_id", "flare_start", "flare_class"])
    df["harp_id"] = df["harp_id"].astype(int)
    df = df[df["flare_class"].isin(FLARE_CLASSES)]
    return df[["harp_id", "flare_start"]]


def main() -> None:
    base = pd.read_csv(BASE_CSV, parse_dates=["timestamp", "ar_first_seen"])
    print(f"Base per-AR catalog: {len(base):,} rows from {BASE_CSV}")

    swan = load_swan(SWAN_CSV)
    print(f"SWAN M/X flare rows: {len(swan):,}")

    not_covered = pd.read_csv(NOT_COVERED_CSV, parse_dates=["Flare_Start_Time"])
    unsure_times_ns = not_covered["Flare_Start_Time"].values.astype("datetime64[ns]").astype("int64")
    print(f"Unsure (not covered) global flares: {len(not_covered):,}")

    starts_ns = base["timestamp"].values.astype("datetime64[ns]").astype("int64")

    # Unsure-origin global flare in this row's window (checked once, globally).
    unsure_hit = in_any_window(unsure_times_ns, starts_ns)

    # No SWAN flare for this row's own harp_id in this row's window.
    no_swan_hit = np.ones(len(base), dtype=bool)
    harp_ids = base["harp_id"].to_numpy()
    for harp_id, grp in swan.groupby("harp_id"):
        mask = harp_ids == harp_id
        if not mask.any():
            continue
        event_times_ns = grp["flare_start"].values.astype("datetime64[ns]").astype("int64")
        no_swan_hit[mask] = ~in_any_window(event_times_ns, starts_ns[mask])

    is_negative = base["label"].to_numpy() == 0
    drop = is_negative & no_swan_hit & unsure_hit

    kept = base.loc[~drop].reset_index(drop=True)
    print(f"Dropped (unsure-origin negative): {int(drop.sum()):,} rows")

    kept["timestamp"] = kept["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    kept["ar_first_seen"] = kept["ar_first_seen"].dt.strftime("%Y-%m-%d %H:%M:%S")
    kept = kept[["harp_id", "timestamp", "filepath", "label", "lookahead_hours", "ar_first_seen"]]

    n_pos = int(kept["label"].sum())
    n_neg = len(kept) - n_pos

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kept.to_csv(OUT_CSV, index=False)

    print(
        f"\nWrote {OUT_CSV}\n"
        f"  Rows kept:      {len(kept):,} / {len(base):,}\n"
        f"    Positive:     {n_pos:,} ({100 * n_pos / max(len(kept), 1):.2f}%)\n"
        f"    Negative:     {n_neg:,} ({100 * n_neg / max(len(kept), 1):.2f}%)\n"
    )


if __name__ == "__main__":
    main()

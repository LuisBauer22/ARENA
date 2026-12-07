"""Normalize both flare catalogs to a unified CSV format.

Output columns (both files):
    harp_id     – HARP/SHARP number (int)
    noaa_ar     – NOAA active region number (int, may be NaN)
    flare_start – flare start time (ISO datetime string)
    flare_peak  – flare peak time (ISO datetime string, may equal flare_start)
    flare_end   – flare end time (ISO datetime string, may be NaN)
    flare_class – single letter: M or X
    magnitude   – full magnitude string, e.g. "M6.6"
    source_file – absolute path to the originating data file

Usage:
    uv run python Flare_dataset/normalize_flare_catalogs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).parent.parent

SWAN_IN = REPO / "Flare_dataset/per_AR_dataset/all_flare_entries_SWAN.csv"
SWAN_OUT = REPO / "Flare_dataset/per_AR_dataset/all_flare_entries_SWAN_normalized.csv"

DB_IN = REPO / "Flare_dataset/Flare_DB.csv"
DB_OUT = REPO / "Flare_dataset/Flare_DB_normalized.csv"


def normalize_swan(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Read all_flare_entries_SWAN.csv and output the normalized format (M/X only)."""
    df = pd.read_csv(input_path, low_memory=False)
    mx = df[df["max_flare_class"].isin(["M", "X"])].copy()

    rows = []
    for _, row in mx.iterrows():
        cls = str(row["max_flare_class"])
        label_col = f"{cls}FLARE_LABEL"
        label_raw = row.get(label_col)

        noaa_ar = None
        magnitude = None
        if pd.notna(label_raw):
            try:
                info = json.loads(str(label_raw))
                noaa_ar = info.get("NOAA_AR")
                magnitude = info.get("magnitude")
            except (json.JSONDecodeError, TypeError):
                pass

        rows.append(
            {
                "harp_id": int(row["sharp_id"]),
                "noaa_ar": noaa_ar,
                "flare_start": row["Timestamp"],
                "flare_peak": row["Timestamp"],
                "flare_end": None,
                "flare_class": cls,
                "magnitude": magnitude,
                "source_file": row["source_csv"],
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(output_path, index=False)
    print(f"SWAN normalized:    {len(out):,} M/X entries → {output_path.name}")
    return out


def normalize_flare_db(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Read Flare_DB.csv (whitespace-delimited) and output the normalized format."""
    source_file = str(input_path.resolve())
    rows = []

    with input_path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("Class"):
                continue
            tokens = line.split()
            # Expected: Class AR# StartDate StartTime PeakDate PeakTime EndDate EndTime HARP#
            if len(tokens) != 9:
                continue  # skip stray lines ("1", "3", etc.)

            cls_raw, ar_num, s_date, s_time, p_date, p_time, e_date, e_time, harp_num = tokens
            flare_class = cls_raw[0]
            if flare_class not in ("M", "X"):
                continue

            try:
                rows.append(
                    {
                        "harp_id": int(harp_num),
                        "noaa_ar": int(ar_num),
                        "flare_start": f"{s_date} {s_time}",
                        "flare_peak": f"{p_date} {p_time}",
                        "flare_end": f"{e_date} {e_time}",
                        "flare_class": flare_class,
                        "magnitude": cls_raw,
                        "source_file": source_file,
                    }
                )
            except (ValueError, IndexError):
                continue

    out = pd.DataFrame(rows)
    out.to_csv(output_path, index=False)
    print(f"Flare_DB normalized: {len(out):,} M/X entries → {output_path.name}")
    return out


if __name__ == "__main__":
    normalize_swan(SWAN_IN, SWAN_OUT)
    normalize_flare_db(DB_IN, DB_OUT)

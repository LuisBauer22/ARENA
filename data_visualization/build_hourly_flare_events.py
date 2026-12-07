"""Build monthly hourly flare-event CSVs from all SWAN partitions.

For each SWAN SHARP CSV, this script reads flare columns (B/C/M/X), maps
positive 12-minute windows to their containing hour, and writes monthly files
with rows describing:
  - which AR (sharp_id)
  - which flare class (B/C/M/X)
  - which hour

Output layout:
    $BZ_DATA_ROOT/SWAN/hourly_events/YYYY/MM/hourly_events_YYYY_MM.csv

Each output row is unique by (sharp_id, flare_hour, flare_class) and contains
the count of positive 12-minute windows contributing to that hourly event.

Example:
    uv run python data_visualization/build_hourly_flare_events.py \
        --swan-base $BZ_DATA_ROOT/SWAN \
        --output-root $BZ_DATA_ROOT/SWAN/hourly_events \
        --overwrite
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from dataloader.paths import DATA_ROOT

FLARE_COLS = ("BFLARE", "CFLARE", "MFLARE", "XFLARE")
FLARE_CLASS_MAP = {
    "BFLARE": "B",
    "CFLARE": "C",
    "MFLARE": "M",
    "XFLARE": "X",
}
CLASS_ORDER = ("B", "C", "M", "X")
OUTPUT_COLS = ["sharp_id", "flare_hour", "flare_class", "n_windows_12min"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate SWAN 12-minute flare labels into hourly AR/class events "
            "and write one CSV per month."
        )
    )
    parser.add_argument(
        "--swan-base",
        type=Path,
        default=(DATA_ROOT / "SWAN"),
        help="Root directory containing partition* folders with SHARP CSV files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(DATA_ROOT / "SWAN/hourly_events"),
        help="Root output directory. Files are written to YYYY/MM/hourly_events_YYYY_MM.csv",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=50_000,
        help="Rows per chunk for CSV streaming reads.",
    )
    parser.add_argument(
        "--min-flare",
        type=float,
        default=1.0,
        help="Minimum flare value considered positive (default: 1.0).",
    )
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Use recursive CSV discovery under swan-base (rglob).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing monthly output CSV files before writing new ones.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N processed SHARP CSV files.",
    )
    return parser.parse_args()


def detect_delimiter(csv_path: Path) -> str:
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    if "\t" in header:
        return "\t"
    if "," in header:
        return ","
    return "whitespace"


def read_csv_kwargs(delim: str) -> dict:
    if delim == "\t":
        return {"sep": "\t", "low_memory": False}
    if delim == ",":
        return {"low_memory": False}
    return {
        "sep": r"\s{2,}",
        "engine": "python",
        "on_bad_lines": "skip",
    }


def discover_csv_files(swan_base: Path, recursive: bool) -> list[Path]:
    if recursive:
        csv_files = sorted(swan_base.rglob("*.csv"))
    else:
        csv_files = sorted(swan_base.glob("partition*/*.csv"))
        if not csv_files:
            csv_files = sorted(swan_base.rglob("*.csv"))
    return csv_files


def read_header_columns(csv_path: Path) -> list[str]:
    delim = detect_delimiter(csv_path)
    try:
        header = pd.read_csv(csv_path, nrows=0, **read_csv_kwargs(delim))
    except Exception:
        return []
    return list(header.columns)


def process_csv_to_hourly_events(
    csv_path: Path,
    chunksize: int,
    min_flare: float,
) -> tuple[int, pd.DataFrame]:
    header_cols = read_header_columns(csv_path)
    if not header_cols or "Timestamp" not in header_cols:
        return 0, pd.DataFrame(columns=OUTPUT_COLS)

    flare_cols_present = [c for c in FLARE_COLS if c in header_cols]
    if not flare_cols_present:
        return 0, pd.DataFrame(columns=OUTPUT_COLS)

    delim = detect_delimiter(csv_path)
    usecols = ["Timestamp", *flare_cols_present]

    sharp_id = int(csv_path.stem) if csv_path.stem.isdigit() else -1
    rows_read = 0
    event_rows: list[pd.DataFrame] = []

    try:
        reader = pd.read_csv(
            csv_path,
            usecols=usecols,
            chunksize=chunksize,
            **read_csv_kwargs(delim),
        )
    except Exception:
        return 0, pd.DataFrame(columns=OUTPUT_COLS)

    for chunk in reader:
        rows_read += len(chunk)
        if len(chunk) == 0:
            continue

        ts = pd.to_datetime(chunk["Timestamp"], errors="coerce")
        hour = ts.dt.floor("h")

        for flare_col in FLARE_COLS:
            if flare_col not in chunk.columns:
                continue

            flare_vals = pd.to_numeric(chunk[flare_col], errors="coerce").fillna(0.0)
            mask = flare_vals.ge(min_flare) & hour.notna()
            if not mask.any():
                continue

            cls = FLARE_CLASS_MAP[flare_col]
            rows = pd.DataFrame(
                {
                    "sharp_id": sharp_id,
                    "flare_hour": hour.loc[mask],
                    "flare_class": cls,
                }
            )
            event_rows.append(rows)

    if not event_rows:
        return rows_read, pd.DataFrame(columns=OUTPUT_COLS)

    events = pd.concat(event_rows, ignore_index=True)
    events = (
        events.groupby(["sharp_id", "flare_hour", "flare_class"], as_index=False)
        .size()
        .rename(columns={"size": "n_windows_12min"})
    )
    events["flare_hour"] = pd.to_datetime(events["flare_hour"]).dt.strftime(
        "%Y-%m-%d %H:00:00"
    )
    events = events[OUTPUT_COLS]
    return rows_read, events


def monthly_output_path(output_root: Path, year: int, month: int) -> Path:
    month_dir = output_root / f"{year:04d}" / f"{month:02d}"
    return month_dir / f"hourly_events_{year:04d}_{month:02d}.csv"


def write_monthly_events(
    month_df: pd.DataFrame, output_path: Path, header_written: dict[Path, bool]
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    month_df.to_csv(
        output_path,
        mode="a",
        index=False,
        header=not header_written.get(output_path, False),
    )
    header_written[output_path] = True
    return len(month_df)


def finalize_month_file(path: Path) -> tuple[int, int, dict[str, int]]:
    df = pd.read_csv(path, low_memory=False)
    before = len(df)
    if before == 0:
        pd.DataFrame(columns=OUTPUT_COLS).to_csv(path, index=False)
        return 0, 0, {c: 0 for c in CLASS_ORDER}

    df["n_windows_12min"] = (
        pd.to_numeric(df["n_windows_12min"], errors="coerce").fillna(0).astype(int)
    )
    grouped = df.groupby(["sharp_id", "flare_hour", "flare_class"], as_index=False)[
        "n_windows_12min"
    ].sum()

    grouped["flare_hour_dt"] = pd.to_datetime(grouped["flare_hour"], errors="coerce")
    grouped = grouped.sort_values(["flare_hour_dt", "sharp_id", "flare_class"]).drop(
        columns=["flare_hour_dt"]
    )
    grouped.to_csv(path, index=False)

    after = len(grouped)
    counts = (
        grouped["flare_class"]
        .astype(str)
        .str.upper()
        .value_counts()
        .reindex(CLASS_ORDER, fill_value=0)
    )
    class_counts = {c: int(counts[c]) for c in CLASS_ORDER}
    return before, after, class_counts


def main() -> None:
    args = parse_args()

    swan_base = args.swan_base.resolve()
    output_root = args.output_root.resolve()

    if not swan_base.exists():
        raise FileNotFoundError(f"SWAN base directory does not exist: {swan_base}")

    output_root.mkdir(parents=True, exist_ok=True)

    existing_monthly = sorted(output_root.rglob("hourly_events_*.csv"))
    if existing_monthly and not args.overwrite:
        raise FileExistsError(
            f"Found existing monthly output files under {output_root}.\n"
            "Use --overwrite to rebuild monthly files."
        )
    if existing_monthly and args.overwrite:
        for p in existing_monthly:
            p.unlink()

    csv_files = discover_csv_files(swan_base, recursive=args.recursive)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under: {swan_base}")

    print(f"Found {len(csv_files):,} SWAN CSV files")
    print(f"Writing monthly hourly-event files under: {output_root}")

    header_written: dict[Path, bool] = {}
    touched_month_files: set[Path] = set()

    files_processed = 0
    total_rows_read = 0
    total_hourly_rows_written = 0
    skipped_no_events = 0
    skipped_unreadable = 0

    for idx, csv_path in enumerate(csv_files, start=1):
        rows_read, events = process_csv_to_hourly_events(
            csv_path=csv_path,
            chunksize=args.chunksize,
            min_flare=args.min_flare,
        )
        files_processed += 1
        total_rows_read += rows_read

        if rows_read == 0:
            skipped_unreadable += 1
        if len(events) == 0:
            skipped_no_events += 1

        if len(events) > 0:
            events["flare_hour_dt"] = pd.to_datetime(
                events["flare_hour"], errors="coerce"
            )
            events = events[events["flare_hour_dt"].notna()].copy()
            events["year"] = events["flare_hour_dt"].dt.year
            events["month"] = events["flare_hour_dt"].dt.month

            for (year, month), month_df in events.groupby(
                ["year", "month"], sort=False
            ):
                out_path = monthly_output_path(output_root, int(year), int(month))
                to_write = month_df[OUTPUT_COLS]
                total_hourly_rows_written += write_monthly_events(
                    to_write, out_path, header_written
                )
                touched_month_files.add(out_path)

        if idx % args.progress_every == 0 or idx == len(csv_files):
            print(
                f"[{idx:,}/{len(csv_files):,}] files | "
                f"rows scanned: {total_rows_read:,} | "
                f"hourly rows written (pre-finalize): {total_hourly_rows_written:,}"
            )

    total_before = 0
    total_after = 0
    class_totals = {c: 0 for c in CLASS_ORDER}

    for month_file in sorted(touched_month_files):
        before, after, class_counts = finalize_month_file(month_file)
        total_before += before
        total_after += after
        for cls in CLASS_ORDER:
            class_totals[cls] += class_counts[cls]
        print(f"Finalized {month_file} | rows: {before:,} -> {after:,}")

    print("Done")
    print(f"CSV files processed:                 {files_processed:,}")
    print(f"Rows scanned from SWAN CSVs:        {total_rows_read:,}")
    print(f"Files with no flare events:         {skipped_no_events:,}")
    print(f"Files unreadable or missing schema: {skipped_unreadable:,}")
    print(f"Monthly files written:              {len(touched_month_files):,}")
    print(f"Hourly rows pre-finalize:           {total_before:,}")
    print(f"Hourly rows final (unique):         {total_after:,}")
    print("Class distribution (unique hourly AR-events):")
    for cls in CLASS_ORDER:
        print(f"  {cls}: {class_totals[cls]:,}")


if __name__ == "__main__":
    main()

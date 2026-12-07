"""Collect all flare-positive entries from SWAN CSV files into one CSV.

This script scans SWAN partition CSV files (default: $BZ_DATA_ROOT/SWAN/partition*/),
keeps rows where any flare indicator is positive, and writes all such rows into one file.

Example:
    uv run python data_visualization/collect_swan_flare_entries.py \
        --swan-base $BZ_DATA_ROOT/SWAN \
        --output $BZ_DATA_ROOT/SWAN/all_flare_entries.csv \
        --overwrite
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from dataloader.paths import DATA_ROOT

FLARE_COLS = (
    "BFLARE",
    "CFLARE",
    "MFLARE",
    "XFLARE",
)  # binary 0.0, 1.0 for flare occurance in 12-min window
CLASS_ORDER = ("B", "C", "M", "X")
LABEL_COLS = tuple(f"{c}_LABEL" for c in FLARE_COLS)
OUTPUT_COLS = [
    "sharp_id",
    "partition",
    "source_csv",
    "Timestamp",
    "max_flare_class",
    *FLARE_COLS,
    *LABEL_COLS,
]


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect all flare-positive SWAN rows into one CSV file."
    )
    parser.add_argument(
        "--swan-base",
        type=Path,
        default=(DATA_ROOT / "SWAN"),
        help="Root directory containing partition* folders with SHARP CSV files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(DATA_ROOT / "SWAN/all_flare_entries.csv"),
        help="Path of consolidated output CSV.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=50_000,
        help="Rows per chunk for streaming CSV reads.",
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
        help="Overwrite output file if it already exists.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N CSV files.",
    )
    return parser.parse_args()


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


def strongest_class(flare_vals: pd.DataFrame, threshold: float) -> np.ndarray:
    n = len(flare_vals)
    out = np.full(n, "", dtype=object)

    x = flare_vals["XFLARE"].to_numpy()
    m = flare_vals["MFLARE"].to_numpy()
    c = flare_vals["CFLARE"].to_numpy()
    b = flare_vals["BFLARE"].to_numpy()

    out[b >= threshold] = "B"
    out[c >= threshold] = "C"
    out[m >= threshold] = "M"
    out[x >= threshold] = "X"
    return out


def summarize_flare_file(
    output_path: Path,
    min_flare: float,
    chunksize: int = 200_000,
) -> tuple[int, dict[str, int]]:
    counts = {c: 0 for c in CLASS_ORDER}
    total_rows = 0

    reader = pd.read_csv(output_path, chunksize=chunksize, low_memory=False)
    for chunk in reader:
        total_rows += len(chunk)
        if len(chunk) == 0:
            continue

        if "max_flare_class" in chunk.columns:
            classes = chunk["max_flare_class"].astype(str).str.strip().str.upper()
            for cls in CLASS_ORDER:
                counts[cls] += int((classes == cls).sum())
            continue

        flare_values = pd.DataFrame(index=chunk.index)
        for col in FLARE_COLS:
            if col in chunk.columns:
                flare_values[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(
                    0.0
                )
            else:
                flare_values[col] = 0.0

        x_pos = flare_values["XFLARE"].ge(min_flare)
        m_pos = flare_values["MFLARE"].ge(min_flare)
        c_pos = flare_values["CFLARE"].ge(min_flare)
        b_pos = flare_values["BFLARE"].ge(min_flare)

        counts["X"] += int(x_pos.sum())
        counts["M"] += int((~x_pos & m_pos).sum())
        counts["C"] += int((~x_pos & ~m_pos & c_pos).sum())
        counts["B"] += int((~x_pos & ~m_pos & ~c_pos & b_pos).sum())

    return total_rows, counts


def print_summary_stats(output_path: Path, min_flare: float) -> None:
    try:
        total_rows, counts = summarize_flare_file(output_path, min_flare=min_flare)
    except Exception as exc:
        print(f"Could not compute summary stats from {output_path}: {exc}")
        return

    print("Flare class summary (by strongest class):")
    print(f"Summary source: {output_path}")
    print(f"Total flare rows: {total_rows:,}")
    for cls in CLASS_ORDER:
        pct = (100.0 * counts[cls] / total_rows) if total_rows > 0 else 0.0
        print(f"  {cls}: {counts[cls]:,} ({pct:.2f}%)")


def process_csv(
    csv_path: Path,
    output_path: Path,
    chunksize: int,
    min_flare: float,
    header_written: bool,
) -> tuple[bool, int, int]:
    delim = detect_delimiter(csv_path)
    header_cols = read_header_columns(csv_path)
    if not header_cols:
        return header_written, 0, 0

    flare_cols_present = [c for c in FLARE_COLS if c in header_cols]
    if not flare_cols_present or "Timestamp" not in header_cols:
        return header_written, 0, 0

    usecols = (
        ["Timestamp"]
        + [c for c in FLARE_COLS if c in header_cols]
        + [c for c in LABEL_COLS if c in header_cols]
    )

    rows_read = 0
    rows_kept = 0

    sharp_id = int(csv_path.stem) if csv_path.stem.isdigit() else -1
    source_csv = str(csv_path)
    partition = csv_path.parent.name

    try:
        reader = pd.read_csv(
            csv_path,
            usecols=usecols,
            chunksize=chunksize,
            **read_csv_kwargs(delim),
        )
    except Exception:
        return header_written, 0, 0

    for chunk in reader:
        rows_read += len(chunk)

        for col in FLARE_COLS:
            if col not in chunk.columns:
                chunk[col] = 0.0
        for col in LABEL_COLS:
            if col not in chunk.columns:
                chunk[col] = pd.NA

        flare_values = (
            chunk[list(FLARE_COLS)].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        )
        flare_mask = flare_values.ge(min_flare).any(axis=1)
        if not flare_mask.any():
            continue

        kept = chunk.loc[flare_mask, ["Timestamp", *FLARE_COLS, *LABEL_COLS]].copy()
        kept.insert(0, "sharp_id", sharp_id)
        kept.insert(1, "partition", partition)
        kept.insert(2, "source_csv", source_csv)

        kept_flare_values = flare_values.loc[flare_mask]
        kept.insert(4, "max_flare_class", strongest_class(kept_flare_values, min_flare))
        kept = kept[OUTPUT_COLS]

        kept.to_csv(
            output_path,
            mode="a",
            index=False,
            header=not header_written,
        )
        header_written = True
        rows_kept += len(kept)

    return header_written, rows_read, rows_kept


def main() -> None:
    args = parse_args()

    swan_base = args.swan_base.resolve()
    output_path = args.output.resolve()

    if not swan_base.exists():
        raise FileNotFoundError(f"SWAN base directory does not exist: {swan_base}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        if not args.overwrite:
            print(f"Output already exists: {output_path}")
            print("Skipping collection and computing stats from existing file.")
            print_summary_stats(output_path, min_flare=args.min_flare)
            return
        output_path.unlink()

    csv_files = discover_csv_files(swan_base, recursive=args.recursive)
    csv_files = [p for p in csv_files if p.resolve() != output_path]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under: {swan_base}")

    print(f"Found {len(csv_files):,} CSV files")
    print(f"Writing flare entries to: {output_path}")

    header_written = False
    files_processed = 0
    total_rows_read = 0
    total_rows_kept = 0

    for idx, csv_path in enumerate(csv_files, start=1):
        header_written, rows_read, rows_kept = process_csv(
            csv_path=csv_path,
            output_path=output_path,
            chunksize=args.chunksize,
            min_flare=args.min_flare,
            header_written=header_written,
        )
        files_processed += 1
        total_rows_read += rows_read
        total_rows_kept += rows_kept

        if idx % args.progress_every == 0 or idx == len(csv_files):
            print(
                f"[{idx:,}/{len(csv_files):,}] files | "
                f"rows scanned: {total_rows_read:,} | "
                f"flare rows kept: {total_rows_kept:,}"
            )

    if not header_written:
        # Ensure a valid CSV with headers even if no flare rows were found.
        pd.DataFrame(columns=OUTPUT_COLS).to_csv(output_path, index=False)

    print("Done")
    print(f"Processed CSV files: {files_processed:,}")
    print(f"Rows scanned:        {total_rows_read:,}")
    print(f"Flare rows collected:{total_rows_kept:,}")
    print_summary_stats(output_path, min_flare=args.min_flare)


if __name__ == "__main__":
    main()

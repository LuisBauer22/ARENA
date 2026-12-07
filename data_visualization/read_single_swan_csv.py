"""Read one SWAN SHARP CSV and extract flare-positive rows.

Example:
    uv run python data_visualization/read_single_swan_csv.py \
        --sharp-id 1449 \
        --output $BZ_DATA_ROOT/SWAN/flare_entries_1449.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from dataloader.paths import DATA_ROOT

FLARE_COLS = ("BFLARE", "CFLARE", "MFLARE", "XFLARE")
LABEL_COLS = tuple(f"{c}_LABEL" for c in FLARE_COLS)


def detect_delimiter(csv_path: Path) -> str:
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    if "\t" in header:
        return "\t"
    if "," in header:
        return ","
    return "whitespace"


def read_swan_csv(csv_path: Path) -> pd.DataFrame:
    delim = detect_delimiter(csv_path)
    if delim == "\t":
        return pd.read_csv(csv_path, sep="\t", low_memory=False)
    if delim == ",":
        return pd.read_csv(csv_path, low_memory=False)
    return pd.read_csv(
        csv_path,
        sep=r"\s{2,}",
        engine="python",
        on_bad_lines="skip",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read one SWAN CSV and keep flare-positive rows."
    )
    parser.add_argument(
        "--swan-base",
        type=Path,
        default=(DATA_ROOT / "SWAN"),
        help="Root directory containing partition* folders.",
    )
    parser.add_argument(
        "--sharp-id",
        type=int,
        default=1449,
        help="SHARP id to read (default: 1449).",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Optional direct path to CSV. Overrides --sharp-id search.",
    )
    parser.add_argument(
        "--min-flare",
        type=float,
        default=1.0,
        help="Minimum flare value to consider a row positive.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output CSV path for filtered flare rows.",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=20,
        help="How many filtered rows to print as preview.",
    )
    return parser.parse_args()


def strongest_class(flare_vals: pd.DataFrame, threshold: float) -> np.ndarray:
    out = np.full(len(flare_vals), "", dtype=object)
    out[flare_vals["BFLARE"].to_numpy() >= threshold] = "B"
    out[flare_vals["CFLARE"].to_numpy() >= threshold] = "C"
    out[flare_vals["MFLARE"].to_numpy() >= threshold] = "M"
    out[flare_vals["XFLARE"].to_numpy() >= threshold] = "X"
    return out


def find_csv(swan_base: Path, sharp_id: int) -> Path:
    matches = sorted(swan_base.glob(f"partition*/{sharp_id}.csv"))
    if not matches:
        matches = sorted(swan_base.rglob(f"{sharp_id}.csv"))
    if not matches:
        raise FileNotFoundError(
            f"Could not find CSV for SHARP {sharp_id} under {swan_base}"
        )
    return matches[0]


def main() -> None:
    args = parse_args()
    swan_base = args.swan_base.resolve()

    if args.csv_path is not None:
        csv_path = args.csv_path.resolve()
    else:
        csv_path = find_csv(swan_base, args.sharp_id)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV does not exist: {csv_path}")

    df = read_swan_csv(csv_path)
    missing = [c for c in FLARE_COLS if c not in df.columns]
    if "Timestamp" not in df.columns:
        raise ValueError("CSV must contain a Timestamp column")

    for col in FLARE_COLS:
        if col not in df.columns:
            df[col] = 0.0
    for col in LABEL_COLS:
        if col not in df.columns:
            df[col] = pd.NA

    flare_values = (
        df[list(FLARE_COLS)].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    )
    flare_mask = flare_values.ge(args.min_flare).any(axis=1)

    out = df.loc[flare_mask, ["Timestamp", *FLARE_COLS, *LABEL_COLS]].copy()
    out.insert(
        0, "sharp_id", int(csv_path.stem) if csv_path.stem.isdigit() else args.sharp_id
    )
    out.insert(1, "partition", csv_path.parent.name)
    out.insert(2, "source_csv", str(csv_path))
    out.insert(
        4,
        "max_flare_class",
        strongest_class(flare_values.loc[flare_mask], args.min_flare),
    )

    print(f"CSV: {csv_path}")
    print(f"Rows total: {len(df):,}")
    print(f"Rows with flare >= {args.min_flare}: {len(out):,}")
    if missing:
        print(f"Missing flare columns filled with 0.0: {missing}")

    if len(out) > 0:
        print("Class counts:")
        print(out["max_flare_class"].value_counts().sort_index().to_string())

    preview_cols = ["Timestamp", "max_flare_class", *FLARE_COLS]
    print("Preview:")
    print(out[preview_cols].head(args.preview_rows).to_string(index=False))

    if args.output is not None:
        output_path = args.output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_path, index=False)
        print(f"Wrote filtered rows to: {output_path}")


if __name__ == "__main__":
    main()

"""Combine per-run `*_confusion_matrix.csv` files (as produced by
confusion_matrix_from_predictions.py) into a single CSV, sorted by
aggregation method (abmil vs self-attn CLS) and validation month pair.

Usage:
    <venv>/bin/python evaluation/combine_confusion_matrices.py <confusion_matrix_dir> [--output combined.csv]
"""

import argparse
import re
from pathlib import Path

import pandas as pd

MONTH_PAIR_ORDER = ["jan_feb", "march_april", "may_june", "july_august", "september_october"]
MONTH_PAIR_PATTERN = re.compile(
    r"(?i)(january_february|jan_febr?|march_april|may_june|july_august|september_october)"
)
AGGREGATION_PATTERNS = [
    ("self_attn_CLS", re.compile(r"self_attn_CLS", re.IGNORECASE)),
    ("abmil", re.compile(r"abmil", re.IGNORECASE)),
]


def parse_month_pair(name: str) -> str:
    m = MONTH_PAIR_PATTERN.search(name)
    if m is None:
        return "unknown"
    text = m.group(0).lower()
    if text.startswith("jan"):
        return "jan_feb"
    return text


def parse_aggregation_method(name: str) -> str:
    for label, pattern in AGGREGATION_PATTERNS:
        if pattern.search(name):
            return label
    return "unknown"


def month_pair_sort_key(month_pair: str) -> int:
    try:
        return MONTH_PAIR_ORDER.index(month_pair)
    except ValueError:
        return len(MONTH_PAIR_ORDER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confusion_matrix_dir", type=Path, help="Directory containing *_confusion_matrix.csv files")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path (default: <dir>/combined_confusion_matrices.csv)")
    args = parser.parse_args()

    cm_dir = args.confusion_matrix_dir.resolve()
    csv_paths = sorted(cm_dir.glob("*_confusion_matrix.csv"))
    if not csv_paths:
        print(f"WARNING: no *_confusion_matrix.csv files found in {cm_dir}")
        return

    rows = []
    for csv_path in csv_paths:
        run_name = csv_path.name.removesuffix("_confusion_matrix.csv")
        cm = pd.read_csv(csv_path, index_col=0)
        tn = int(cm.loc["actual_negative", "predicted_negative"])
        fp = int(cm.loc["actual_negative", "predicted_positive"])
        fn = int(cm.loc["actual_positive", "predicted_negative"])
        tp = int(cm.loc["actual_positive", "predicted_positive"])

        rows.append({
            "run_name": run_name,
            "aggregation_method": parse_aggregation_method(run_name),
            "val_month_pair": parse_month_pair(run_name),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })

    combined = pd.DataFrame(rows)
    combined["_month_pair_order"] = combined["val_month_pair"].map(month_pair_sort_key)
    combined = combined.sort_values(
        ["aggregation_method", "_month_pair_order"]
    ).drop(columns="_month_pair_order").reset_index(drop=True)

    output_path = args.output.resolve() if args.output is not None else cm_dir / "combined_confusion_matrices.csv"
    combined.to_csv(output_path, index=False)
    print(combined.to_string(index=False))
    print(f"\nSaved combined confusion matrices to {output_path}")


if __name__ == "__main__":
    main()

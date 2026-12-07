"""Compute and save the test-set confusion matrix for a run directory.

Loads `test_set_predictions.csv` (columns: timestamp, prob, label) from a given
run directory, thresholds `prob` at 0.5 to get the predicted label, prints the
resulting confusion matrix, and writes it to `test_set_confusion_matrix.csv`
inside that same directory.

Also scans sibling run directories that share the same name but swap out the
val-month-pair substring (e.g. `september_october` -> `jan_feb`,
`march_april`, `may_june`, `july_august`) and repeats the procedure for each
one that exists. Missing sibling directories or missing predictions files are
reported as warnings, not errors.

Usage:
    <venv>/bin/python evaluation/confusion_matrix_from_predictions.py <run_dir> [--threshold 0.5]
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PREDICTIONS_FILENAME = "test_set_predictions.csv"
CONFUSION_MATRIX_FILENAME = "test_set_confusion_matrix.csv"

# Known spellings of each bimonthly val-window pair as they appear in run
# directory names across the experiments tree. Matching is case-insensitive;
# within a pair, all aliases are treated as equivalent.
MONTH_PAIR_ALIASES: list[list[str]] = [
    ["january_february", "jan_feb", "Jan_Febr", "jan_febr"],
    ["march_april"],
    ["may_june"],
    ["july_august"],
    ["september_october"],
]


def find_month_pair_match(name: str) -> tuple[int, str, int, int] | None:
    """Find which known month-pair alias occurs in `name`.

    Returns (pair_index, matched_substring, start, end) for the longest
    matching alias, or None if no known month-pair alias is present.
    """
    best: tuple[int, str, int, int] | None = None
    for pair_idx, aliases in enumerate(MONTH_PAIR_ALIASES):
        for alias in aliases:
            m = re.search(re.escape(alias), name, flags=re.IGNORECASE)
            if m is None:
                continue
            if best is None or (m.end() - m.start()) > (best[3] - best[2]):
                best = (pair_idx, m.group(0), m.start(), m.end())
    return best


def find_sibling_run_dirs(run_dir: Path) -> list[Path]:
    """Enumerate candidate sibling run directories that swap the month-pair
    substring for another known pair, one candidate per alternate pair
    (preferring the first alias of each pair that already exists on disk,
    falling back to the first alias otherwise). Candidates may or may not
    exist on disk; existence is checked by the caller so missing ones can be
    warned about explicitly.
    """
    match = find_month_pair_match(run_dir.name)
    if match is None:
        return []
    matched_pair_idx, matched_text, start, end = match

    candidates: list[Path] = []
    for pair_idx, aliases in enumerate(MONTH_PAIR_ALIASES):
        if pair_idx == matched_pair_idx:
            continue
        pair_candidates = [
            run_dir.parent / (run_dir.name[:start] + alias + run_dir.name[end:])
            for alias in aliases
        ]
        existing = [c for c in pair_candidates if c.is_dir()]
        candidates.append(existing[0] if existing else pair_candidates[0])

    return candidates


def compute_confusion_matrix(predictions_csv: Path, threshold: float) -> pd.DataFrame:
    df = pd.read_csv(predictions_csv)
    actual = df["label"].astype(int).to_numpy()
    predicted = (df["prob"].to_numpy() >= threshold).astype(int)

    tn = int(np.sum((actual == 0) & (predicted == 0)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    tp = int(np.sum((actual == 1) & (predicted == 1)))

    return pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["actual_negative", "actual_positive"],
        columns=["predicted_negative", "predicted_positive"],
    )


def process_run_dir(run_dir: Path, threshold: float, output_dir: Path | None = None) -> None:
    print(f"\n=== {run_dir} ===")
    if not run_dir.is_dir():
        print(f"WARNING: run directory does not exist: {run_dir}")
        return

    predictions_csv = run_dir / PREDICTIONS_FILENAME
    if not predictions_csv.is_file():
        print(f"WARNING: {PREDICTIONS_FILENAME} not found in {run_dir}")
        return

    cm = compute_confusion_matrix(predictions_csv, threshold)
    print(cm.to_string())

    if output_dir is None:
        out_path = run_dir / CONFUSION_MATRIX_FILENAME
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{run_dir.name}_confusion_matrix.csv"
    cm.to_csv(out_path)
    print(f"Saved confusion matrix to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Path to the run directory containing test_set_predictions.csv")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for the positive class (default: 0.5)")
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="If set, save '<run_dir_name>_confusion_matrix.csv' here for every processed run "
             "instead of writing test_set_confusion_matrix.csv into each run directory "
             "(useful when the run directory is read-only).",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir is not None else None
    process_run_dir(run_dir, args.threshold, output_dir)

    sibling_dirs = find_sibling_run_dirs(run_dir)
    if not sibling_dirs:
        match = find_month_pair_match(run_dir.name)
        if match is None:
            print(f"\nNo known month-pair substring found in '{run_dir.name}'; skipping sibling scan.")
        else:
            print(f"\nNo sibling month-pair run directories found next to {run_dir}.")
        return

    for sibling in sibling_dirs:
        process_run_dir(sibling, args.threshold, output_dir)


if __name__ == "__main__":
    main()

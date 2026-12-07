"""Recompute aggregate test-set metrics for an arbitrary date range from an already-saved
test_set_predictions.csv, without touching the model or rerunning any inference.

Only works for timestamps already present in the predictions file — this is a pure
filter + re-aggregate over cached per-sample predictions (see
training.metrics.metrics_from_predictions_df / training.trainer.evaluate_test_set_cached
for the same logic used when test-set evaluation is run normally).

Read-only w.r.t. the predictions file: it never writes to test_set_predictions.csv, only
to the separate output CSV given by --output (or its default, test_metrics_<start>_<end>.csv).

Usage:
    uv run python evaluation/recompute_test_metrics.py \\
        --run_dir $BZ_EXPERIMENTS_ROOT/mil/.../some_run \\
        --start 2023-01-01 --end 2023-04-30
"""

import argparse
from pathlib import Path

import pandas as pd

from training.metrics import metrics_from_predictions_df
from training.trainer import parse_mixed_timestamps


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, type=Path, help="Run directory containing test_set_predictions.csv")
    parser.add_argument("--start", required=True, help="Start date (inclusive), e.g. 2023-01-01")
    parser.add_argument("--end", required=True, help="End date (inclusive), e.g. 2023-04-30")
    parser.add_argument(
        "--predictions_csv", default=None,
        help="Defaults to <run_dir>/test_set_predictions.csv",
    )
    parser.add_argument(
        "--output", default=None,
        help="Defaults to <run_dir>/test_metrics_<start>_<end>.csv",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = args.run_dir.resolve()
    predictions_csv = Path(args.predictions_csv) if args.predictions_csv else run_dir / "test_set_predictions.csv"
    if not predictions_csv.exists():
        raise FileNotFoundError(f"No predictions file found at {predictions_csv}")

    df = pd.read_csv(predictions_csv)
    if "timestamp" not in df.columns:
        raise ValueError(f"{predictions_csv} has no 'timestamp' column")

    ts = parse_mixed_timestamps(df["timestamp"])
    start = pd.to_datetime(args.start)
    end = pd.to_datetime(args.end)
    mask = (ts >= start) & (ts <= end)

    subset_df = df[mask].reset_index(drop=True)
    if subset_df.empty:
        raise ValueError(
            f"No cached predictions found for {args.start}..{args.end} in {predictions_csv}. "
            "Run test evaluation for this range first (e.g. via evaluation/submit_test_eval.py) "
            "before trying to recompute metrics for it."
        )

    print(
        f"Found {len(subset_df)} cached predictions in [{args.start}, {args.end}] "
        f"out of {len(df)} total rows in {predictions_csv}.", flush=True,
    )

    results = metrics_from_predictions_df(subset_df)
    print(f"Recomputed metrics over {len(subset_df)} timestamps: {results}", flush=True)

    output_csv = Path(args.output) if args.output else run_dir / f"test_metrics_{args.start}_{args.end}.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([results]).to_csv(output_csv, index=False)
    print(f"Saved recomputed results to {output_csv}", flush=True)


if __name__ == "__main__":
    main()

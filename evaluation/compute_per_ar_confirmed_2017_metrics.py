#!/usr/bin/env python3
"""
Recompute test-set metrics for each of the 5 cross-val runs, restricted to
the 2017 timestamps whose 24h-lookahead label is confirmed at the per-AR
level (see data/index_files/build_2017_per_ar_overlap_csv.py and the
resulting data/index_files/flare_2017_per_AR_overlap/total.csv).

Pure filter + re-aggregate over each run's cached test_set_predictions.csv
(training.metrics.metrics_from_predictions_df) — no model rerun.

Output: one row per run/val-month, one column per metric, written to
evaluation/outputs/per_ar_confirmed_2017_test_metrics.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from training.metrics import metrics_from_predictions_df
from training.trainer import parse_mixed_timestamps
from dataloader.paths import EXPERIMENTS_ROOT

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_CSV = REPO_ROOT / "data" / "index_files" / "flare_2017_per_AR_overlap" / "total.csv"

EXPERIMENTS_DIR = (EXPERIMENTS_ROOT / "mil/fixed_size_images/resnet18")
RUN_DIR_TEMPLATE = (
    "flare_MIL_undersampling_abmil_hmi_only_{month}"
    "_val_1_month_buffer_post_2016_test_2h_cadence"
)
MONTHS = ["jan_feb", "march_april", "may_june", "july_august", "september_october"]

OUTPUT_CSV = Path(__file__).resolve().parent / "outputs" / "per_ar_confirmed_2017_test_metrics.csv"
CONFUSION_MATRIX_DIR = Path(__file__).resolve().parent / "outputs" / "per_ar_confirmed_2017_confusion_matrices"


def confusion_matrix_df(subset_df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    actual = subset_df["label"].astype(int).to_numpy()
    predicted = (subset_df["prob"].to_numpy() >= threshold).astype(int)

    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    tp = int(((actual == 1) & (predicted == 1)).sum())

    return pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["actual_negative", "actual_positive"],
        columns=["predicted_negative", "predicted_positive"],
    )


def main() -> None:
    index_df = pd.read_csv(INDEX_CSV)
    index_ts = parse_mixed_timestamps(index_df["timestamp"])
    confirmed_label = pd.Series(index_df["label"].astype(int).values, index=index_ts)
    print(f"Loaded {len(confirmed_label):,} confirmed 2017 timestamps from {INDEX_CSV}")

    rows: dict[str, dict[str, float]] = {}
    for month in MONTHS:
        run_dir = EXPERIMENTS_DIR / RUN_DIR_TEMPLATE.format(month=month)
        predictions_csv = run_dir / "test_set_predictions.csv"
        if not predictions_csv.exists():
            print(f"  [{month}] skip: {predictions_csv} not found")
            continue

        df = pd.read_csv(predictions_csv)
        ts = parse_mixed_timestamps(df["timestamp"])
        mask = ts.isin(confirmed_label.index)
        subset_df = df[mask].reset_index(drop=True)
        # Overwrite with the per-AR-confirmed label -- test_set_predictions.csv carries the
        # original global (unconfirmed) label, which is not what we want to score against here.
        subset_df["label"] = confirmed_label.loc[ts[mask].values].astype(float).values

        print(f"  [{month}] {len(subset_df):,} / {len(df):,} predictions overlap with confirmed 2017 set "
              f"(confirmed positives: {int(subset_df['label'].sum())})")
        if subset_df.empty:
            continue

        results = metrics_from_predictions_df(subset_df)
        rows[month] = results

        CONFUSION_MATRIX_DIR.mkdir(parents=True, exist_ok=True)
        cm = confusion_matrix_df(subset_df)
        cm_path = CONFUSION_MATRIX_DIR / f"{run_dir.name}_confusion_matrix.csv"
        cm.to_csv(cm_path)
        print(f"  [{month}] saved confusion matrix to {cm_path}")

    out_df = pd.DataFrame.from_dict(rows, orient="index")
    out_df.index.name = "val_month"

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV)
    print(f"\nWrote {OUTPUT_CSV}")
    print(out_df[["tss", "hss", "precision_ppv"]])


if __name__ == "__main__":
    main()

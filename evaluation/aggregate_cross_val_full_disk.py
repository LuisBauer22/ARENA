"""Aggregates results across the 5 folds submitted by run_cross_val_full_disk.py.

For each fold (month_data_dict entry in cross_val_full_disk.py):
  - locates its run_dir (same derivation as train_condor: get_local_run_dir on the
    fold's config)
  - reads val_metrics.csv and picks the row with the highest val_tss
  - reads test_set_results.csv (the single-row test-set metrics)
  - combines both into one row of a per-fold summary CSV
  - copies test_set_predictions.csv into <out_dir> under a per-fold filename

Writes, per fold:
  <out_dir>/test_set_predictions_<fold>.csv   that fold's test-set predictions, unchanged

And overall:
  <out_dir>/cross_val_summary.csv   one row per fold (best-val-epoch metrics + test metrics),
                                     plus a trailing "median" row with the per-metric median
                                     across folds

Example
-------
    uv run python evaluation/aggregate_cross_val_full_disk.py \\
        --out_dir results/full_disk_cross_val
"""
from __future__ import annotations

import argparse
import os
from os.path import join

import pandas as pd
import yaml

from evaluation.cross_val_full_disk import REPO_DIR, base_config, build_config_for_month, month_data_dict
from dataloader.paths import existing_path
from training.train import get_local_run_dir


def resolve_dir(run_dir: str) -> str:
    """Return run_dir, or its counterpart below $BZ_MOUNT_PREFIX if run_dir doesn't exist
    (see dataloader.paths.existing_path)."""
    return existing_path(run_dir)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config", default=None,
        help="Base config the fold configs were derived from (must match what "
             "run_cross_val_full_disk.py --config used). Omit for the original flare cross-val.",
    )
    parser.add_argument(
        "--out_dir", default=join(REPO_DIR, "results", "full_disk_cross_val"),
        help="Directory to write cross_val_summary.csv and test_set_predictions.csv into.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    use_base_run_name = args.config is not None
    config = args.config or base_config
    with open(config if os.path.isabs(config) else join(REPO_DIR, config)) as f:
        base_cfg = yaml.safe_load(f)

    summary_rows = []

    for month_key, month_entry in month_data_dict.items():
        cfg = build_config_for_month(base_cfg, month_key, month_entry, use_base_run_name)
        run_dir = resolve_dir(str(get_local_run_dir(cfg)))
        print(f"[{month_key}] run_dir: {run_dir}", flush=True)

        val_metrics = pd.read_csv(join(run_dir, "val_metrics.csv"))
        best_val_row = val_metrics.loc[val_metrics["val_tss"].idxmax()]

        test_results = pd.read_csv(join(run_dir, "test_set_results.csv"))
        test_row = test_results.iloc[0]

        row = {"fold": month_key, "run_dir": run_dir}
        # val_metrics.csv columns are already prefixed "val_" (plus "epoch"/"step");
        # tag them "best_" instead of stacking another "val_" prefix on top.
        row.update({f"best_{k}": v for k, v in best_val_row.items()})
        row.update({f"test_{k}": v for k, v in test_row.items()})
        summary_rows.append(row)

        predictions_df = pd.read_csv(join(run_dir, "test_set_predictions.csv"))
        predictions_path = join(args.out_dir, f"test_set_predictions_{month_key}.csv")
        predictions_df.to_csv(predictions_path, index=False)
        print(f"Saved {len(predictions_df)} test-set predictions -> {predictions_path}")

    summary_df = pd.DataFrame(summary_rows)

    metric_cols = [c for c in summary_df.columns if c not in ("fold", "run_dir")]
    median_row = {"fold": "median", "run_dir": ""}
    median_row.update(summary_df[metric_cols].median(numeric_only=True).to_dict())
    summary_df = pd.concat([summary_df, pd.DataFrame([median_row])], ignore_index=True)

    summary_path = join(args.out_dir, "cross_val_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved per-fold summary (best val epoch + test results, plus cross-fold median) -> {summary_path}")

    print("\nPer-fold summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

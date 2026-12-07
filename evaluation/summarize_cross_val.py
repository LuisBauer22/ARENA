"""Collects cross-val results for a base config and writes one summary CSV.

Given the base config that was passed to run_cross_val_mil.py / run_cross_val_full_disk.py /
run_cross_val_per_ar.py, this derives the 5 fold configs (same code as the run scripts, picked
by the config's `pipeline` key: "mil", "full_disk" or "per_ar"), locates each fold's run_dir via get_local_run_dir,
and for every fold extracts
  - the val_metrics.csv row with the highest val_tss  (columns prefixed "best_")
  - the single-row test_set_results.csv               (columns prefixed "test_")

The test metrics are recomputed from the fold's full test predictions
(full_test_predictions.csv, falling back to test_set_predictions.csv) via
training.metrics.metrics_from_predictions_df, and also for two date subsets (2017 and
2020-2024). Per fold this (over)writes in the fold's run_dir:
  test_set_results.csv, test_set_results_2017.csv, test_set_results_2020_2024.csv

The CSV (one row per fold, plus a trailing "median" row) is written to the jan_feb
fold's run_dir as cross_val_summary.csv. cross_val_all_folds.csv has one row per (fold, split) with
all metrics for validation (best epoch), test 2017-2024 (empty + warning if any of those years has no
data), test 2017 and test 2020-2024 (warnings if empty / a year is missing). Additionally cross_val_master.csv holds one row each
for the median over folds of: validation (best epoch), full test set, test 2017, test 2020-2024.

Usage:
    uv run python evaluation/summarize_cross_val.py --config config/ar_aggregates/flare_mil.yaml
    uv run python evaluation/summarize_cross_val.py --config config/full_disk_images/flare_full_disk.yaml
    uv run python evaluation/summarize_cross_val.py --config config/flare_per_ar/flare_per_ar_confirmed_only_all_channels_cv.yaml
    (optional: --out_dir DIR to write somewhere else)
"""
from __future__ import annotations

import argparse
import os
from os.path import join

import numpy as np
import pandas as pd
import yaml

from evaluation import cross_val_full_disk, cross_val_mil, cross_val_per_ar
from training.metrics import metrics_from_predictions_df
from dataloader.paths import existing_path
from training.train import get_local_run_dir

OUT_FOLD = "jan_feb"
PREDICTION_FILES = ("full_test_predictions.csv", "test_set_predictions.csv")
# name -> (inclusive start year, inclusive end year); None = no filtering
TEST_SUBSETS = {
    "": None,
    "_2017": (2017, 2017),
    "_2020_2024": (2020, 2024),
    "_2017_2024": (2017, 2024),
}
# Subsets that are left out (empty) when any year of their range has no rows; the others only warn.
REQUIRE_ALL_YEARS = {"_2017_2024"}


def resolve_dir(run_dir: str) -> str:
    """Return run_dir, or its counterpart below $BZ_MOUNT_PREFIX if run_dir doesn't exist
    (see dataloader.paths.existing_path)."""
    return existing_path(run_dir)


def recompute_test_results(run_dir: str) -> dict[str, dict]:
    """Recomputes test metrics from the cached predictions for the full test set and the date subsets.

    Writes test_set_results{suffix}.csv into run_dir and returns {suffix: metrics dict}
    (subsets without any rows are skipped).
    """
    pred_path = next((join(run_dir, f) for f in PREDICTION_FILES if os.path.exists(join(run_dir, f))), None)
    if pred_path is None:
        print(f"  WARNING: none of {PREDICTION_FILES} found in {run_dir}", flush=True)
        return {}
    preds = pd.read_csv(pred_path, dtype={"timestamp": str})  # keep strings so both formats parse
    # MIL/full-disk runs store "YYYYMMDD_HHMM", per-AR runs store ISO "YYYY-MM-DD HH:MM:SS"
    ts = pd.to_datetime(preds["timestamp"], format="%Y%m%d_%H%M", errors="coerce")
    unparsed = ts.isna()
    if unparsed.any():
        ts[unparsed] = pd.to_datetime(preds.loc[unparsed, "timestamp"], errors="coerce")
    if ts.isna().any():
        print(f"  WARNING: {int(ts.isna().sum())} unparseable timestamps (kept in the full set only)", flush=True)
    years = ts.dt.year

    old_path = join(run_dir, "test_set_results.csv")
    old = pd.read_csv(old_path).iloc[0].to_dict() if os.path.exists(old_path) else None

    results = {}
    for suffix, year_range in TEST_SUBSETS.items():
        subset = preds if year_range is None else preds[(years >= year_range[0]) & (years <= year_range[1])]
        if subset.empty:
            print(f"  WARNING: no test rows for subset '{suffix or 'full'}' in {pred_path}", flush=True)
            continue
        if year_range is not None:
            missing = [y for y in range(year_range[0], year_range[1] + 1) if not (years[subset.index] == y).any()]
            if missing:
                skip = suffix in REQUIRE_ALL_YEARS
                print(f"  WARNING: subset '{suffix}' has no test rows for year(s) {missing} in {pred_path}"
                      + (" -> left empty" if skip else ""), flush=True)
                if skip:
                    continue
        metrics = metrics_from_predictions_df(subset)
        if suffix == "" and old is not None:
            diverged = {k: (old[k], v) for k, v in metrics.items()
                        if k in old and not np.isclose(old[k], v, rtol=1e-4, atol=1e-6, equal_nan=True)}
            if diverged:
                print(f"  WARNING: RECOMPUTED TEST METRICS DIVERGE FROM EXISTING test_set_results.csv IN {run_dir}!", flush=True)
                for k, (o, n) in diverged.items():
                    print(f"    {k}: old={o:.6f} new={n:.6f}", flush=True)
        pd.DataFrame([metrics]).to_csv(join(run_dir, f"test_set_results{suffix}.csv"), index=False)
        results[suffix] = metrics
    return results


def build_master(rows: list[dict], test_by_fold: dict[str, dict[str, dict]]) -> pd.DataFrame:
    """One row per split (val / test full / 2017 / 2020-2024) holding the median metric over folds."""
    splits = {"val_best_epoch": pd.DataFrame([
        {k.removeprefix("best_").removeprefix("val_"): v for k, v in r.items() if k.startswith("best_")}
        for r in rows
    ])}
    for suffix, name in (("", "test_full"), ("_2017", "test_2017"), ("_2020_2024", "test_2020_2024")):
        splits[name] = pd.DataFrame([t[suffix] for t in test_by_fold.values() if suffix in t])
    master = pd.DataFrame({name: d.median(numeric_only=True) for name, d in splits.items()}).T
    master.insert(0, "n_folds", [len(d) for d in splits.values()])
    master.index.name = "split"
    return master.reset_index()


ALL_FOLDS_SPLITS = (("validation", None), ("test_2017_2024", "_2017_2024"),
                    ("test_2017", "_2017"), ("test_2020_2024", "_2020_2024"))


def build_all_folds(rows: list[dict], test_by_fold: dict[str, dict[str, dict]]) -> pd.DataFrame:
    """Long table: one row per (fold, split) with all metrics; splits without data stay empty (NaN)."""
    out = []
    for row in rows:
        fold = row["fold"]
        val = {k.removeprefix("best_").removeprefix("val_"): v for k, v in row.items() if k.startswith("best_")}
        for split, suffix in ALL_FOLDS_SPLITS:
            metrics = val if suffix is None else test_by_fold.get(fold, {}).get(suffix, {})
            out.append({"fold": fold, "split": split, **metrics})
    return pd.DataFrame(out)


def fold_configs(base_cfg: dict):
    """Yields (month_key, fold_cfg) using the same logic as the matching run_cross_val script."""
    pipeline = base_cfg.get("pipeline")
    if pipeline == "mil":
        module, extra = cross_val_mil, ()
    elif pipeline == "full_disk":
        # run_cross_val_full_disk.py --config always uses "<base run_name>_cv_<month>"
        module, extra = cross_val_full_disk, (True,)
    elif pipeline == "per_ar":
        # fold run_names swap the base name's trailing "Jan_Feb_val" for the fold's run_suffix
        module, extra = cross_val_per_ar, ()
    else:
        raise ValueError(f"Unsupported pipeline '{pipeline}': expected 'mil', 'full_disk' or 'per_ar'")
    for month_key, month_entry in module.month_data_dict.items():
        yield month_key, module.build_config_for_month(base_cfg, month_key, month_entry, *extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Base config (path relative to repo root, or absolute).")
    parser.add_argument("--out_dir", default=None, help="Override the output directory (default: the jan_feb fold's run_dir).")
    args = parser.parse_args()

    config_path = args.config if os.path.isabs(args.config) else join(cross_val_mil.REPO_DIR, args.config)
    with open(config_path) as f:
        base_cfg = yaml.safe_load(f)

    rows, run_dirs, test_by_fold = [], {}, {}
    for month_key, cfg in fold_configs(base_cfg):
        run_dir = resolve_dir(str(get_local_run_dir(cfg, create=False)))
        run_dirs[month_key] = run_dir
        print(f"[{month_key}] run_dir: {run_dir}", flush=True)

        row = {"fold": month_key, "run_dir": run_dir}
        val_path = join(run_dir, "val_metrics.csv")
        test_by_fold[month_key] = recompute_test_results(run_dir)
        test_path = join(run_dir, "test_set_results.csv")
        if os.path.exists(val_path):
            val_metrics = pd.read_csv(val_path)
            best = val_metrics.loc[val_metrics["val_tss"].idxmax()]
            row.update({f"best_{k}": v for k, v in best.items()})
        else:
            print(f"  WARNING: {val_path} missing", flush=True)
        if os.path.exists(test_path):
            row.update({f"test_{k}": v for k, v in pd.read_csv(test_path).iloc[0].items()})
        else:
            print(f"  WARNING: {test_path} missing", flush=True)
        rows.append(row)

    df = pd.DataFrame(rows)
    median_row = {"fold": "median", "run_dir": ""}
    median_row.update(df.drop(columns=["fold", "run_dir"]).median(numeric_only=True).to_dict())
    df = pd.concat([df, pd.DataFrame([median_row])], ignore_index=True)

    out_dir = args.out_dir or run_dirs[OUT_FOLD]
    out_path = join(out_dir, "cross_val_summary.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved cross-val summary -> {out_path}")
    print(df.to_string(index=False))

    master = build_master(rows, test_by_fold)
    master_path = join(out_dir, "cross_val_master.csv")
    master.to_csv(master_path, index=False)
    print(f"\nSaved cross-val master (median over folds) -> {master_path}")
    print(master.to_string(index=False))

    all_folds = build_all_folds(rows, test_by_fold)
    all_folds_path = join(out_dir, "cross_val_all_folds.csv")
    all_folds.to_csv(all_folds_path, index=False)
    print(f"\nSaved per-fold metrics for all splits -> {all_folds_path}")
    print(all_folds.to_string(index=False))


if __name__ == "__main__":
    main()

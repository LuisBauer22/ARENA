"""Collects test_set_predictions.csv from every fold's run_dir in the full-disk
cross-validation sweep defined by cross_val_full_disk.py (month_data_dict + base_config).

For each month fold, the run_dir is derived the same way train_condor does:
build the fold's config (base_config with that fold's val/train date ranges and
run_name substituted in), then get_local_run_dir(cfg).

Copies each fold's test_set_predictions.csv into <out_dir> as
test_set_predictions_<fold>.csv, unmodified.

Example
-------
    uv run python evaluation/collect_test_predictions_cross_val_full_disk.py \\
        --out_dir results/full_disk_cross_val
"""
from __future__ import annotations

import argparse
import os
import shutil
from os.path import join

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
        "--out_dir", default=join(REPO_DIR, "results", "full_disk_cross_val"),
        help="Directory to copy test_set_predictions_<fold>.csv into.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(join(REPO_DIR, base_config)) as f:
        base_cfg = yaml.safe_load(f)

    for month_key, month_entry in month_data_dict.items():
        cfg = build_config_for_month(base_cfg, month_key, month_entry)
        run_dir = resolve_dir(str(get_local_run_dir(cfg)))

        src = join(run_dir, "test_set_predictions.csv")
        dst = join(args.out_dir, f"test_set_predictions_{month_key}.csv")
        shutil.copy2(src, dst)
        print(f"[{month_key}] {src} -> {dst}", flush=True)


if __name__ == "__main__":
    main()

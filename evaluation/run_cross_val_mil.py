"""Generates one config per entry in month_data_dict (see cross_val_mil.py) and
submits a condor training job for each via `train_condor --start_submission`.

Mirrors evaluation/run_cross_val_full_disk.py, but for the MIL pipeline.

Usage:
    uv run python evaluation/run_cross_val_mil.py
    uv run python evaluation/run_cross_val_mil.py --dry_run   # only write configs, don't submit
    uv run python evaluation/run_cross_val_mil.py --config config/ar_aggregates/some_other.yaml
"""
import argparse
import os
from os.path import join

import yaml

from evaluation.cross_val_mil import (
    REPO_DIR,
    base_config,
    build_config_for_month,
    month_data_dict,
)

GENERATED_CONFIG_DIR = join(REPO_DIR, "config", "ar_aggregates", "cross_val")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=base_config,
        help="Base config to derive the 5 fold configs from (path relative to repo root, or absolute).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only write the per-month config files, don't submit condor jobs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    base_config_path = args.config if os.path.isabs(args.config) else join(REPO_DIR, args.config)
    with open(base_config_path) as f:
        base_cfg = yaml.safe_load(f)

    # one sub-directory per base config, so several cross-vals don't overwrite each other
    config_dir = join(GENERATED_CONFIG_DIR, os.path.splitext(os.path.basename(base_config_path))[0])
    os.makedirs(config_dir, exist_ok=True)

    for month_key, month_entry in month_data_dict.items():
        cfg = build_config_for_month(base_cfg, month_key, month_entry)

        config_path = join(config_dir, f"{month_key}.yaml")
        with open(config_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        print(f"Wrote config for '{month_key}' to {config_path}", flush=True)

        if not args.dry_run:
            os.system(f"uv run train_condor --start_submission --config {config_path}")


if __name__ == "__main__":
    main()

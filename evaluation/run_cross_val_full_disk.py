"""Generates one config per entry in month_data_dict (see cross_val_full_disk.py) and
submits a condor training job for each via `train_condor --start_submission`.

Usage:
    uv run python evaluation/run_cross_val_full_disk.py
    uv run python evaluation/run_cross_val_full_disk.py --dry_run   # only write configs, don't submit
    uv run python evaluation/run_cross_val_full_disk.py --config config/full_disk_images/some_other.yaml

With --config, the fold run_names are "<base run_name>_cv_<month>"; without it the
original flare cross-val run_names are used (see cross_val_full_disk.py).
"""
import argparse
import os
from os.path import join

import yaml

from evaluation.cross_val_full_disk import (
    REPO_DIR,
    base_config,
    build_config_for_month,
    month_data_dict,
)

GENERATED_CONFIG_DIR = join(REPO_DIR, "config", "full_disk_images", "cross_val")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=None,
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

    use_base_run_name = args.config is not None
    config = args.config or base_config
    base_config_path = config if os.path.isabs(config) else join(REPO_DIR, config)
    with open(base_config_path) as f:
        base_cfg = yaml.safe_load(f)

    # one sub-directory per base config, so several cross-vals don't overwrite each other
    config_dir = join(GENERATED_CONFIG_DIR, os.path.splitext(os.path.basename(base_config_path))[0])
    os.makedirs(config_dir, exist_ok=True)

    for month_key, month_entry in month_data_dict.items():
        cfg = build_config_for_month(base_cfg, month_key, month_entry, use_base_run_name)

        config_path = join(config_dir, f"{month_key}.yaml")
        with open(config_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        print(f"Wrote config for '{month_key}' to {config_path}", flush=True)

        if not args.dry_run:
            os.system(f"uv run train_condor --start_submission --config {config_path}")


if __name__ == "__main__":
    main()

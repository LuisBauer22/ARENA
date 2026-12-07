"""Generates one config per entry in month_data_dict (see cross_val_per_ar.py) and
submits a condor training job for each via `train_condor --start_submission`.

Mirrors evaluation/run_cross_val_full_disk.py / run_cross_val_mil.py, but for the per_ar
pipeline. Folds whose run directory already exists (finished or started) are skipped,
so re-running only submits the missing ones.

Usage:
    uv run python evaluation/run_cross_val_per_ar.py
    uv run python evaluation/run_cross_val_per_ar.py --dry_run   # only write configs, don't submit
    uv run python evaluation/run_cross_val_per_ar.py --config config/flare_per_ar/some_other.yaml
    uv run python evaluation/run_cross_val_per_ar.py --force     # also resubmit folds with an existing run dir
"""
import argparse
import os
from os.path import join

import yaml

from evaluation.cross_val_per_ar import (
    REPO_DIR,
    base_config,
    build_config_for_month,
    month_data_dict,
)

GENERATED_CONFIG_DIR = join(REPO_DIR, "config", "flare_per_ar", "cross_val")
# where train_condor puts per_ar runs: <checkpoint_root_dir>/single_AR_Flare_prediction/<image_format dir>/<arch>/<run_name>
RUN_SUBDIR = join("single_AR_Flare_prediction", "fixed_size_images")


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
    parser.add_argument(
        "--force",
        action="store_true",
        help="Submit folds even if their run directory already exists.",
    )
    return parser.parse_args()


def run_dir_for(cfg: dict) -> str:
    return join(cfg["logs"]["checkpoint_root_dir"], RUN_SUBDIR, cfg["model"]["arch"], cfg["logs"]["run_name"])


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

        run_dir = run_dir_for(cfg)
        if os.path.exists(run_dir) and not args.force:
            print(f"  skipping '{month_key}': run dir already exists ({run_dir})", flush=True)
            continue

        if not args.dry_run:
            os.system(f"uv run train_condor --start_submission --config {config_path}")


if __name__ == "__main__":
    main()

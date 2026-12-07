#!/usr/bin/env python3
"""Fast, index-only WeightedRandomSampler check (no image I/O).

check_weighted_sampler.py verifies the sampler end-to-end through the real
DataLoader, but that means touching every sampled image file — impractical
for a several-epoch check against a full-size real index_dir (thousands of
rows, NetCDF4 files on network storage). This script builds the same
dataset class with load_images=False (index/label bookkeeping only, no HDF5
reads) and simulates the sampler's index draws directly, so it can check
class-balance and per-row draw statistics over many epochs in seconds.

Supports the per_ar and full_disk pipelines (both use FlareARDataset's
class_weights property). mil is not supported here — use
check_weighted_sampler.py for that.

Usage:
    uv run python dataloader/test_scripts/check_weighted_sampler_index_only.py \\
        --config config/full_disk_images/cme_bz_full_disk.yaml --epochs 4
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dataloader.flare_ar_dataset import SWANFlareDataset
from dataloader.full_disk_dataset import FullDiskARDataset

DEFAULT_CONFIG = "config/full_disk_images/cme_bz_full_disk.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--top_n", type=int, default=10)
    return p.parse_args()


def build_train_dataset(cfg: dict):
    pipeline = cfg.get("pipeline", "per_ar")
    data_cfg = cfg["data"]
    train_cfg = cfg.get("training", {})
    seed = cfg.get("seed", 42)

    common_kwargs = dict(
        index_dir=data_cfg["index_dir"],
        aarp_base=data_cfg["aarp_base"],
        date_range=tuple(data_cfg.get("date_range", ["2010-01-01", "2024-12-31"])),
        split=data_cfg.get("train_date_range", None),
        channels=data_cfg.get("channels", None),
        load_images=False,  # index/label bookkeeping only — no HDF5/NetCDF reads
        zero_out_hmi_noise=data_cfg.get("zero_out_hmi_noise", False),
        channel_normalization=data_cfg.get("channel_normalization", None),
        mode="train",
        augmentations=train_cfg.get("augmentations", None),
        augment_negatives=train_cfg.get("augment_negatives", False),
        undersample_negatives=train_cfg.get("undersample_negatives", False),
        seed=seed,
    )
    if pipeline == "full_disk":
        return pipeline, FullDiskARDataset(**common_kwargs)
    elif pipeline == "per_ar":
        return pipeline, SWANFlareDataset(split_per_ar=data_cfg.get("split_per_ar", False), **common_kwargs)
    else:
        raise ValueError(f"Unsupported pipeline {pipeline!r} for index-only check "
                          f"(use check_weighted_sampler.py for 'mil').")


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(f"Config: {args.config}")
    print(f"data.index_dir: {cfg['data']['index_dir']}")

    pipeline, train_ds = build_train_dataset(cfg)
    print(f"\npipeline={pipeline}")
    print(f"train dataset size: {len(train_ds)}")

    n_pos = int(train_ds._item_labels.sum())
    n_neg = len(train_ds) - n_pos
    print(f"n_pos={n_pos} n_neg={n_neg} ({100 * n_pos / len(train_ds):.2f}% positive)")

    weights = train_ds.class_weights
    print(f"class_weights unique values: {sorted(set(weights.tolist()))}")

    seed = cfg.get("seed", 42)
    g = torch.Generator()
    g.manual_seed(seed)
    sampler = torch.utils.data.WeightedRandomSampler(
        weights.tolist(), num_samples=len(train_ds), replacement=True, generator=g,
    )

    global_counter: Counter = Counter()
    for epoch in range(1, args.epochs + 1):
        idxs = list(iter(sampler))
        labels = train_ds._item_labels[idxs]
        pos = int(labels.sum())
        neg = len(labels) - pos
        counts = Counter(idxs)
        draw_counts = list(counts.values())
        print(f"\n=== Epoch {epoch}/{args.epochs}: {len(idxs)} draws "
              f"({pos} pos / {neg} neg = {100 * pos / len(idxs):.2f}% positive) ===")
        print(f"  unique indices drawn: {len(counts)} / {len(train_ds)}  "
              f"draws/idx: min={min(draw_counts)} max={max(draw_counts)} "
              f"mean={sum(draw_counts) / len(draw_counts):.2f}")
        global_counter.update(idxs)

    print(f"\n=== Cumulative over {args.epochs} epoch(s) ===")
    all_counts = list(global_counter.values())
    print(f"unique indices ever drawn: {len(global_counter)} / {len(train_ds)}")
    print(f"draws/idx cumulative: min={min(all_counts)} max={max(all_counts)} "
          f"mean={sum(all_counts) / len(all_counts):.2f}")
    never = len(train_ds) - len(global_counter)
    print(f"never drawn in {args.epochs} epoch(s): {never} ({100 * never / len(train_ds):.2f}%)")

    print(f"\ntop {args.top_n} most-drawn rows (idx, count, label, filepath):")
    for idx, count in global_counter.most_common(args.top_n):
        row = train_ds._items_df.iloc[idx]
        print(f"  idx={idx:<7} count={count:<3} label={row['label']}  "
              f"filepath={row['filepath']}  aug={row['aug_code']}")


if __name__ == "__main__":
    main()

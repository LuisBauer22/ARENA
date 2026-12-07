#!/usr/bin/env python3
"""Verify WeightedRandomSampler behavior for the training pipeline.

Builds the exact train/val DataLoaders that training/train.py uses (same
build_per_ar / build_mil / build_full_disk functions, so the sampler and its
class weights are identical to a real run), then runs a few simulated epochs
over the *train* loader and one pass over the *val* loader (which is never
sampled), tracking per-image draw counts and pos/neg composition to answer:

  - does the sampler actually rebalance positives vs. negatives?
  - how many distinct images does an epoch touch (with replacement, so some
    images get drawn multiple times and some not at all)?
  - which images are drawn most/least often, cumulatively across epochs?

Usage:
    uv run python dataloader/test_scripts/check_weighted_sampler.py \\
        --config config/full_disk_images/cme_bz_full_disk.yaml --epochs 3

    uv run python dataloader/test_scripts/check_weighted_sampler.py \\
        --config config/flare_per_ar/flare_per_ar_tiny_dataset_claude.yaml --epochs 2
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from collections import Counter
from pathlib import Path

import yaml
from torch.utils.data import WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from training.train import build_full_disk, build_mil, build_per_ar, resolve_device

DEFAULT_CONFIG = "config/full_disk_images/cme_bz_full_disk.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--epochs", type=int, default=3, help="Number of simulated training epochs.")
    p.add_argument("--max_batches", type=int, default=None, help="Cap batches per epoch (for large datasets).")
    p.add_argument("--top_n", type=int, default=10, help="How many most/least frequently drawn images to list.")
    p.add_argument("--skip_val", action="store_true", help="Skip the one-pass validation-set sanity check.")
    return p.parse_args()


def build_loaders(cfg: dict, device: str):
    pipeline = cfg.get("pipeline", "per_ar")
    run_dir = Path(tempfile.mkdtemp(prefix="check_weighted_sampler_"))
    if pipeline == "per_ar":
        _, train_loader, val_loader = build_per_ar(cfg, build_model=False, device=device)
    elif pipeline == "mil":
        _, train_loader, val_loader, _, _ = build_mil(cfg, device=device, run_dir=run_dir)
    elif pipeline == "full_disk":
        _, train_loader, val_loader, _, _ = build_full_disk(cfg, device=device, run_dir=run_dir)
    else:
        raise ValueError(f"Unknown pipeline {pipeline!r}")
    return pipeline, train_loader, val_loader


def batch_keys_and_labels(pipeline: str, batch) -> list[tuple[object, bool]]:
    """Return a (unique_key, is_positive) pair per sample in a batch.

    unique_key identifies *which row of the dataset* was drawn, so repeat
    draws (with replacement, from the weighted sampler) map back to the same
    key. is_positive follows the same "any label==1" rule train.py uses when
    building weighted-sampler weights for the bidirectional MIL task.
    """
    out: list[tuple[object, bool]] = []
    if pipeline in ("per_ar", "full_disk"):
        _, labels, meta = batch
        filepaths = meta["filepath"]
        augs = meta.get("aug", ["original"] * len(filepaths))
        harp_ids = meta.get("harp_id", [None] * len(filepaths))
        for i in range(len(filepaths)):
            harp_id = harp_ids[i]
            # meta fields come back through default_collate as 0-dim tensors/str,
            # which hash by object identity, not value — coerce to plain scalars
            # so repeat draws of the same row collide in the Counter.
            harp_id = int(harp_id) if harp_id is not None else None
            key = (str(filepaths[i]), harp_id, str(augs[i]))
            is_pos = float(labels[i]) > 0.5
            out.append((key, is_pos))
    elif pipeline == "mil":
        _, _, _, labels, metas = batch
        for i, meta in enumerate(metas):
            # Note: augmented duplicates of the same timestamp collide on this key
            # (AggregateARDataset's meta doesn't carry an aug id) — fine for the
            # sampler-balance check below, just means "unique images" is a lower bound.
            key = meta["timestamp"]
            is_pos = bool((labels[i].reshape(-1) > 0.5).any().item())
            out.append((key, is_pos))
    else:
        raise ValueError(f"Unknown pipeline {pipeline!r}")
    return out


def print_epoch_summary(label: str, epoch_counter: Counter, pos_count: int, neg_count: int, top_n: int):
    total = pos_count + neg_count
    print(f"\n=== {label}: {total} draws ({pos_count} pos / {neg_count} neg = "
          f"{100 * pos_count / max(total, 1):.1f}% positive) ===")
    print(f"  unique images drawn this pass: {len(epoch_counter)}")
    counts = list(epoch_counter.values())
    if counts:
        print(f"  draws per unique image: min={min(counts)} max={max(counts)} "
              f"mean={sum(counts) / len(counts):.2f}")
    print(f"  top {top_n} most-drawn images this pass:")
    for key, count in epoch_counter.most_common(top_n):
        print(f"    {count:>4}x  {key}")


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(f"Config: {args.config}", flush=True)

    weighted_sampler_cfg = cfg.get("training", {}).get("weighted_sampler", False)
    print(f"training.weighted_sampler in config: {weighted_sampler_cfg}")

    device = resolve_device(cfg.get("device", "auto"))
    pipeline, train_loader, val_loader = build_loaders(cfg, device)
    print(f"pipeline={pipeline}  device={device}")

    is_weighted = isinstance(train_loader.sampler, WeightedRandomSampler)
    print(f"train_loader.sampler is WeightedRandomSampler: {is_weighted}")
    if not is_weighted:
        print("WARNING: weighted_sampler is not active for this config/loader — "
              "stats below will reflect plain (un-resampled) shuffling instead.")

    n_train = len(train_loader.dataset)
    print(f"train dataset size: {n_train}")

    global_counter: Counter = Counter()
    global_pos = global_neg = 0

    for epoch in range(1, args.epochs + 1):
        epoch_counter: Counter = Counter()
        pos_count = neg_count = 0
        for batch_idx, batch in enumerate(train_loader):
            for key, is_pos in batch_keys_and_labels(pipeline, batch):
                epoch_counter[key] += 1
                if is_pos:
                    pos_count += 1
                else:
                    neg_count += 1
            if args.max_batches is not None and batch_idx + 1 >= args.max_batches:
                break

        print_epoch_summary(f"Epoch {epoch}/{args.epochs} (train)", epoch_counter, pos_count, neg_count, args.top_n)

        global_counter.update(epoch_counter)
        global_pos += pos_count
        global_neg += neg_count

    print(f"\n=== Cumulative over {args.epochs} epoch(s) (full training-set passes) ===")
    print_epoch_summary("Cumulative train draws", global_counter, global_pos, global_neg, args.top_n)
    n_never_drawn = max(0, n_train - len(global_counter))
    print(f"  images never drawn in {args.epochs} epoch(s): {n_never_drawn} "
          f"({100 * n_never_drawn / max(n_train, 1):.1f}% of dataset)")
    least_common = sorted(global_counter.items(), key=lambda kv: kv[1])[: args.top_n]
    print(f"  {args.top_n} least-drawn (but >=1x) images cumulatively:")
    for key, count in least_common:
        print(f"    {count:>4}x  {key}")

    if not args.skip_val:
        val_counter: Counter = Counter()
        val_pos = val_neg = 0
        for batch in val_loader:
            for key, is_pos in batch_keys_and_labels(pipeline, batch):
                val_counter[key] += 1
                if is_pos:
                    val_pos += 1
                else:
                    val_neg += 1
        print_epoch_summary("Validation pass (no sampler — should be exactly 1x per image)",
                             val_counter, val_pos, val_neg, args.top_n)
        max_val_draws = max(val_counter.values(), default=0)
        n_val = len(val_loader.dataset)
        ok = max_val_draws <= 1 and len(val_counter) == n_val
        print(f"  val sanity check (every image exactly once, none skipped): "
              f"{'PASS' if ok else 'FAIL'} (max draws={max_val_draws}, "
              f"unique={len(val_counter)}/{n_val})")


if __name__ == "__main__":
    main()

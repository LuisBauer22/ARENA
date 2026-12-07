"""Compute per-channel mean/std from a fixed number of FlareARDataset samples.

This script reuses dataloader.flare_ar_dataset.FlareARDataset and computes
dataset-level statistics over a fixed-size sample of AARP cutouts.

Parallelism is provided by PyTorch DataLoader workers (num_workers > 0).

Examples
--------
uv run python data_visualization/compute_flare_ar_channel_stats.py \
  --index-dir data/index_files/flare_ar_24h_lookahead \
  --num-images 20000 \
  --num-workers 16 \
  --batch-size 32 \
  --sample-mode random \
  --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataloader.flare_ar_dataset import DEFAULT_CHANNELS, FlareARDataset
from dataloader.transforms import no_norm_resize_transform
from dataloader.paths import DATA_ROOT, REPO_ROOT


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-channel mean/std over a fixed number of images "
            "loaded through FlareARDataset."
        )
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default=str(REPO_ROOT / "data/index_files/flare_ar_24h_lookahead"),
        help="Directory with per-HARP CSV index files ({harp_id}.csv).",
    )
    parser.add_argument(
        "--aarp-base",
        type=Path,
        default=(DATA_ROOT / "AARPs"),
        help="Root directory of AARP HDF5 files.",
    )
    parser.add_argument(
        "--date-start",
        type=str,
        default="2010-01-01",
        help="Inclusive date-range start (ISO date).",
    )
    parser.add_argument(
        "--date-end",
        type=str,
        default="2024-12-31",
        help="Inclusive date-range end (ISO date).",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val"],
        default=None,
        help="Optional year-agnostic split filter from FlareARDataset.",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        default=None,
        help=(
            "Channel list to load. Defaults to FlareARDataset DEFAULT_CHANNELS "
            f"({DEFAULT_CHANNELS})."
        ),
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=1000,
        help="How many images to use for statistics.",
    )
    parser.add_argument(
        "--sample-mode",
        type=str,
        choices=["first", "random"],
        default="random",
        help="Use first N samples or random N samples.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when --sample-mode random.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="DataLoader batch size.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="DataLoader worker count for parallel loading.",
    )
    parser.add_argument(
        "--no-skip-missing",
        action="store_true",
        help="Do not drop rows whose HDF5 files are missing.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save stats JSON.",
    )
    parser.add_argument(
        "--images-size",
        "-is",
        type=int,
        default=224,
        help="Resize images to this size (default: 224).",
    )
    return parser


def _collate_keep_images(batch):
    """Custom collate that keeps variable-size images in a list."""
    images = [x[0] for x in batch]
    return images


def _select_indices(
    n_total: int,
    n_select: int,
    mode: Literal["first", "random"],
    seed: int,
) -> list[int]:
    if n_select > n_total:
        raise ValueError(f"num-images={n_select} exceeds dataset size {n_total}")
    if mode == "first":
        return list(range(n_select))

    g = torch.Generator()
    g.manual_seed(seed)
    return torch.randperm(n_total, generator=g)[:n_select].tolist()


def main() -> None:
    args = _build_parser().parse_args()
    if args.num_images <= 0:
        raise ValueError("--num-images must be > 0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0")

    channels = args.channels or DEFAULT_CHANNELS
    transform = no_norm_resize_transform(size=args.images_size)

    dataset = FlareARDataset(
        index_dir=args.index_dir,
        aarp_base=args.aarp_base,
        date_range=(args.date_start, args.date_end),
        split=args.split,
        channels=channels,
        transform=transform,
        load_images=True,
        skip_missing=not args.no_skip_missing,
    )

    n_total = len(dataset)
    if n_total == 0:
        raise RuntimeError("Dataset is empty after filtering. Nothing to compute.")

    indices = _select_indices(
        n_total=n_total,
        n_select=args.num_images,
        mode=args.sample_mode,
        seed=args.seed,
    )
    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=_collate_keep_images,
    )

    n_channels = len(channels)
    sum_c = torch.zeros(n_channels, dtype=torch.float64)
    sq_sum_c = torch.zeros(n_channels, dtype=torch.float64)
    count_c = torch.zeros(n_channels, dtype=torch.float64)

    pbar = tqdm(loader, desc="Accumulating channel stats", unit="batch")
    for images in pbar:
        for img in images:
            x = img.to(dtype=torch.float64)
            sum_c += x.sum(dim=(1, 2))
            sq_sum_c += (x * x).sum(dim=(1, 2))
            pixels = x.shape[1] * x.shape[2]
            count_c += pixels

    mean = sum_c / count_c
    var = sq_sum_c / count_c - mean * mean
    var = torch.clamp(var, min=0.0)
    std = torch.sqrt(var)

    results = {
        "n_total_after_filters": n_total,
        "n_images_used": args.num_images,
        "sample_mode": args.sample_mode,
        "seed": args.seed,
        "channels": channels,
        "mean": [float(v) for v in mean.tolist()],
        "std": [float(v) for v in std.tolist()],
    }

    print("\nPer-channel statistics")
    print("----------------------")
    for i, ch in enumerate(channels):
        print(f"{ch:>8s}  mean={results['mean'][i]: .6e}  std={results['std'][i]: .6e}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON: {args.output_json}")


if __name__ == "__main__":
    main()

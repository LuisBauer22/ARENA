"""Inspect batch metadata (timestamps, harp_ids) produced by the training dataloader."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dataloader.flare_ar_dataset import DEFAULT_CHANNELS, SWANFlareDataset
from dataloader.transforms import no_norm_resize_transform
from dataloader.paths import REPO_ROOT
from flare_prediction.train import build_per_ar

DEFAULT_CONFIG = str(REPO_ROOT / "config/flare_per_ar/flare_per_ar.yaml")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Print timestamps and harp_ids for each batch.")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument(
        "--mode",
        choices=["train", "val", "both"],
        default="train",
        help="Which split(s) to iterate over.",
    )
    p.add_argument(
        "--max-batches",
        type=int,
        default=None,
        metavar="N",
        help="Stop after N batches (default: all batches).",
    )
    return p.parse_args()


def build_loader(cfg: dict, mode: str) -> DataLoader:
    data_cfg = cfg["data"]
    train_cfg = cfg.get("training", {})

    aarp_base = data_cfg["aarp_base"]
    index_dir = data_cfg["index_dir"]
    channels = data_cfg.get("channels", DEFAULT_CHANNELS)
    date_range = data_cfg.get("date_range", ["2010-01-01", "2018-12-31"])

    image_format = data_cfg.get("image_format", None)
    if isinstance(image_format, int):
        transform = no_norm_resize_transform(image_format)
    elif image_format is None or image_format == "original":
        transform = None
    else:
        raise NotImplementedError("Only integer image_format (resize) is currently supported")

    is_train = mode == "train"
    ds = SWANFlareDataset(
        index_dir=index_dir,
        aarp_base=aarp_base,
        date_range=tuple(date_range),
        split=data_cfg.get("train_date_range" if is_train else "val_date_range", None),
        channels=channels,
        transform=transform,
        load_images=True,
        channel_normalization=data_cfg.get("channel_normalization", None),
        mode=mode,
        augmentations=train_cfg.get("augmentations", None) if is_train else None,
        undersample_negatives=train_cfg.get("undersample_negatives", False) if is_train else False,
        seed=cfg.get("seed", 42),
        split_per_ar=data_cfg.get("split_per_ar", False),
    )

    sampler = None
    if is_train and train_cfg.get("weighted_sampler", False):
        sampler = WeightedRandomSampler(ds.class_weights, num_samples=len(ds))

    return DataLoader(
        ds,
        batch_size=cfg["training"]["batch_size"],
        sampler=sampler,
        shuffle=(not is_train and sampler is None),
        num_workers=cfg["training"].get("num_workers", 4),
        pin_memory=True,
    ), ds


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(f"Config: {args.config}", flush=True)


    _, train_loader, val_loader = build_per_ar(cfg=cfg, build_model=False)

    # modes = ["train", "val"] if args.mode == "both" else [args.mode]

    for loader in [train_loader, val_loader]:
        #loader, ds = build_loader(cfg, mode)
        #n_pos = int((ds.df["label"] == 1).sum())
        #n_neg = int((ds.df["label"] == 0).sum())
        # print(
        #     f"\n{'='*60}\n"
        #     f"Split: {mode}  |  samples: {len(ds)}  "
        #     f"(pos={n_pos}, neg={n_neg})  |  batches: {len(loader)}\n"
        #     f"{'='*60}"
        # )

        for batch_idx, (images, labels, meta) in enumerate(tqdm(loader, desc="train" if loader == train_loader else "val")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break

            harp_ids = meta["harp_id"]
            timestamps = meta["timestamp"]

            print(f"\nBatch {batch_idx:>4d}  (size={len(labels)}, pos={int(labels.sum())})")
            for i, (hid, ts, lbl) in enumerate(zip(harp_ids, timestamps, labels)):
                print(f"  [{i:>2d}] harp_id={int(hid) if isinstance(hid, torch.Tensor) else hid:<6}  "
                      f"timestamp={ts}  label={int(lbl)}")


if __name__ == "__main__":
    main()

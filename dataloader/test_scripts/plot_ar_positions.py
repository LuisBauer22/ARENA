"""Plot 2-D position histograms of flaring vs. non-flaring ARs.

Reads only HDF5 file *attributes* (no image arrays), so it is much faster
than a full dataset pass.  Parallel workers are used to saturate I/O.

Usage:
    uv run python dataloader/test_scripts/plot_ar_positions.py
    uv run python dataloader/test_scripts/plot_ar_positions.py --config config/flare_per_ar.yaml
    uv run python dataloader/test_scripts/plot_ar_positions.py --workers 16 --save-dir ./ar_positions
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm
from dataloader.paths import REPO_ROOT

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

DEFAULT_CONFIG = str(REPO_ROOT / "config/flare_per_ar/flare_per_ar_tiny_dataset.yaml")


# ---------------------------------------------------------------------------
# Worker (runs in a subprocess — must be a module-level function)
# ---------------------------------------------------------------------------

def _read_attrs(row: tuple[str, int]) -> dict | None:
    """Open one HDF5 file and return positional attrs + label.  No image I/O."""
    abs_path, label = row
    try:
        with h5py.File(abs_path, "r") as f:
            a = f.attrs
            x1 = float(a.get("x1_pad", 0))
            x2 = float(a.get("x2_pad", 0))
            y1 = float(a.get("y1_pad", 0))
            y2 = float(a.get("y2_pad", 0))
        return {
            "x_dim":    x2 - x1,
            "y_dim":    y2 - y1,
            "center_x": (x1 + x2) / 2.0,
            "center_y": (y1 + y2) / 2.0,
            "label":    label,
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _hist2d(ax, x, y, title, bins=80, cmap="Blues"):
    h, xedges, yedges = np.histogram2d(x, y, bins=bins)
    im = ax.pcolormesh(xedges, yedges, h.T, cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel("center_x  (full-disk px)")
    ax.set_ylabel("center_y  (full-disk px)")
    ax.set_aspect("equal")
    plt.colorbar(im, ax=ax, label="count")


def _size_hist2d(ax, x_dim, y_dim, title, bins=60, cmap="Blues"):
    h, xedges, yedges = np.histogram2d(x_dim, y_dim, bins=bins)
    im = ax.pcolormesh(xedges, yedges, h.T, cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel("x_dim  (cutout width, px)")
    ax.set_ylabel("y_dim  (cutout height, px)")
    plt.colorbar(im, ax=ax, label="count")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AR position 2-D histograms.")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--workers", type=int, default=16,
                   help="Number of parallel worker processes.")
    p.add_argument("--save-dir", type=Path, default=Path("./ar_positions"),
                   help="Directory to save output plots.")
    p.add_argument("--mode", choices=["train", "val", "both"], default="both")
    p.add_argument("--bins", type=int, default=80,
                   help="Number of histogram bins along each axis.")
    return p.parse_args()


def collect_metadata(rows: list[tuple[str, int]], workers: int) -> pd.DataFrame:
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_read_attrs, r): r for r in rows}
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc="reading attrs"):
            res = fut.result()
            if res is not None:
                results.append(res)
    return pd.DataFrame(results)


def plot_split(df: pd.DataFrame, split_name: str, bins: int, save_dir: Path):
    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]
    print(f"  {split_name}: {len(pos)} flare, {len(neg)} no-flare")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(
        f"{split_name}  —  AR positions  "
        f"(flare: {len(pos):,} | no-flare: {len(neg):,})",
        fontsize=13, fontweight="bold",
    )

    _hist2d(axes[0, 0], neg["center_x"], neg["center_y"],
            "No-flare — disk position", bins=bins, cmap="Blues")
    _hist2d(axes[0, 1], pos["center_x"], pos["center_y"],
            "Flare — disk position", bins=bins, cmap="Reds")

    _size_hist2d(axes[1, 0], neg["x_dim"], neg["y_dim"],
                 "No-flare — cutout size", bins=bins // 2, cmap="Blues")
    _size_hist2d(axes[1, 1], pos["x_dim"], pos["y_dim"],
                 "Flare — cutout size", bins=bins // 2, cmap="Reds")

    plt.tight_layout()
    out = save_dir / f"ar_positions_{split_name.lower()}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  Saved → {out}")
    plt.close(fig)


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    aarp_base = Path(data_cfg["aarp_base"])
    index_dir = Path(data_cfg["index_dir"])
    date_range = data_cfg.get("date_range", ["2010-01-01", "2018-12-31"])
    start_dt = pd.to_datetime(date_range[0])
    end_dt   = pd.to_datetime(date_range[1])

    args.save_dir.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val"] if args.mode == "both" else [args.mode]

    for mode in splits:
        csv_path = index_dir / f"{mode}_by_date_direct.csv"
        if not csv_path.exists():
            print(f"CSV not found: {csv_path}, skipping.")
            continue

        df_idx = pd.read_csv(csv_path)
        df_idx["timestamp"] = pd.to_datetime(df_idx["timestamp"], errors="coerce")
        df_idx = df_idx.dropna(subset=["timestamp"])
        df_idx = df_idx[(df_idx["timestamp"] >= start_dt) & (df_idx["timestamp"] <= end_dt)]
        df_idx["label"] = pd.to_numeric(df_idx["label"], errors="coerce").astype(int)
        df_idx["filepath"] = df_idx["filepath"].astype(str).str.strip()

        rows = [
            (str(aarp_base / row["filepath"]), int(row["label"]))
            for _, row in df_idx.iterrows()
        ]

        print(f"\n[{mode}] collecting metadata for {len(rows):,} samples "
              f"with {args.workers} workers …")
        meta_df = collect_metadata(rows, workers=args.workers)
        plot_split(meta_df, mode.capitalize(), bins=args.bins, save_dir=args.save_dir)


if __name__ == "__main__":
    main()

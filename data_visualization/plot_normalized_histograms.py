"""
Plot normalized per-channel histograms by reading pre-computed checkpoints.

HMI channels (hmi_m, hmi_bx, hmi_by, hmi_bz):
  - Loaded from the raw (non-log1p) checkpoint.
  - Values clamped to [-300, 300] then linearly rescaled to [-1, 1].

AIA channels (aia131, aia171, aia304):
  - Loaded from the log1p checkpoint.
  - Standardized to zero mean / unit std using per-channel stats from CSV.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).parent / "pixel_histograms"

HMI_CHANNELS = ["hmi_m", "hmi_bx", "hmi_by", "hmi_bz"]
AIA_CHANNELS = ["aia131", "aia171", "aia304"]
ALL_CHANNELS = HMI_CHANNELS + AIA_CHANNELS  # order matches checkpoint axis-0


READ_CHUNK = 1_000_000  # float64 elements per read (~8 MB)


def _load_checkpoint(path: Path) -> dict:
    """Load per-channel histogram counts from a pixel_histograms.py checkpoint.

    The checkpoint is a small metadata .npz (bin_edges, n_processed, committed
    byte counts) next to raw float64 `<stem>_ch{c}.bin` pixel files. Counts are
    rebuilt by streaming through the .bin files and cached in
    `<stem>_counts.npz`, so later calls are instant. Old-format checkpoints that
    already contain `counts` are read directly.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            "Create it first with pixel_histograms.py (same --num-images and "
            "--log-value-rescale as in the filename), without --no-checkpoint."
        )
    d = np.load(path)
    n_processed = int(d["n_processed"][0])
    bin_edges = d["bin_edges"]
    if "counts" in d.files:
        return {"counts": d["counts"], "bin_edges": bin_edges, "n_processed": n_processed}

    cache = path.with_name(path.stem + "_counts.npz")
    if cache.exists():
        c = np.load(cache)
        if int(c["n_processed"][0]) == n_processed:
            return {"counts": c["counts"], "bin_edges": bin_edges, "n_processed": n_processed}

    n_channels = int(d["n_channels"][0])
    counts = np.zeros((n_channels, len(bin_edges[0]) - 1), dtype=np.int64)
    for c in range(n_channels):
        pixel_file = path.with_name(f"{path.stem}_ch{c}.bin")
        remaining = int(d[f"ch_{c}_bytes"][0])  # only committed bytes are valid
        print(f"Histogramming {pixel_file.name} ({remaining / 1e9:.1f} GB)...", flush=True)
        with open(pixel_file, "rb") as f:
            while remaining > 0:
                raw = f.read(min(READ_CHUNK * 8, remaining))
                if not raw:
                    break
                remaining -= len(raw)
                counts[c] += np.histogram(np.frombuffer(raw, dtype=np.float64), bins=bin_edges[c])[0]
    np.savez(cache, counts=counts, n_processed=np.array([n_processed]))
    return {"counts": counts, "bin_edges": bin_edges, "n_processed": n_processed}


def _load_csv_stats(path: Path) -> dict[str, dict]:
    """Returns {channel_name: {mean, std, range_lo, range_hi}} from CSV."""
    stats = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            stats[row["channel"]] = {
                "mean": float(row["mean"]),
                "std": float(row["std"]),
                "range_lo": float(row["range_lo"]),
                "range_hi": float(row["range_hi"]),
            }
    return stats


def _apply_dead_zone(
    counts: np.ndarray,
    bin_edges: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """
    Zero out histogram counts for pixels with |value| < threshold.

    For bins fully inside (-threshold, threshold) the count is set to zero.
    For bins that straddle a boundary the count is reduced proportionally to
    the fraction of the bin width that lies outside the dead zone.
    """
    lo = bin_edges[:-1]
    hi = bin_edges[1:]
    widths = hi - lo

    # Overlap of each bin with the dead-zone interval (-threshold, threshold)
    overlap = np.maximum(0.0, np.minimum(hi, threshold) - np.maximum(lo, -threshold))
    keep_fraction = np.where(widths > 0, 1.0 - overlap / widths, 0.0)
    return counts.astype(np.float64) * keep_fraction


def _clamp_rescale_histogram(
    counts: np.ndarray,
    bin_edges: np.ndarray,
    clamp_lo: float,
    clamp_hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Transform a histogram by clamping bin edges to [clamp_lo, clamp_hi] and
    rescaling to [-1, 1].  Counts for bins that fall entirely outside the clamp
    range are merged into the first/last surviving bin.
    """
    edges_clamp = np.clip(bin_edges, clamp_lo, clamp_hi)
    scale = clamp_hi - clamp_lo
    edges_norm = (edges_clamp - clamp_lo) / scale * 2.0 - 1.0  # [-1, 1]

    # Merge zero-width bins (outside clamp) into their boundary neighbor.
    bin_widths = np.diff(edges_norm)
    new_counts = counts.copy().astype(np.float64)

    # Bins collapsed at the left boundary: merge into first non-zero-width bin
    first_valid = np.argmax(bin_widths > 0)
    if first_valid > 0:
        new_counts[first_valid] += new_counts[:first_valid].sum()
        new_counts[:first_valid] = 0

    # Bins collapsed at the right boundary: merge into last non-zero-width bin
    last_valid = len(bin_widths) - 1 - np.argmax(bin_widths[::-1] > 0)
    if last_valid < len(bin_widths) - 1:
        new_counts[last_valid] += new_counts[last_valid + 1 :].sum()
        new_counts[last_valid + 1 :] = 0

    return new_counts, edges_norm


def _standardize_histogram(
    counts: np.ndarray,
    bin_edges: np.ndarray,
    mean: float,
    std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift and scale bin edges by (x - mean) / std. Counts are unchanged."""
    edges_std = (bin_edges - mean) / std
    return counts.copy().astype(np.float64), edges_std


def _plot_transformed_channel(
    ax: plt.Axes,
    counts: np.ndarray,
    bin_edges: np.ndarray,
    title: str,
    xlabel: str,
    log_y: bool,
) -> None:
    widths = np.diff(bin_edges)
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    mask = widths > 0
    ax.bar(
        centers[mask],
        counts[mask],
        width=widths[mask],
        color="steelblue",
        alpha=0.85,
        edgecolor="none",
    )
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("Count", fontsize=8)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    if log_y:
        ax.set_yscale("log")


def plot_normalized_histograms(
    hmi_checkpoint: Path,
    aia_checkpoint: Path,
    stats_csv: Path,
    clamp: float = 300.0,
    hmi_dead_zone: float | None = None,
    log_y: bool = False,
    save_path: Path | None = None,
) -> plt.Figure:
    hmi_data = _load_checkpoint(hmi_checkpoint)
    aia_data = _load_checkpoint(aia_checkpoint)
    csv_stats = _load_csv_stats(stats_csv)

    n_images = hmi_data["n_processed"]
    C = len(ALL_CHANNELS)
    ncols = min(4, C)
    nrows = (C + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3 + 0.5))
    axes = np.array(axes).reshape(nrows, ncols)

    for i, ch in enumerate(ALL_CHANNELS):
        ax = axes[i // ncols, i % ncols]

        if ch in HMI_CHANNELS:
            ch_idx = ALL_CHANNELS.index(ch)
            counts = hmi_data["counts"][ch_idx]
            edges = hmi_data["bin_edges"][ch_idx]
            if hmi_dead_zone is not None:
                counts = _apply_dead_zone(counts, edges, hmi_dead_zone)
            t_counts, t_edges = _clamp_rescale_histogram(counts, edges, -clamp, clamp)
            xlabel = f"clamp(±{clamp:.0f}) → [-1, 1]"
            if hmi_dead_zone is not None:
                xlabel += f"  |x|<{hmi_dead_zone:.0f} excluded"
        else:
            ch_idx = ALL_CHANNELS.index(ch)
            counts = aia_data["counts"][ch_idx]
            edges = aia_data["bin_edges"][ch_idx]
            s = csv_stats[ch]
            t_counts, t_edges = _standardize_histogram(
                counts, edges, s["mean"], s["std"]
            )
            xlabel = f"(log1p − μ) / σ   μ={s['mean']:.3g} σ={s['std']:.3g}"

        _plot_transformed_channel(
            ax, t_counts, t_edges, title=ch, xlabel=xlabel, log_y=log_y
        )

    for i in range(C, nrows * ncols):
        axes[i // ncols, i % ncols].set_visible(False)

    title = f"Normalized per-channel histograms  ({n_images:,} images)"
    if log_y:
        title += "  [log y]"
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()

    if save_path is not None:
        stem = save_path.stem + f"_{n_images}_images"
        if hmi_dead_zone is not None:
            stem += f"_dead_zone_{hmi_dead_zone:.0f}"
        if log_y:
            stem += "_log_y"
        out = save_path.parent / f"{stem}.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved to {out}", flush=True)
    else:
        plt.show()

    return fig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-dir",
        type=Path,
        default=BASE_DIR,
        help="pixel_histograms output directory (containing checkpoints/ and stats/). "
        "Checkpoint, stats and output paths default to locations inside it.",
    )
    p.add_argument(
        "--num-images",
        type=int,
        default=500_000,
        help="--num-images value of the pixel_histograms.py runs (part of the checkpoint filename).",
    )
    p.add_argument(
        "--hmi-checkpoint",
        type=Path,
        default=None,
        help="Default: <base-dir>/checkpoints/histogram_checkpoint_<num-images>_images.npz",
    )
    p.add_argument(
        "--aia-checkpoint",
        type=Path,
        default=None,
        help="Default: <base-dir>/checkpoints/histogram_checkpoint_log1p_values_<num-images>_images.npz",
    )
    p.add_argument(
        "--stats-csv",
        type=Path,
        default=None,
        help="Default: <base-dir>/stats/hist_<num-images>_images_log1p_values.png_stats.csv",
    )
    p.add_argument(
        "--clamp",
        type=float,
        default=300.0,
        help="Clamp HMI raw values to ±clamp before rescaling to [-1, 1].",
    )
    p.add_argument(
        "--hmi-dead-zone",
        type=float,
        default=None,
        metavar="THRESHOLD",
        help="Ignore HMI pixels with |value| < THRESHOLD (set their histogram counts to zero).",
    )
    p.add_argument(
        "--save-path",
        type=Path,
        default=None,
        help="Base output path; suffixes are appended automatically. Default: <base-dir>/hist_normalized.png",
    )
    p.add_argument("--log-y", action="store_true", help="Log scale on y-axis.")
    args = p.parse_args()
    ckpt_dir = args.base_dir / "checkpoints"
    n = args.num_images
    if args.hmi_checkpoint is None:
        args.hmi_checkpoint = ckpt_dir / f"histogram_checkpoint_{n}_images.npz"
    if args.aia_checkpoint is None:
        args.aia_checkpoint = ckpt_dir / f"histogram_checkpoint_log1p_values_{n}_images.npz"
    if args.stats_csv is None:
        args.stats_csv = args.base_dir / "stats" / f"hist_{n}_images_log1p_values.png_stats.csv"
    if args.save_path is None:
        args.save_path = args.base_dir / "hist_normalized.png"
    return args


if __name__ == "__main__":
    args = parse_args()
    for log_y in (False, True):
        plot_normalized_histograms(
            hmi_checkpoint=args.hmi_checkpoint,
            aia_checkpoint=args.aia_checkpoint,
            stats_csv=args.stats_csv,
            clamp=args.clamp,
            hmi_dead_zone=args.hmi_dead_zone,
            log_y=log_y,
            save_path=args.save_path,
        )

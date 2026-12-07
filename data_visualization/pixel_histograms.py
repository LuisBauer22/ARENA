import argparse
import csv
from typing import Optional

import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, Subset
import random

# import torchvision.transforms as T
from dataloader.flare_ar_dataset import FlareARDataset
from pathlib import Path
import os

REPO_ROOT = Path(__file__).resolve().parent.parent


def _image_only_collate(batch):
    """Extract only the image tensor from each sample, discarding labels/meta."""
    if isinstance(batch[0], (list, tuple)):
        images = [item[0] for item in batch]
    else:
        images = list(batch)
    try:
        return torch.stack(images)
    except RuntimeError as e:
        raise RuntimeError(
            "Images have different spatial sizes — apply a resize transform to the dataset. "
            f"Original error: {e}"
        ) from e


def _variable_size_collate(batch):
    """Like _image_only_collate but returns a list instead of stacking.

    Use this when images have different spatial sizes so torch.stack would fail.
    Each element in the returned list is a (C, H, W) tensor.
    """
    if isinstance(batch[0], (list, tuple)):
        return [item[0] for item in batch]
    return list(batch)


def plot_per_channel_histogram(
    dataset: Dataset,
    num_images: int,
    channel_names: Optional[list[str]] = None,
    num_workers: int = 4,
    bins: int = 256,
    figsize: Optional[tuple[int, int]] = None,
    save_path: Optional[str] = None,
    histogram_y_log_scale: bool = False,
    value_transform_label: Optional[str] = None,
) -> plt.Figure:
    """
    Plot per-channel pixel value histograms for the first `num_images` images.

    Uses a DataLoader internally for parallel I/O via `num_workers`. Images must
    share the same spatial size (apply a resize transform to the dataset if needed).

    Args:
        dataset:      PyTorch Dataset; __getitem__ returns an image (C, H, W) tensor
                      or a tuple/list whose first element is such a tensor.
        num_images:   Number of images to include.
        channel_names: Optional channel labels for subplot titles.
        num_workers:  Worker processes for parallel data loading.
        bins:         Number of histogram bins.
        figsize:      Figure (width, height). Auto-sized if None.
        save_path:    Save figure to this path instead of displaying if provided.
        histogram_y_log_scale:    Use log scale on the y-axis.
        value_transform_label:    Label for the value transform applied to pixel values.


    Returns:
        The matplotlib Figure.
    """
    loader = DataLoader(
        dataset,
        batch_size=min(32, num_images),
        num_workers=num_workers,
        shuffle=False,
        pin_memory=False,
        collate_fn=_image_only_collate,
    )

    all_pixels: list[list[np.ndarray]] | None = None
    collected = 0

    for images in loader:
        if images.ndim != 4:
            continue
        B, C, H, W = images.shape

        if all_pixels is None:
            all_pixels = [[] for _ in range(C)]

        images = images[: num_images - collected]
        B = images.shape[0]

        for c in range(C):
            ch_pixels = images[:, c].reshape(-1).numpy()
            all_pixels[c].append(ch_pixels[np.isfinite(ch_pixels)])

        collected += B
        if collected >= num_images:
            break

    if all_pixels is None or collected == 0:
        raise RuntimeError("No images were loaded — check the dataset and index files.")

    all_pixels_cat = [np.concatenate(ch) for ch in all_pixels]
    C = len(all_pixels_cat)

    if channel_names is None:
        channel_names = [f"Channel {i}" for i in range(C)]

    ncols = min(4, C)
    nrows = (C + ncols - 1) // ncols
    if figsize is None:
        figsize = (ncols * 4, nrows * 3 + 0.5)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).reshape(nrows, ncols)

    for i, (pixels, name) in enumerate(zip(all_pixels_cat, channel_names)):
        ax = axes[i // ncols, i % ncols]
        p1, p99 = np.percentile(pixels, [1, 99])
        ax.hist(
            pixels,
            bins=bins,
            range=(p1, p99),
            color="steelblue",
            alpha=0.85,
            edgecolor="none",
        )
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Pixel value", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.grid(True, alpha=0.3, linewidth=0.5)
        if histogram_y_log_scale:
            ax.set_yscale("log")
        stats = (
            f"n={len(pixels):,}\n"
            f"μ={pixels.mean():.3g}  σ={pixels.std():.3g}\n"
            f"range [{pixels.min():.3g}, {pixels.max():.3g}]"
        )
        ax.text(
            0.97,
            0.95,
            stats,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75),
        )

    for i in range(C, nrows * ncols):
        axes[i // ncols, i % ncols].set_visible(False)

    fig_title = "Per-channel pixel histograms   "

    if value_transform_label:
        fig_title += f" [{value_transform_label} values]"
    fig_title += f" ({collected:,} images)"
    if histogram_y_log_scale:
        fig_title += "[log y-scale]"
    fig.suptitle(fig_title, fontsize=12)
    plt.tight_layout()
    save_path_dir = Path(save_path).parent if save_path else None
    save_path_filename = Path(save_path).name if save_path else None
    name_stem = (
        save_path_filename.rsplit(".", 1)[0] if save_path_filename else "histogram"
    )
    if histogram_y_log_scale:
        name_stem += "_log_y_scale"
    name_stem += f"_{collected}_images"
    save_path_final = save_path_dir / f"{name_stem}.png" if save_path_dir else None
    if save_path:
        plt.savefig(save_path_final, dpi=150, bbox_inches="tight")
        print(f"Saved histogram to {save_path_final}", flush=True)
    else:
        plt.show()

    return fig


def plot_precomputed_histograms(
    hist_data: dict,
    channel_names: Optional[list[str]] = None,
    figsize: Optional[tuple[int, int]] = None,
    save_path: Optional[str] = None,
    log_scale_y_axis_histogram: bool = False,
    value_transform_label: Optional[str] = None,
) -> plt.Figure:
    """
    Plot per-channel histograms from pre-computed counts and bin edges.

    Intended for use with `compute_channel_histograms` from dataloader.normalization,
    which handles variable-size images and large datasets without RAM issues.

    Args:
        hist_data:            dict with keys 'counts' (C, bins), 'bin_edges' (C, bins+1),
                              'mean' (C,), 'std' (C,), 'n_images'.
        channel_names:        Optional channel labels.
        figsize:              Figure (width, height). Auto-sized if None.
        save_path:            Save figure here instead of displaying. Suffix flags are
                              appended automatically (log_scale, image count).
        log_scale_y_axis_histogram: Log scale on y-axis.
        value_transform_label: If set, shown in the stats box to clarify that mean/std
                              are computed in the transformed space (e.g. "log1p").

    Returns:
        The matplotlib Figure.
    """
    counts = hist_data["counts"]  # (C, bins)
    bin_edges = hist_data["bin_edges"]  # (C, bins+1)
    mean = hist_data["mean"]
    std = hist_data["std"]
    n_images = hist_data["n_images"]
    C = counts.shape[0]

    if channel_names is None:
        channel_names = [f"Channel {i}" for i in range(C)]

    ncols = min(4, C)
    nrows = (C + ncols - 1) // ncols
    if figsize is None:
        figsize = (ncols * 4, nrows * 3 + 0.5)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).reshape(nrows, ncols)

    # Pre-compute per-group y-axis max so all channels in a group share the same scale.
    def _channel_group(name: str) -> str:
        if name.startswith("hmi"):
            return "hmi"
        if name.startswith("aia"):
            return "aia"
        return name

    group_ymax: dict[str, float] = {}
    for i, name in enumerate(channel_names[:C]):
        g = _channel_group(name)
        group_ymax[g] = max(group_ymax.get(g, 0.0), float(counts[i].max()))

    for i, name in enumerate(channel_names[:C]):
        ax = axes[i // ncols, i % ncols]
        edges = bin_edges[i]
        widths = np.diff(edges)
        centers = (edges[:-1] + edges[1:]) / 2
        ax.bar(
            centers,
            counts[i],
            width=widths,
            color="steelblue",
            alpha=0.85,
            edgecolor="none",
        )
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Pixel value", fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.set_xlim(edges[0], edges[-1])
        if log_scale_y_axis_histogram:
            ax.set_yscale("log")
            ax.set_ylim(0.5, group_ymax[_channel_group(name)] * 3)
        else:
            ax.set_ylim(0, group_ymax[_channel_group(name)] * 1.05)

        transform_note = f"[{value_transform_label}]\n" if value_transform_label else ""
        stats = (
            f"{transform_note}"
            f"μ={mean[i]:.3g}  σ={std[i]:.3g}\n"
            f"range [{edges[0]:.3g}, {edges[-1]:.3g}]"
        )
        ax.text(
            0.97,
            0.95,
            stats,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.75),
        )

    for i in range(C, nrows * ncols):
        axes[i // ncols, i % ncols].set_visible(False)

    fig.suptitle(f"Per-channel pixel histograms  ({n_images:,} images)", fontsize=12)
    plt.tight_layout()

    if save_path:
        save_path_dir = Path(save_path).parent
        stem = Path(save_path).stem
        stem += f"_{n_images}_images"
        if log_scale_y_axis_histogram:
            stem += "_log_y_scale"
        out = save_path_dir / f"{stem}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved histogram to {out}", flush=True)
    else:
        plt.show()

    return fig


def apply_dead_zone_to_hist_data(
    hist_data: dict,
    channel_names: list[str],
    dead_zone: dict,
) -> dict:
    """Zero out histogram bins within the dead zone range and recompute mean/std.

    This is a pure post-processing step — it never touches the checkpoint.

    Args:
        hist_data:     Output dict from compute_channel_histograms.
        channel_names: List of channel name strings matching hist_data order.
        dead_zone:     Dict with keys "los" (threshold for hmi_m / hmi_bz) and/or
                       "transverse" (threshold for hmi_bx / hmi_by). Channels not
                       matching either key are left unchanged.

    Returns:
        A new hist_data dict with zeroed bins and recomputed mean/std.
        The original dict is not modified.
    """
    counts = hist_data["counts"].copy()
    bin_edges = hist_data["bin_edges"]
    new_mean = hist_data["mean"].copy()
    new_std = hist_data["std"].copy()

    los_threshold = dead_zone.get("los")
    transverse_threshold = dead_zone.get("transverse")

    for i, ch in enumerate(channel_names):
        if ch in ("hmi_m", "hmi_bz"):
            threshold = los_threshold
        elif ch in ("hmi_bx", "hmi_by"):
            threshold = transverse_threshold
        else:
            threshold = None
        if threshold is None:
            continue

        edges = bin_edges[i]
        centers = (edges[:-1] + edges[1:]) / 2
        counts[i][np.abs(centers) < threshold] = 0

        total = counts[i].sum()
        if total > 0:
            new_mean[i] = (centers * counts[i]).sum() / total
            new_std[i] = np.sqrt(
                np.maximum(
                    (centers**2 * counts[i]).sum() / total - new_mean[i] ** 2, 0.0
                )
            )

    return {**hist_data, "counts": counts, "mean": new_mean, "std": new_std}


def apply_additive_noise_standardization_to_histogram(
    hist_data: dict,
    channel_names: list[str],
    noise_los: float = 10.0,
    noise_transverse: float = 100.0,
) -> dict:
    """Standardize histogram x-axis assuming detector noise adds in quadrature with the
    distribution spread.

    For each HMI channel the effective std is:
        sigma_eff = sqrt(sigma_noise^2 + sigma_distr^2)
    where sigma_distr and the channel mean are loaded from CHANNEL_MEANS / CHANNEL_STDS
    in dataloader.normalization.  The bin edges are then shifted and scaled:
        edge_standardized = (edge - mean) / sigma_eff

    AIA channels and any channel absent from CHANNEL_MEANS are left unchanged.
    Counts are unchanged — only the x-axis is rescaled.  Mean and std in the
    returned dict reflect the standardized space.

    Args:
        hist_data:       Output dict from compute_channel_histograms.
        channel_names:   Channel name list matching hist_data order.
        noise_los:       Detector noise sigma for LOS channels (hmi_m, hmi_bz).
        noise_transverse: Detector noise sigma for transverse channels (hmi_bx, hmi_by).

    Returns:
        New hist_data dict with transformed bin_edges, mean, and std.
    """
    from dataloader.normalization import CHANNEL_MEANS, CHANNEL_STDS

    bin_edges = hist_data["bin_edges"].copy()
    new_mean = hist_data["mean"].copy()
    new_std = hist_data["std"].copy()

    for i, ch in enumerate(channel_names):
        if ch not in CHANNEL_MEANS:
            continue

        if ch in ("hmi_m", "hmi_bz"):
            sigma_noise = noise_los
        elif ch in ("hmi_bx", "hmi_by"):
            sigma_noise = noise_transverse
        else:
            sigma_noise = 0.0

        sigma_distr = float(CHANNEL_STDS[ch])
        sigma_eff = np.sqrt(sigma_noise**2 + sigma_distr**2)
        ch_mean = float(CHANNEL_MEANS[ch])

        bin_edges[i] = (bin_edges[i] - ch_mean) / sigma_eff
        new_mean[i] = (hist_data["mean"][i] - ch_mean) / sigma_eff
        new_std[i] = hist_data["std"][i] / sigma_eff

        print(
            f"  {ch}: mean={ch_mean}, sigma_distr={sigma_distr:.4g}, "
            f"sigma_noise={sigma_noise}, sigma_eff={sigma_eff:.4g}",
            flush=True,
        )

    return {**hist_data, "bin_edges": bin_edges, "mean": new_mean, "std": new_std}


def compute_channel_histograms(
    dataset: Dataset,
    num_images: int = 500_000,
    bins: int = 1000,
    num_workers: int = 4,
    save_dir: Optional[str] = None,
    checkpoint_every: int = 5000,
    stem_tag: Optional[str] = None,
    range_sample_size: int = 2000,
    range_percentiles: tuple[float, float] = (0.01, 99.99),
    pixels_per_image_for_range: int = 200,
    normalization_factor: Optional[float] = None,
    log_value_rescale: str | None = None,
) -> dict:
    """
    Compute per-channel histograms over up to `num_images` images.

    Memory is O(bins × C) regardless of image count or image size — no pixel
    buffer is kept. Works with variable-size images.

    Two-step process:
      1. Estimate per-channel bin ranges from random pixel samples drawn from
         `range_sample_size` images (cheap: only ~200 pixels/image stored).
      2. Stream all images one at a time, accumulating only bin counts and
         running sum/sum-of-squares for mean/std.

    Checkpointing: if `checkpoint_path` is given, progress is saved every
    `checkpoint_every` images as a `.npz` file. If the file already exists
    the computation resumes from where it left off (dataset order must be
    stable across runs, i.e. shuffle=False).

    Dead-zone filtering is NOT done here — use apply_dead_zone_to_hist_data()
    as a post-processing step so it never affects the checkpoint.

    Args:
        dataset:                  PyTorch Dataset (variable or fixed size images).
        num_images:               Maximum number of images to process.
        bins:                     Number of histogram bins per channel.
        num_workers:              DataLoader worker processes for parallel I/O.
        checkpoint_every:         Save checkpoint every N images.
        range_sample_size:        Images used to estimate bin ranges in step 1.
        range_percentiles:        (lo, hi) percentiles that define bin edges.
        pixels_per_image_for_range: Random pixels sampled per image in step 1.
        log_value_rescale:        If "log" or "log1p", apply signum-log transform to pixel values before histogramming.
        normalization_factor:     If set, pixel values are multiplied by this factor before histogramming. Applied before log_value_rescale if both are set.

    Returns:
        dict with keys:
          counts    – (C, bins) int64 bin counts
          bin_edges – (C, bins+1) float64 bin edges
          mean      – (C,) float64 per-channel mean
          std       – (C,) float64 per-channel std
          n_images  – number of images processed
    """
    rng = np.random.default_rng(0)
    loader_kwargs = dict(
        batch_size=1,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=False,
        collate_fn=_variable_size_collate,
    )

    # ── Checkpoint path ───────────────────────────────────────────────────────
    # A single small .npz holds everything: bin_edges, counts, running sums, n_processed.
    # No pixel values are stored, so size is O(C × bins) regardless of the image count.
    checkpoint_stem = "histogram_checkpoint"
    if log_value_rescale in ("log", "log1p"):
        checkpoint_stem += f"_{log_value_rescale}_values"
    if normalization_factor is not None:
        checkpoint_stem += f"_norm_{normalization_factor}"
    if stem_tag:
        checkpoint_stem += f"_{stem_tag}"
    checkpoint_stem += f"_{num_images}_images"

    if save_dir:
        ckpt_dir = os.path.join(save_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        meta_path = os.path.join(ckpt_dir, checkpoint_stem + ".npz")
    else:
        meta_path = None
    print(f"Checkpoint: {meta_path}", flush=True)

    # ── Step 0: resume from checkpoint ───────────────────────────────────────
    start_idx = 0
    bin_edges = None
    counts = ch_sum = ch_sum_sq = n_pix = None

    if meta_path and os.path.exists(meta_path):
        print(f"Loading checkpoint from {meta_path}...", flush=True)
        state = np.load(meta_path, allow_pickle=False)
        bin_edges = state["bin_edges"]
        counts = state["counts"].astype(np.int64)
        ch_sum = state["ch_sum"]
        ch_sum_sq = state["ch_sum_sq"]
        n_pix = state["n_pix"]
        start_idx = int(state["n_processed"][0])
        print(f"Resuming: {start_idx} images already done.", flush=True)

    # ── Step 1: estimate bin ranges from a random subsample ──────────────────
    if bin_edges is None:
        sample_size = min(range_sample_size, len(dataset))
        sample_idx = rng.choice(len(dataset), sample_size, replace=False)
        print(f"Estimating channel ranges from {sample_size} images...", flush=True)

        range_loader = DataLoader(Subset(dataset, sample_idx.tolist()), **loader_kwargs)
        per_channel_samples: list[list[float]] | None = None

        for batch in range_loader:
            img = batch[0]  # (C, H, W)
            C_r, H, W = img.shape
            if per_channel_samples is None:
                per_channel_samples = [[] for _ in range(C_r)]
            flat = img.reshape(C_r, -1)
            n_px = flat.shape[1]
            idx = rng.choice(n_px, min(pixels_per_image_for_range, n_px), replace=False)
            for c in range(C_r):
                vals = flat[c, idx].numpy().astype(np.float64)
                if normalization_factor is not None:
                    vals = vals * normalization_factor
                if log_value_rescale == "log":
                    vals = np.sign(vals) * np.log(np.abs(vals) + 1e-4)
                elif log_value_rescale == "log1p":
                    vals = np.sign(vals) * np.log1p(np.abs(vals))
                per_channel_samples[c].extend(vals[np.isfinite(vals)].tolist())

        C = len(per_channel_samples)
        bin_edges = np.zeros((C, bins + 1), dtype=np.float64)
        for c in range(C):
            lo = np.percentile(per_channel_samples[c], range_percentiles[0])
            hi = np.percentile(per_channel_samples[c], range_percentiles[1])
            if lo == hi:
                lo -= 1.0
                hi += 1.0
            bin_edges[c] = np.linspace(lo, hi, bins + 1)
        del per_channel_samples
        print("Range estimation done.", flush=True)

    C = bin_edges.shape[0]
    if counts is None:
        counts = np.zeros((C, bin_edges.shape[1] - 1), dtype=np.int64)
        ch_sum = np.zeros(C, dtype=np.float64)
        ch_sum_sq = np.zeros(C, dtype=np.float64)
        n_pix = np.zeros(C, dtype=np.float64)

    # ── Step 2: stream images, accumulate counts and sums ─────────────────────
    # Memory usage: O(pixels in one image + C × bins).
    remaining = (
        dataset if start_idx == 0
        else Subset(dataset, list(range(start_idx, len(dataset))))
    )
    main_loader = DataLoader(remaining, **loader_kwargs)
    n_processed = start_idx

    def _save_checkpoint() -> None:
        """Write atomically so a crash mid-write never corrupts the checkpoint."""
        tmp = meta_path + ".tmp.npz"
        np.savez(
            tmp,
            bin_edges=bin_edges,
            counts=counts,
            ch_sum=ch_sum,
            ch_sum_sq=ch_sum_sq,
            n_pix=n_pix,
            n_processed=np.array([n_processed]),
        )
        os.replace(tmp, meta_path)

    for batch in main_loader:
        if n_processed >= num_images:
            break
        img = batch[0]  # (C, H, W)
        for c in range(C):
            ch = img[c].numpy().ravel().astype(np.float64)
            ch = ch[np.isfinite(ch)]
            if normalization_factor is not None:
                ch = ch * normalization_factor
            if log_value_rescale == "log":
                ch = np.sign(ch) * np.log(np.abs(ch) + 1e-4)
            elif log_value_rescale == "log1p":
                ch = np.sign(ch) * np.log1p(np.abs(ch))
            counts[c] += np.histogram(ch, bins=bin_edges[c])[0]
            ch_sum[c] += ch.sum()
            ch_sum_sq[c] += (ch ** 2).sum()
            n_pix[c] += len(ch)

        n_processed += 1

        if meta_path and n_processed % checkpoint_every == 0:
            _save_checkpoint()
            print(f"  checkpoint @ {n_processed} images", flush=True)

        if n_processed >= num_images:
            break

    if meta_path:
        _save_checkpoint()

    safe_n = np.where(n_pix > 0, n_pix, 1.0)
    mean = ch_sum / safe_n
    var = ch_sum_sq / safe_n - mean ** 2
    std = np.sqrt(np.maximum(var, 0.0))

    print(f"Histograms done: {n_processed} images processed.", flush=True)
    return {
        "counts": counts,
        "bin_edges": bin_edges,
        "mean": mean,
        "std": std,
        "n_images": n_processed,
    }


def print_top_buckets(
    hist_data: dict,
    channel_names: list[str],
    n_peaks: int = 3,
    min_distance: int = 100,
) -> None:
    """Print the bins with the highest counts for each channel.

    Peaks must be separated by at least `min_distance` bins so nearby bins of
    the same mode are not all reported.

    Args:
        hist_data:     Output dict from compute_channel_histograms (or post-processed).
        channel_names: Channel name list matching hist_data order.
        n_peaks:       Number of peaks to report per channel.
        min_distance:  Minimum bin-index separation between two reported peaks.
    """
    counts = hist_data["counts"]
    bin_edges = hist_data["bin_edges"]

    print("\n── Top histogram buckets per channel ──", flush=True)
    for i, ch in enumerate(channel_names):
        ch_counts = counts[i].copy()
        edges = bin_edges[i]
        centers = (edges[:-1] + edges[1:]) / 2

        peaks = []
        remaining = ch_counts.copy()
        while len(peaks) < n_peaks and remaining.max() > 0:
            idx = int(np.argmax(remaining))
            peaks.append((idx, centers[idx], int(ch_counts[idx])))
            # Suppress the neighbourhood around the found peak
            lo = max(0, idx - min_distance)
            hi = min(len(remaining), idx + min_distance + 1)
            remaining[lo:hi] = 0

        parts = "  |  ".join(
            f"bin {idx:4d}  center={center:.4g}  count={count:,}"
            for idx, center, count in peaks
        )
        print(f"  {ch:<14s}: {parts}", flush=True)
    print(flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot per-channel pixel histograms.")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "config/flare_per_ar/flare_per_ar.yaml"),#str(REPO_ROOT / "config/flare_per_ar/flare_per_ar.yaml"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-images",
        type=int,
        default=500_000,
        help="Maximum number of images to include in the histogram.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=os.cpu_count(),
        help="DataLoader worker processes for parallel loading.",
    )
    parser.add_argument("--bins", type=int, default=1000)
    parser.add_argument(
        "--log-value-rescale",
        type=str,
        default=None,
        choices=["log", "log1p"],
        help="Apply signum-log or signum-log1p to pixel values before histogramming.",
    )
    parser.add_argument(
        "--lin-scale-factor",
        type=float,
        default=None,
        help="Multiply pixel values by this factor before histogramming. Applied before --log-value-rescale if both are set.",
    )

    parser.add_argument(
        "--save-path",
        type=str,
        default=str(REPO_ROOT / "data_visualization/pixel_histograms/hist.png"),
        help="Base path for saved figures. Suffix flags are appended automatically.",
    )
    parser.add_argument("--mode", type=str, default="train", choices=["train", "val"])
    parser.add_argument(
        "--date-range",
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help="Override data.date_range from the config, e.g. --date-range 2010-01-01 2024-12-31. "
        "Included in the output names so runs over different ranges never share a checkpoint.",
    )
    parser.add_argument(
        "--random-sample",
        action="store_true",
        help="Process a random subset of --num-images samples (drawn with --seed) instead of "
        "the first --num-images samples in dataset order (which are the earliest, 2010).",
    )
    parser.add_argument(
        "--channel-normalization",
        type=str,
        default=None,
        help="Normalization applied by the dataset before histogramming, e.g. "
        "clamp_hmi_log1p_z_norm_EUV (HMI: clamp +-300 -> [-1, 1]; AIA: log1p, then z-norm "
        "with CHANNEL_LOG1P_MEANS/STDS from dataloader/normalization.py).",
    )
    # Incremental / checkpoint args
    parser.add_argument(
        "--save_dir",
        type=str,
        default=str(REPO_ROOT / "data_visualization/pixel_histograms"),
        help="Directory to save/load intermediate .npz checkpoint. Enables resumable computation.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=5000,
        help="Save checkpoint every N images.",
    )
    parser.add_argument(
        "--range-sample-size",
        type=int,
        default=2000,
        help="Images used to estimate per-channel bin ranges.",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable checkpointing (run without saving intermediate state).",
    )
    # Additive-noise standardization args
    parser.add_argument(
        "--additive-noise-standardize",
        action="store_true",
        help="For plotting only: standardize each HMI channel by (x - mean) / sqrt(noise^2 + sigma_distr^2). "
        "Loads mean/sigma_distr from CHANNEL_MEANS/CHANNEL_STDS in dataloader.normalization. "
        "Does not affect the checkpoint.",
    )
    parser.add_argument(
        "--noise-los",
        type=float,
        default=10.0,
        help="Detector noise sigma for LOS HMI channels (hmi_m, hmi_bz). Default: 10.",
    )
    parser.add_argument(
        "--noise-transverse",
        type=float,
        default=100.0,
        help="Detector noise sigma for transverse HMI channels (hmi_bx, hmi_by). Default: 100.",
    )
    parser.add_argument(
        "--hmi-dead-zone-los",
        type=float,
        default=None,
        metavar="THRESHOLD",
        help="For plotting only: zero out bins with |value| < THRESHOLD for LOS channels "
        "(hmi_m, hmi_bz). Does not affect the checkpoint.",
    )
    parser.add_argument(
        "--hmi-dead-zone-transverse",
        type=float,
        default=None,
        metavar="THRESHOLD",
        help="For plotting only: zero out bins with |value| < THRESHOLD for transverse channels "
        "(hmi_bx, hmi_by). Does not affect the checkpoint.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    data_cfg = cfg["data"]
    print(f"Config: {args.config}", flush=True)

    channels = data_cfg.get("channels", ["hmi_m"])
    date_range = tuple(args.date_range) if args.date_range else tuple(data_cfg["date_range"])
    print(f"Date range: {date_range[0]} to {date_range[1]}", flush=True)
    date_tag = f"dates_{date_range[0][:4]}-{date_range[1][:4]}" if args.date_range else None

    # No resize transform — compute_channel_histograms handles variable-size images.
    # Config paths like data/index_files/... are relative to the repo root, not the job's cwd.
    index_dir = Path(data_cfg["index_dir"])
    if not index_dir.is_absolute():
        index_dir = REPO_ROOT / index_dir
    dataset = FlareARDataset(
        index_dir=index_dir,
        aarp_base=data_cfg["aarp_base"],
        date_range=date_range,
        channels=channels,
        transform=None,
        load_images=True,
        mode=args.mode,
        augmentations=None,
        undersample_negatives=False,
        channel_normalization=args.channel_normalization,
        seed=args.seed,
    )
    print(f"Dataset size: {len(dataset)} samples", flush=True)

    if args.random_sample:
        # Fixed permutation (seeded), so a resumed run sees the same sample order.
        sample_idx = np.random.default_rng(args.seed).permutation(len(dataset))[: args.num_images]
        dataset = Subset(dataset, sample_idx.tolist())
        print(f"Random sample: {len(dataset)} of the dataset's samples (seed {args.seed})", flush=True)

    # Ensure output directory exists
    os.makedirs(Path(args.save_dir), exist_ok=True)

    # save_dir = None if args.no_checkpoint else args.save_dir

    hist_data = compute_channel_histograms(
        dataset=dataset,
        num_images=args.num_images,
        bins=args.bins,
        num_workers=args.num_workers,
        save_dir=args.save_dir if not args.no_checkpoint else None,
        checkpoint_every=args.checkpoint_every,
        stem_tag="_".join(
            t
            for t in (
                args.channel_normalization,
                date_tag,
                f"random_seed{args.seed}" if args.random_sample else None,
            )
            if t
        )
        or None,
        range_sample_size=args.range_sample_size,
        normalization_factor=args.lin_scale_factor,
        log_value_rescale=args.log_value_rescale,
    )

    # Apply dead zone as a post-processing step — checkpoint is never touched.
    dead_zone = {}
    if args.hmi_dead_zone_los is not None:
        dead_zone["los"] = args.hmi_dead_zone_los
    if args.hmi_dead_zone_transverse is not None:
        dead_zone["transverse"] = args.hmi_dead_zone_transverse
    if dead_zone:
        hist_data = apply_dead_zone_to_hist_data(hist_data, channels, dead_zone)
        print(f"Applied dead zone (post-processing only): {dead_zone}", flush=True)

    if args.additive_noise_standardize:
        print(
            f"Applying additive-noise standardization "
            f"(noise_los={args.noise_los}, noise_transverse={args.noise_transverse}) ...",
            flush=True,
        )
        hist_data = apply_additive_noise_standardization_to_histogram(
            hist_data,
            channels,
            noise_los=args.noise_los,
            noise_transverse=args.noise_transverse,
        )

    print_top_buckets(hist_data, channels)

    # Build a descriptive save-path stem and transform label from active transforms
    # save_stem = #args.save_path #checkpoint_dir
    filename_stem = f"hist_{args.num_images}_images.png"
    transform_parts = []
    if args.lin_scale_factor is not None:
        filename_stem = filename_stem.replace(
            ".png", f"_lin_scale_{args.lin_scale_factor}.png"
        )
        transform_parts.append(f"×{args.lin_scale_factor}")
    if args.log_value_rescale is not None:
        filename_stem = filename_stem.replace(
            ".png", f"_{args.log_value_rescale}_values.png"
        )
        transform_parts.append(args.log_value_rescale)
    if date_tag:
        filename_stem = filename_stem.replace(".png", f"_{date_tag}.png")
    if args.random_sample:
        filename_stem = filename_stem.replace(".png", f"_random_seed{args.seed}.png")
    if args.channel_normalization is not None:
        filename_stem = filename_stem.replace(
            ".png", f"_{args.channel_normalization}.png"
        )
        transform_parts.append(args.channel_normalization)
    if args.hmi_dead_zone_los is not None:
        filename_stem = filename_stem.replace(
            ".png", f"_dz_los_{args.hmi_dead_zone_los}.png"
        )
    if args.hmi_dead_zone_transverse is not None:
        filename_stem = filename_stem.replace(
            ".png", f"_dz_trans_{args.hmi_dead_zone_transverse}.png"
        )
    if args.additive_noise_standardize:
        filename_stem = filename_stem.replace(
            ".png",
            f"_addnoise_los{args.noise_los}_trans{args.noise_transverse}.png",
        )
        transform_parts.append(
            f"additive-noise std (σ_n_los={args.noise_los}, σ_n_trans={args.noise_transverse})"
        )
    value_transform_label = " → ".join(transform_parts) if transform_parts else None

    hist_full_path = os.path.join(args.save_dir, "histogram_plots", filename_stem)
    os.makedirs(os.path.dirname(hist_full_path), exist_ok=True)
    os.makedirs(Path(args.save_dir) / "stats", exist_ok=True)

    plot_precomputed_histograms(
        hist_data=hist_data,
        channel_names=channels,
        log_scale_y_axis_histogram=False,
        save_path=hist_full_path,
        value_transform_label=value_transform_label,
    )

    plot_precomputed_histograms(
        hist_data=hist_data,
        channel_names=channels,
        log_scale_y_axis_histogram=True,
        save_path=hist_full_path,
        value_transform_label=value_transform_label,
    )

    # Save per-channel stats to CSV with matching naming convention
    n_images = hist_data["n_images"]
    # csv_stem = Path(save_stem).stem + f"_{n_images}_images"
    csv_path = Path(args.save_dir) / "stats" / f"{filename_stem}_stats.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["channel", "mean", "std", "range_lo", "range_hi", "n_images", "transform"]
        )
        for i, ch in enumerate(channels):
            edges = hist_data["bin_edges"][i]
            writer.writerow(
                [
                    ch,
                    f"{hist_data['mean'][i]:.6g}",
                    f"{hist_data['std'][i]:.6g}",
                    f"{edges[0]:.6g}",
                    f"{edges[-1]:.6g}",
                    n_images,
                    value_transform_label or "none",
                ]
            )
    print(f"Saved stats to {csv_path}", flush=True)

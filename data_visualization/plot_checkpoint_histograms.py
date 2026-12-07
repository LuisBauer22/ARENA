"""
Plot the per-channel histograms stored in a compact pixel_histograms checkpoint (.npz) and
print summary statistics. Needs only numpy and matplotlib — no dataset, no other repo code.

The checkpoint is the file written by pixel_histograms.py (or converted with
compact_checkpoint.py). It holds bin_edges, counts, ch_sum, ch_sum_sq, n_pix, n_processed.
Values are plotted exactly as stored (whatever transform the run used; see the filename).

Usage:
    uv run python data_visualization/plot_checkpoint_histograms.py \\
        --checkpoint data_visualization/pixel_histograms_test/checkpoints/histogram_checkpoint_2000_images.npz

Outputs <checkpoint stem>_plot.png and <checkpoint stem>_plot_log_y.png next to the checkpoint
(or at --save-path). Statistics:
  mean, std   exact (from the stored running sums)
  range       first/last bin edge
  percentiles interpolated from the histogram CDF, so accurate to about one bin width
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_CHANNELS = ["hmi_m", "hmi_bx", "hmi_by", "hmi_bz", "aia131", "aia171", "aia304"]
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)


def load_checkpoint(path: Path) -> dict:
    d = np.load(path)
    missing = {"bin_edges", "counts", "n_processed"} - set(d.files)
    if missing:
        raise ValueError(
            f"{path.name} is not a compact checkpoint (missing {sorted(missing)}). "
            "Convert old-format checkpoints with compact_checkpoint.py first."
        )
    return {k: d[k] for k in d.files}


def histogram_percentiles(counts: np.ndarray, edges: np.ndarray, qs) -> np.ndarray:
    """Percentiles from a histogram by linear interpolation of the CDF at the bin edges."""
    cdf = np.concatenate([[0.0], np.cumsum(counts, dtype=np.float64)])
    cdf /= cdf[-1]
    return np.interp(np.asarray(qs) / 100.0, cdf, edges)


def print_statistics(ck: dict, channels: list[str]) -> None:
    counts, edges = ck["counts"], ck["bin_edges"]
    has_sums = {"ch_sum", "ch_sum_sq", "n_pix"} <= set(ck)
    header = f"{'channel':<10s} {'mean':>10s} {'std':>10s} {'min(edge)':>10s} {'max(edge)':>10s}"
    header += "".join(f"{'p' + str(q):>10s}" for q in PERCENTILES)
    print(header)
    for c in range(counts.shape[0]):
        if has_sums:
            mean = ck["ch_sum"][c] / ck["n_pix"][c]
            std = np.sqrt(max(ck["ch_sum_sq"][c] / ck["n_pix"][c] - mean**2, 0.0))
        else:  # no sums stored: approximate from bin centers
            centers = (edges[c][:-1] + edges[c][1:]) / 2
            mean = (counts[c] * centers).sum() / counts[c].sum()
            std = np.sqrt((counts[c] * (centers - mean) ** 2).sum() / counts[c].sum())
        pct = histogram_percentiles(counts[c], edges[c], PERCENTILES)
        row = f"{channels[c]:<10s} {mean:>10.4g} {std:>10.4g} {edges[c][0]:>10.4g} {edges[c][-1]:>10.4g}"
        print(row + "".join(f"{p:>10.4g}" for p in pct))
    if not has_sums:
        print("(no running sums in this checkpoint: mean/std approximated from bin centers)")
    print("Percentiles are histogram-based (accurate to ~one bin width); pixels outside the bin range are not counted.")


def plot_checkpoint(ck: dict, title: str, channels: list[str], save_path: Path | None) -> None:
    counts, edges = ck["counts"], ck["bin_edges"]
    C = counts.shape[0]
    ncols = min(4, C)
    nrows = (C + ncols - 1) // ncols
    for log_y in (False, True):
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3 + 0.5), squeeze=False)
        for c in range(C):
            ax = axes[c // ncols, c % ncols]
            ax.stairs(counts[c], edges[c], fill=True, color="steelblue", alpha=0.85)
            ax.set_title(channels[c], fontsize=10, fontweight="bold")
            ax.set_xlabel("pixel value (as stored in checkpoint)", fontsize=8)
            ax.set_ylabel("Count", fontsize=8)
            ax.grid(True, alpha=0.3, linewidth=0.5)
            if log_y:
                ax.set_yscale("log")
        for c in range(C, nrows * ncols):
            axes[c // ncols, c % ncols].set_visible(False)
        n_images = int(ck["n_processed"][0])
        fig.suptitle(f"{title}  [{n_images:,} images]" + ("  [log y]" if log_y else ""), fontsize=10)
        fig.tight_layout()
        if save_path is not None:
            out = save_path.with_name(save_path.stem + ("_log_y" if log_y else "") + ".png")
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150, bbox_inches="tight")
            print(f"Saved to {out}")
    if save_path is None:
        plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="Compact checkpoint .npz")
    p.add_argument("--channels", nargs="+", default=DEFAULT_CHANNELS, help="Channel names in checkpoint order.")
    p.add_argument(
        "--save-path",
        type=Path,
        default=None,
        help="Output PNG base path (_log_y is appended for the log plot). "
        "Default: <checkpoint stem>_plot.png next to the checkpoint.",
    )
    p.add_argument("--no-plot", action="store_true", help="Only print the statistics.")
    args = p.parse_args()

    ck = load_checkpoint(args.checkpoint)
    C = ck["counts"].shape[0]
    channels = args.channels if len(args.channels) == C else [f"channel {c}" for c in range(C)]
    print(f"{args.checkpoint.name}: {int(ck['n_processed'][0]):,} images, {C} channels")
    print_statistics(ck, channels)
    if not args.no_plot:
        save_path = args.save_path or args.checkpoint.with_name(args.checkpoint.stem + "_plot.png")
        plot_checkpoint(ck, args.checkpoint.stem, channels, save_path)

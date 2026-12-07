"""
Read a pixel_histograms checkpoint (.npz) and report percentile splits per channel.

Usage:
    uv run python data_visualization/read_histogram_percentiles.py \\
        --checkpoint data_visualization/pixel_histograms/checkpoints/histogram_checkpoint500000_images.npz \\
        --stats     data_visualization/pixel_histograms/stats/hist_459485_images_stats.csv

Channel names are taken from --stats CSV (column "channel", in row order).
If --stats is omitted, channels are labelled Channel 0, Channel 1, …

Percentile pairs reported:
    1–99, 2.5–97.5, 5–95, 10–90, 25–75 (IQR), plus the median (50).
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


PERCENTILE_PAIRS = [
    (0.5, 99.5),
    (1.0, 99.0),
    (2.5, 97.5),
    (5.0, 95.0),
    (10.0, 90.0),
    (25.0, 75.0),
]
SINGLE_PERCENTILES = [50.0]  # median


def percentile_from_histogram(
    counts: np.ndarray,  # (bins,)
    bin_edges: np.ndarray,  # (bins+1,)
    percentiles: list[float],
) -> np.ndarray:
    """
    Estimate percentiles from a precomputed histogram via linear interpolation
    on the empirical CDF.  The CDF is anchored at the left edge of each bin.
    """
    total = counts.sum()
    if total == 0:
        return np.full(len(percentiles), np.nan)

    cum = np.concatenate([[0.0], np.cumsum(counts, dtype=np.float64)]) / total
    # cum[i] = fraction of pixels in bins 0..i-1 (i.e. below bin_edges[i])
    fracs = np.array(percentiles, dtype=np.float64) / 100.0
    return np.interp(fracs, cum, bin_edges)


def load_channel_names(stats_csv: str, n_channels: int) -> list[str]:
    with open(stats_csv, newline="") as f:
        reader = csv.DictReader(f)
        names = [row["channel"] for row in reader]
    if len(names) != n_channels:
        print(
            f"Warning: stats CSV has {len(names)} channels but checkpoint has "
            f"{n_channels}. Using CSV names (may be misaligned).",
            file=sys.stderr,
        )
    return names


def print_table(channel_name: str, counts: np.ndarray, bin_edges: np.ndarray) -> None:
    all_p = (
        [lo for lo, _ in PERCENTILE_PAIRS]
        + [hi for _, hi in PERCENTILE_PAIRS]
        + SINGLE_PERCENTILES
    )
    all_p_sorted = sorted(set(all_p))
    vals = percentile_from_histogram(counts, bin_edges, all_p_sorted)
    pct_map = {p: v for p, v in zip(all_p_sorted, vals)}

    total = counts.sum()
    print(f"\n{'─' * 56}")
    print(f"  {channel_name}   (n_pixels = {int(total):,})")
    print(f"{'─' * 56}")
    print(f"  {'Split':<14}  {'Lo':>12}  {'Hi':>12}  {'Width':>12}")
    print(f"  {'─' * 14}  {'─' * 12}  {'─' * 12}  {'─' * 12}")
    for lo_p, hi_p in PERCENTILE_PAIRS:
        lo_v = pct_map[lo_p]
        hi_v = pct_map[hi_p]
        print(
            f"  {f'{lo_p}–{hi_p}%':<14}  {lo_v:>12.4g}  {hi_v:>12.4g}  {hi_v - lo_v:>12.4g}"
        )
    median = pct_map[50.0]
    print(f"  {'Median (50%)':<14}  {median:>12.4g}")

    # Also note the histogram range (= 0.1/99.9 percentile range used at build time)
    lo_edge, hi_edge = bin_edges[0], bin_edges[-1]
    print(
        f"  {'Range (0.1–99.9%)':<14}  {lo_edge:>12.4g}  {hi_edge:>12.4g}  {hi_edge - lo_edge:>12.4g}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report percentile splits from a pixel_histograms checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the .npz checkpoint file.",
    )
    parser.add_argument(
        "--stats",
        default=None,
        help="Path to the matching _stats.csv for channel names (optional).",
    )
    parser.add_argument(
        "--hmi-only",
        action="store_true",
        help="Print only channels whose name starts with 'hmi_'.",
    )
    parser.add_argument(
        "--save",
        default=None,
        metavar="CSV_PATH",
        help="Also write results to this CSV file.",
    )
    args = parser.parse_args()

    ckpt = np.load(args.checkpoint)
    counts = ckpt["counts"]  # (C, bins)
    bin_edges = ckpt["bin_edges"]  # (C, bins+1)
    n_processed = int(ckpt["n_processed"][0])
    C = counts.shape[0]

    print(f"Checkpoint : {args.checkpoint}")
    print(f"Images     : {n_processed:,}")
    print(f"Channels   : {C},  Bins : {counts.shape[1]}")

    if args.stats:
        channel_names = load_channel_names(args.stats, C)
    else:
        channel_names = [f"Channel {i}" for i in range(C)]

    # Build the full list of percentile values we want
    all_lo = [lo for lo, _ in PERCENTILE_PAIRS]
    all_hi = [hi for _, hi in PERCENTILE_PAIRS]
    all_pcts = sorted(set(all_lo + all_hi + SINGLE_PERCENTILES))

    rows = []
    for i, name in enumerate(channel_names):
        if args.hmi_only and not name.startswith("hmi_"):
            continue
        print_table(name, counts[i], bin_edges[i])

        # Collect for CSV output
        pct_vals = percentile_from_histogram(counts[i], bin_edges[i], all_pcts)
        row = {"channel": name}
        for p, v in zip(all_pcts, pct_vals):
            row[f"p{p}"] = f"{v:.6g}"
        rows.append(row)

    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["channel"] + [f"p{p}" for p in all_pcts]
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved percentile table to {out}")


if __name__ == "__main__":
    main()

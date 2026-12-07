"""Qualitative analysis of a run's saved attention weights against per-AR flare labels.

Loads <run_dir>/attention/val_attention.pt (produced by evaluation/extract_attention.py,
see that module's docstring for the file's schema) the same way
evaluation/plot_attention.py and evaluation/plot_attention_histograms.py do, and joins it
against the raw per-AR (SWAN) flare catalog
(data/Flare_dataset/per_AR_dataset/all_flare_entries_SWAN_normalized.csv) to ask questions
that need per-AR ground truth rather than just the single aggregated label saved in each
attention entry.

Tasks (--task):
  multi_flare_2017     Among the 2017 timestamps in
                        data/index_files/aggregate_flare_24h_lookahead_per_AR_confirmed/total.csv,
                        count how many have more than one distinct active region emitting an
                        M+ class flare (M or X) within the following 24h.
  attention_distribution
                        Pool per-AR attention weights across all timestamps, split by the
                        global (per-timestamp) label, under three normalization schemes
                        (bag-size, this-timestamp's-max, and a 0/uniform/max piecewise
                        scheme -- see NORMALIZATION_SCHEMES). Also prints sequence-length
                        (bag size) stats and a per-timestamp uniformity measure (raw
                        max - min attention weight within the bag).
  sequence_length       Stats (mean/std/median/min/max + distribution) on the number of
                        ARs per timestamp, split by global label.
  topk_accuracy         Among positive timestamps where at least one AR in the bag actually
                        emits an M+ flare in the next 24h, how often is that AR the argmax
                        (top-1) attention weight, and how often is it within the top-2 / top-3.
  confusion_matrix      Confusion matrix of the global (per-timestamp) label vs. the model's
                        prediction (sigmoid(logit) >= 0.5), restricted to timestamps where
                        per-AR attention weights are accessible (multi-AR bag, aggregation_method
                        in {abmil_attention, CLS}) -- the same eligibility as
                        uniformity_by_confusion, so the TP/FP/TN/FN counts match there.
  uniformity_by_confusion
                        Like attention_distribution's uniformity measure (per-timestamp
                        raw max - min attention weight), but split into TP/FP/TN/FN
                        buckets (global label x prediction) instead of just label.
  flaring_ar_attention  One datapoint per (timestamp, AR) pair: every visible AR in
                        every eligible timestamp contributes its own attention
                        weight, labeled "flaring" if THAT AR's harp_id has a per-AR
                        flare CONFIRMED against the global catalog (--flare_catalog,
                        i.e. data/Flare_dataset/full_disk_dataset/NOAA_XRS_MX_flares_covered_by_perAR_labels_1h.csv)
                        in the next 24h, else "non-flaring" -- not restricted to
                        timestamps with a positive global label. Single-AR bags are
                        excluded (trivial weight 1.0), as are timestamps outside the
                        catalog's coverage (post-2018). Reports/plots three units: raw
                        weight, normalized by the bag's uniform weight (1/N), and
                        normalized by the bag's max weight.
  all                   Run every task above (requires --run_dir).

Example
-------
    uv run python evaluation/analyze_attention.py --task multi_flare_2017
    uv run python evaluation/analyze_attention.py --run_dir /path/to/run --task all
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.plot_attention import (  # noqa: E402
    DEFAULT_FLARE_CATALOG,
    FLARE_CATALOG_CUTOFF,
    _attention_values,
    _load_flare_catalog,
    compute_plot_values,
    sigmoid,
)
from evaluation.plot_attention_histograms import (  # noqa: E402
    collect_attention_stats,
    find_attention_file,
    is_positive_global_label,
    print_stats,
)
from surya.utils.visualization_utils import str_to_datetime  # noqa: E402
from training.metrics import _binary_metrics_from_probs  # noqa: E402

RAW_PER_AR_CATALOG = _REPO_ROOT / "data/Flare_dataset/per_AR_dataset/all_flare_entries_SWAN_normalized.csv"
TOTAL_INDEX_CSV = _REPO_ROOT / "data/index_files/aggregate_flare_24h_lookahead_per_AR_confirmed/total.csv"

# Okabe-Ito colorblind-safe palette (Okabe & Ito, 2008). Each bucket keeps the same
# color across every plot in this module -- whether it appears alone, paired, or
# stacked -- instead of red/green pairings that are indistinguishable under the most
# common (red-green) color vision deficiencies.
_CONFUSION_COLORS = {"tp": "#0072B2", "fp": "#D55E00", "tn": "#009E73", "fn": "#E69F00"}
_POSITIVE_COLOR = "#CC79A7"  # global label positive (not split by prediction)
_NEGATIVE_COLOR = "#56B4E9"  # global label negative (not split by prediction)
_FLARING_COLOR = "#D55E00"   # AR flares within 24h (flaring_ar_attention task)
_NONFLARING_COLOR = "#0072B2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", default=None, help="Run dir containing attention/val_attention.pt (only needed for tasks other than multi_flare_2017)")
    parser.add_argument(
        "--attention_file", default=None,
        help="Explicit path to the attention .pt file. Default: <run_dir>/attention/val_attention.pt "
             "(falls back to attention/attention.pt, see plot_attention_histograms.find_attention_file).",
    )
    parser.add_argument(
        "--task", default="multi_flare_2017",
        choices=[
            "multi_flare_2017", "attention_distribution", "sequence_length",
            "topk_accuracy", "confusion_matrix", "uniformity_by_confusion",
            "flaring_ar_attention", "all",
        ],
        help="Which analysis to run.",
    )
    parser.add_argument("--total_csv", default=str(TOTAL_INDEX_CSV))
    parser.add_argument("--per_ar_catalog", default=str(RAW_PER_AR_CATALOG))
    parser.add_argument(
        "--flare_catalog", default=str(DEFAULT_FLARE_CATALOG),
        help="For --task flaring_ar_attention: CSV of per-AR flares CONFIRMED against the "
             "global flare catalog (matched_harp_id, matched_per_AR_flare_start, ...) -- i.e. "
             "timestamps where the per-AR and global flare labels coincide.",
    )
    parser.add_argument("--layer", type=int, default=None, help="Self-attn layer index to use (CLS aggregation only; default: mean over all layers)")
    parser.add_argument("--head", type=int, default=None, help="Self-attn head index to use (CLS aggregation only; default: mean over all heads)")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3], help="Which top-k values to report for --task topk_accuracy")
    parser.add_argument(
        "--plot", action="store_true",
        help="For --task attention_distribution / uniformity_by_confusion / flaring_ar_attention: "
             "also save attention-weight histograms under <run_dir>/attention/. Ignored for "
             "--task all, which always saves every histogram.",
    )
    parser.add_argument("--bins", type=int, default=60, help="Histogram bin count for --plot")
    parser.add_argument(
        "--out_dir", default=None,
        help="Override the plot output directory (default: <run_dir>/attention). Useful when "
             "<run_dir> lives on a read-only mount from the current host.",
    )
    return parser.parse_args()


def load_raw_per_ar_catalog(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["harp_id"])
    df["harp_id"] = df["harp_id"].astype(int)
    df["flare_start"] = pd.to_datetime(df["flare_start"])
    df = df[df["flare_class"].isin(["M", "X"])]
    return df[["harp_id", "flare_start", "flare_class"]]


def count_ars_with_mplus_in_24h(ts: pd.Timestamp, catalog_df: pd.DataFrame) -> int:
    """Number of *distinct* harp_ids with an M+ flare_start in [ts, ts+24h)."""
    window_end = ts + timedelta(hours=24)
    hits = catalog_df[(catalog_df["flare_start"] >= ts) & (catalog_df["flare_start"] < window_end)]
    return hits["harp_id"].nunique()


def analyze_multi_flare_2017(total_csv: Path, per_ar_catalog: Path) -> None:
    catalog_df = load_raw_per_ar_catalog(per_ar_catalog)

    total_df = pd.read_csv(total_csv, usecols=["timestamp"])
    total_df["timestamp"] = pd.to_datetime(total_df["timestamp"])
    ts_2017 = total_df[
        (total_df["timestamp"] >= pd.Timestamp("2017-01-01")) & (total_df["timestamp"] < pd.Timestamp("2018-01-01"))
    ]["timestamp"]

    print(f"Loaded {len(catalog_df):,} M+ per-AR flare entries from {per_ar_catalog}")
    print(f"{len(ts_2017):,} timestamps in 2017 from {total_csv}")

    n_ar_counts = ts_2017.apply(lambda ts: count_ars_with_mplus_in_24h(ts, catalog_df))

    n_multi = int((n_ar_counts > 1).sum())
    print(f"\nTimestamps with >1 distinct AR emitting an M+ flare in the next 24h: {n_multi} / {len(ts_2017)}")

    print("\nDistribution of distinct M+-emitting-AR count over the next 24h (2017 timestamps):")
    print(n_ar_counts.value_counts().sort_index().to_string())

    multi_ts = ts_2017[n_ar_counts.values > 1]
    if len(multi_ts):
        print(f"\nFirst few multi-AR timestamps:\n{multi_ts.head(10).to_string(index=False)}")


def _parse_timestamp_key(key: str) -> pd.Timestamp:
    """Attention dict keys mix the compact "20120301_1500" format and ISO-ish strings
    (see trainer.parse_mixed_timestamps) -- try the compact/ISO parser first, fall
    back to pandas' general parser."""
    try:
        return pd.Timestamp(str_to_datetime(str(key)))
    except ValueError:
        return pd.Timestamp(key)


def _normalize_bag_size(values: np.ndarray, n_ars: int) -> np.ndarray | None:
    """Existing scheme (plot_attention.compute_plot_values): scale so uniform
    attention (mean value) is always 1.0, regardless of bag size."""
    return values * n_ars


def _normalize_max(values: np.ndarray, n_ars: int) -> np.ndarray | None:
    """Scale by this timestamp's own max attention value, so the most-attended
    AR in every bag is always 1.0."""
    vmax = float(values.max())
    if vmax <= 0:
        return None
    return values / vmax


def _normalize_uniform_to_max(values: np.ndarray, n_ars: int) -> np.ndarray | None:
    """Piecewise-linear rescale per timestamp: 0 -> 0, the bag's uniform/mean
    value -> 0.5, the bag's max value -> 1.0. Values above the mean are spread
    over [0.5, 1.0] relative to how close they are to the max; values below
    the mean are spread over [0, 0.5] relative to how close they are to 0."""
    uniform = float(values.mean())
    vmax = float(values.max())
    if uniform <= 0 or vmax <= uniform:
        return None
    scaled = np.where(
        values <= uniform,
        0.5 * values / uniform,
        0.5 + 0.5 * (values - uniform) / (vmax - uniform),
    )
    return scaled


# name -> (pretty title fragment, transform(raw_values, n_ars) -> normalized_values | None,
#          x-axis label, [(reference x position, reference label), ...])
NORMALIZATION_SCHEMES: dict[str, tuple[str, callable, str, list[tuple[float, str]]]] = {
    "bag_size": (
        "normalized by bag size (uniform = 1.0)",
        _normalize_bag_size,
        "Attention weight (relative to uniform 1/N)",
        [(1.0, "Uniform attention (1/N)")],
    ),
    "max": (
        "normalized by this timestamp's max value (max = 1.0)",
        _normalize_max,
        "Attention weight (relative to this timestamp's max)",
        [(1.0, "Max attention this timestamp")],
    ),
    "uniform_to_max": (
        "piecewise: 0 -> 0, uniform -> 0.5, max -> 1.0",
        _normalize_uniform_to_max,
        "Attention weight (0=0, uniform=0.5, max=1.0)",
        [(0.5, "Uniform attention"), (1.0, "Max attention this timestamp")],
    ),
}


def collect_normalized_attention_stats(
    attention: dict, layer: int | None, head: int | None, transform: callable,
) -> tuple[np.ndarray, np.ndarray]:
    """Like plot_attention_histograms.collect_attention_stats, but pools per-AR
    attention values normalized by an arbitrary per-timestamp `transform(raw_values,
    n_ars) -> normalized_values | None` instead of the fixed bag-size scaling.
    Timestamps for which `transform` returns None (e.g. a degenerate bag where max
    == uniform) are skipped for this normalization only. Single-AR bags are also
    skipped -- their attention weight is trivially 1.0 (softmax over one element)
    regardless of the model, so they'd only inflate the "concentrated attention" end
    of the distribution."""
    positive_values: list[float] = []
    negative_values: list[float] = []

    for _timestamp, entry in attention.items():
        method = entry.get("aggregation_method")
        if method not in ("abmil_attention", "CLS"):
            continue
        is_positive = is_positive_global_label(entry.get("label"))
        if is_positive is None:
            continue
        try:
            values, _value_label = _attention_values(entry, layer, head)
        except ValueError:
            continue
        values = np.asarray(values, dtype=float)
        n_ars = values.size
        if n_ars <= 1:
            continue
        normalized = transform(values, n_ars)
        if normalized is None:
            continue
        bucket = positive_values if is_positive else negative_values
        bucket.extend(normalized.tolist())

    return np.asarray(positive_values), np.asarray(negative_values)


def collect_normalized_attention_stats_by_confusion(
    attention: dict, layer: int | None, head: int | None, transform: callable,
) -> dict[str, np.ndarray]:
    """Like collect_normalized_attention_stats, but pools per-AR normalized attention
    values into TP/FP/TN/FN buckets (global label vs. sigmoid(logit) >= 0.5) instead
    of just positive/negative label. Single-AR bags are skipped -- their attention
    weight is trivially 1.0 (softmax over one element) regardless of the model."""
    buckets: dict[str, list[float]] = {"tp": [], "fp": [], "tn": [], "fn": []}

    for _timestamp, entry in attention.items():
        method = entry.get("aggregation_method")
        if method not in ("abmil_attention", "CLS"):
            continue
        actual = is_positive_global_label(entry.get("label"))
        logit = entry.get("logit")
        if actual is None or logit is None:
            continue
        try:
            values, _value_label = _attention_values(entry, layer, head)
        except ValueError:
            continue
        values = np.asarray(values, dtype=float)
        n_ars = values.size
        if n_ars <= 1:
            continue
        normalized = transform(values, n_ars)
        if normalized is None:
            continue

        logit_val = float(np.atleast_1d(np.asarray(logit, dtype=float))[0])
        predicted = sigmoid(logit_val) >= 0.5
        if actual and predicted:
            key = "tp"
        elif actual and not predicted:
            key = "fn"
        elif not actual and predicted:
            key = "fp"
        else:
            key = "tn"
        buckets[key].extend(normalized.tolist())

    return {key: np.asarray(vals) for key, vals in buckets.items()}


def check_max_normalization(attention: dict, layer: int | None, head: int | None) -> None:
    """Sanity check for the "max" normalization scheme: since it divides every
    per-AR value in a timestamp by that timestamp's own max, the transformed max is
    trivially 1.0 by construction -- the interesting question is whether the *raw*
    (un-normalized) max attention weight is already close to 1.0 on its own, i.e.
    whether the model already concentrates ~all attention on a single AR before any
    rescaling. If so, dividing by the max barely changes anything and the "max"
    scheme in NORMALIZATION_SCHEMES is close to a no-op. Single-AR bags are skipped,
    since their max is trivially 1.0 (softmax over one element) regardless of the
    model and would bias this check toward looking like a no-op."""
    raw_max_values: list[float] = []
    for _timestamp, entry in attention.items():
        method = entry.get("aggregation_method")
        if method not in ("abmil_attention", "CLS"):
            continue
        try:
            values, _value_label = _attention_values(entry, layer, head)
        except ValueError:
            continue
        values = np.asarray(values, dtype=float)
        if values.size <= 1:
            continue
        raw_max_values.append(float(values.max()))

    print(
        "\n--- Sanity check: raw (un-normalized) per-timestamp max attention weight ---\n"
        "(if this is already close to 1.0, the 'max' normalization scheme is close to a no-op)"
    )
    print_stats("All timestamps", np.asarray(raw_max_values))


def _plot_single_histogram(
    values: np.ndarray, title: str, color: str, bins: int, out_path: Path,
    xlabel: str, ref_lines: list[tuple[float, str]], xlim: tuple[float, float] | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(values, bins=bins, density=True, color=color, alpha=0.7)
    linestyles = ["--", ":", "-."]
    for i, (xpos, label) in enumerate(ref_lines):
        ax.axvline(xpos, color="black", linestyle=linestyles[i % len(linestyles)], linewidth=1, label=label)
    if xlim is not None:
        ax.set_xlim(xlim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_grouped_histogram(
    groups: list[tuple[str, np.ndarray, str]], title: str, bins: int, out_path: Path, xlabel: str,
    density: bool = True, ref_lines: list[tuple[float, str]] = (),
) -> Path | None:
    """Overlaid histogram of several (label, values, color) groups on one axes,
    e.g. TP+FP colored differently within a single "predicted positive" plot."""
    groups = [(label, values, color) for label, values, color in groups if values.size > 0]
    if not groups:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, values, color in groups:
        ax.hist(values, bins=bins, density=density, color=color, alpha=0.5, label=f"{label} (n={values.size})")
    linestyles = ["--", ":", "-."]
    for i, (xpos, label) in enumerate(ref_lines):
        ax.axvline(xpos, color="black", linestyle=linestyles[i % len(linestyles)], linewidth=1, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density" if density else "Count")
    ax.set_title(title, fontsize=10)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_stacked_histogram(
    groups: list[tuple[str, np.ndarray, str]], title: str, bins: int, out_path: Path, xlabel: str,
    ref_lines: list[tuple[float, str]], density: bool = False,
) -> Path | None:
    """Stacked histogram: bars for each group are stacked on top of each other so
    they sum to the combined total at every bin, unlike _plot_grouped_histogram's
    overlaid/transparent bars. With density=True, the stack sums to the pooled
    density (i.e. the combined distribution integrates to 1), so bar heights are
    proportional density contributions rather than raw counts."""
    groups = [(label, values, color) for label, values, color in groups if values.size > 0]
    if not groups:
        return None
    all_values = np.concatenate([values for _label, values, _color in groups])
    bin_edges = np.histogram_bin_edges(all_values, bins=bins)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(
        [values for _label, values, _color in groups], bins=bin_edges, stacked=True, density=density,
        color=[color for _label, _values, color in groups],
        label=[f"{label} (n={values.size})" for label, values, _color in groups],
    )
    linestyles = ["--", ":", "-."]
    for i, (xpos, label) in enumerate(ref_lines):
        ax.axvline(xpos, color="black", linestyle=linestyles[i % len(linestyles)], linewidth=1, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density" if density else "Count")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_stacked_normalized_density(
    groups: list[tuple[str, np.ndarray, str]], title: str, bins: int, out_path: Path, xlabel: str,
    ref_lines: list[tuple[float, str]], xlim: tuple[float, float] | None = None,
) -> Path | None:
    """Like _plot_stacked_histogram(density=True), but each group's density is
    computed independently (so every group's own histogram integrates to 1 on its
    own, regardless of how many samples it has) before being stacked -- unlike a
    plain stacked density plot, a large class (e.g. TN) can't dominate a small one
    (e.g. FN) just because it has more samples; this compares *shapes*, not counts.
    Pass `xlim` to force a specific x-axis range (e.g. shared across a predicted-
    positive / predicted-negative pair so they're visually comparable); otherwise
    each plot's bins span only its own combined data range."""
    groups = [(label, values, color) for label, values, color in groups if values.size > 0]
    if not groups:
        return None
    all_values = np.concatenate([values for _label, values, _color in groups])
    bin_range = xlim if xlim is not None else (float(all_values.min()), float(all_values.max()))
    bin_edges = np.histogram_bin_edges(all_values, bins=bins, range=bin_range)
    bin_widths = np.diff(bin_edges)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bottom = np.zeros(len(bin_edges) - 1)
    for label, values, color in groups:
        density, _ = np.histogram(values, bins=bin_edges, density=True)
        ax.bar(
            bin_edges[:-1], density, width=bin_widths, bottom=bottom, color=color, align="edge",
            label=f"{label} (n={values.size})",
        )
        bottom += density

    linestyles = ["--", ":", "-."]
    for i, (xpos, label) in enumerate(ref_lines):
        ax.axvline(xpos, color="black", linestyle=linestyles[i % len(linestyles)], linewidth=1, label=label)
    if xlim is not None:
        ax.set_xlim(xlim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density (each group normalized independently)")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_separate_histograms(
    positive_values: np.ndarray, negative_values: np.ndarray, bins: int, out_dir: Path,
    scheme_name: str, title_fragment: str, xlabel: str, ref_lines: list[tuple[float, str]],
    shared_xlim: bool = False,
) -> tuple[Path | None, Path | None]:
    """Save two separate histogram figures (rather than one overlaid plot like
    plot_attention_histograms.plot_histograms) -- one for positive-, one for
    negative-label attention weights. With shared_xlim=True, both plots use the
    same x-axis range (0 to the max value over both arrays) so they're visually
    comparable side by side."""
    xlim = None
    if shared_xlim and (positive_values.size > 0 or negative_values.size > 0):
        combined_max = max(
            float(positive_values.max()) if positive_values.size > 0 else 0.0,
            float(negative_values.max()) if negative_values.size > 0 else 0.0,
        )
        xlim = (0.0, combined_max)

    pos_path = neg_path = None
    if positive_values.size > 0:
        pos_path = _plot_single_histogram(
            positive_values, f"Attention weights — positive (global label), {title_fragment}", _POSITIVE_COLOR,
            bins, out_dir / f"attention_histogram_positive_{scheme_name}.png", xlabel, ref_lines, xlim=xlim,
        )
    if negative_values.size > 0:
        neg_path = _plot_single_histogram(
            negative_values, f"Attention weights — negative (global label), {title_fragment}", _NEGATIVE_COLOR,
            bins, out_dir / f"attention_histogram_negative_{scheme_name}.png", xlabel, ref_lines, xlim=xlim,
        )
    return pos_path, neg_path


def collect_sequence_lengths(attention: dict) -> dict[str, np.ndarray]:
    """Bag size (number of ARs, i.e. sequence length fed to the aggregator) per
    timestamp, split by global label. Uses every labeled timestamp regardless of
    aggregation_method (sequence length is defined even for mean/max pooling)."""
    all_lengths: list[int] = []
    positive_lengths: list[int] = []
    negative_lengths: list[int] = []
    for _timestamp, entry in attention.items():
        sharp_nums = entry.get("sharp_nums")
        if sharp_nums is None:
            continue
        n_ars = len(sharp_nums)
        all_lengths.append(n_ars)
        is_positive = is_positive_global_label(entry.get("label"))
        if is_positive is None:
            continue
        (positive_lengths if is_positive else negative_lengths).append(n_ars)
    return {
        "all": np.asarray(all_lengths),
        "positive": np.asarray(positive_lengths),
        "negative": np.asarray(negative_lengths),
    }


def analyze_sequence_length(attention: dict) -> None:
    """Stats on bag size / sequence length (number of ARs per timestamp)."""
    lengths = collect_sequence_lengths(attention)
    print("\n--- Sequence length (number of ARs per timestamp) ---")
    print_stats("All timestamps", lengths["all"])
    print_stats("Positive (global label)", lengths["positive"])
    print_stats("Negative (global label)", lengths["negative"])
    if lengths["all"].size:
        print("Distribution:")
        print(pd.Series(lengths["all"]).value_counts().sort_index().to_string())


def collect_uniformity_stats(
    attention: dict, layer: int | None, head: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-timestamp "uniformity" measure: raw max attention weight minus raw min
    attention weight within that timestamp's bag (0 for a perfectly uniform bag).
    Single-AR bags are skipped entirely -- their range is trivially 0 regardless
    of the model, so including them would just dilute the measure. One value per
    (multi-AR) timestamp (unlike the per-AR pooled values collected elsewhere),
    split by global label."""
    positive_ranges: list[float] = []
    negative_ranges: list[float] = []

    for _timestamp, entry in attention.items():
        method = entry.get("aggregation_method")
        if method not in ("abmil_attention", "CLS"):
            continue
        is_positive = is_positive_global_label(entry.get("label"))
        if is_positive is None:
            continue
        try:
            values, _value_label = _attention_values(entry, layer, head)
        except ValueError:
            continue
        values = np.asarray(values, dtype=float)
        if values.size <= 1:
            continue
        bucket = positive_ranges if is_positive else negative_ranges
        bucket.append(float(values.max() - values.min()))

    return np.asarray(positive_ranges), np.asarray(negative_ranges)


def analyze_uniformity(
    attention: dict, layer: int | None, head: int | None,
    plot: bool = False, bins: int = 60, out_dir: Path | None = None,
) -> None:
    """Stats on the per-timestamp uniformity measure (raw max - min attention
    weight within the bag), split by global label."""
    positive_ranges, negative_ranges = collect_uniformity_stats(attention, layer, head)
    print("\n--- Attention weight range per timestamp (max - min, raw units) ---")
    print_stats("Positive (global label)", positive_ranges)
    print_stats("Negative (global label)", negative_ranges)

    if plot:
        pos_path, neg_path = plot_separate_histograms(
            positive_ranges, negative_ranges, bins, out_dir, "range",
            "max - min per timestamp (raw units)", "Attention weight range (max-min)", [],
        )
        if pos_path:
            print(f"Saved positive-label range histogram -> {pos_path}")
        if neg_path:
            print(f"Saved negative-label range histogram -> {neg_path}")


def collect_uniformity_stats_by_confusion(
    attention: dict, layer: int | None, head: int | None,
) -> dict[str, np.ndarray]:
    """Like collect_uniformity_stats, but split into TP/FP/TN/FN buckets (global
    label vs. sigmoid(logit) >= 0.5, same convention as collect_confusion_matrix)
    instead of just positive/negative label. One max-min range value per
    (multi-AR) timestamp -- single-AR bags are skipped, since their range is
    trivially 0 regardless of the model."""
    buckets: dict[str, list[float]] = {"tp": [], "fp": [], "tn": [], "fn": []}

    for _timestamp, entry in attention.items():
        method = entry.get("aggregation_method")
        if method not in ("abmil_attention", "CLS"):
            continue
        actual = is_positive_global_label(entry.get("label"))
        logit = entry.get("logit")
        if actual is None or logit is None:
            continue
        try:
            values, _value_label = _attention_values(entry, layer, head)
        except ValueError:
            continue
        values = np.asarray(values, dtype=float)
        if values.size <= 1:
            continue

        logit_val = float(np.atleast_1d(np.asarray(logit, dtype=float))[0])
        predicted = sigmoid(logit_val) >= 0.5
        if actual and predicted:
            key = "tp"
        elif actual and not predicted:
            key = "fn"
        elif not actual and predicted:
            key = "fp"
        else:
            key = "tn"
        buckets[key].append(float(values.max() - values.min()))

    return {key: np.asarray(vals) for key, vals in buckets.items()}


def analyze_uniformity_by_confusion(
    attention: dict, layer: int | None, head: int | None,
    plot: bool = False, bins: int = 60, out_dir: Path | None = None,
) -> None:
    """Stats on the per-timestamp uniformity measure (raw max - min attention
    weight within the bag), split by TP/FP/TN/FN (global label x prediction)
    instead of just global label."""
    stats = collect_uniformity_stats_by_confusion(attention, layer, head)
    print("\n--- Attention weight range per timestamp (max - min, raw units), by TP/FP/TN/FN ---")
    for key in ("tp", "fp", "tn", "fn"):
        print_stats(key.upper(), stats[key])

    if out_dir is not None:
        summary_df = pd.DataFrame(
            [
                {
                    "bucket": key.upper(),
                    "n": values.size,
                    "mean": float(values.mean()) if values.size else float("nan"),
                    "median": float(np.median(values)) if values.size else float("nan"),
                    "std": float(values.std()) if values.size else float("nan"),
                }
                for key, values in stats.items()
            ]
        )
        csv_path = out_dir / "attention_range_by_confusion.csv"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(csv_path, index=False)
        print(f"Saved TP/FP/TN/FN attention-range summary -> {csv_path}")

    if plot:
        xlabel = "Attention weight range (max-min)"
        for key in ("tp", "fp", "tn", "fn"):
            values = stats[key]
            if values.size == 0:
                continue
            out_path = _plot_single_histogram(
                values, f"Attention weight range — {key.upper()} (max - min per timestamp, raw units)",
                _CONFUSION_COLORS[key], bins, out_dir / f"attention_range_histogram_{key}.png",
                xlabel, [],
            )
            print(f"Saved {key.upper()} range histogram -> {out_path}")

        # Just the predicted label (TP+FP pooled as "predicted positive" vs TN+FN
        # pooled as "predicted negative"), two colors, no further split.
        predicted_pos = np.concatenate([stats["tp"], stats["fp"]]) if stats["tp"].size or stats["fp"].size else np.asarray([])
        predicted_neg = np.concatenate([stats["tn"], stats["fn"]]) if stats["tn"].size or stats["fn"].size else np.asarray([])
        out_path = _plot_grouped_histogram(
            [("Predicted positive (TP+FP)", predicted_pos, _POSITIVE_COLOR), ("Predicted negative (TN+FN)", predicted_neg, _NEGATIVE_COLOR)],
            "Attention weight range — by predicted label", bins,
            out_dir / "attention_range_histogram_predicted_label.png", xlabel,
        )
        if out_path:
            print(f"Saved predicted_label range histogram -> {out_path}")

        # Predicted positive (TP+FP) and predicted negative (FN+TN), each its own plot,
        # bars stacked by actual label so they sum to the predicted total.
        stacked_plots = [
            (
                "predicted_positive_stacked", "Attention weight range — predicted positive (TP+FP stacked)",
                [("FP (actual negative)", stats["fp"], _CONFUSION_COLORS["fp"]), ("TP (actual positive)", stats["tp"], _CONFUSION_COLORS["tp"])],
            ),
            (
                "predicted_negative_stacked", "Attention weight range — predicted negative (FN+TN stacked)",
                [("TN (actual negative)", stats["tn"], _CONFUSION_COLORS["tn"]), ("FN (actual positive)", stats["fn"], _CONFUSION_COLORS["fn"])],
            ),
            # Actual positive (TP+FN) and actual negative (TN+FP), each its own plot,
            # bars stacked by prediction so they sum to the actual-label total.
            (
                "actual_positive_stacked", "Attention weight range — actual positive (TP+FN stacked)",
                [("FN (predicted negative)", stats["fn"], _CONFUSION_COLORS["fn"]), ("TP (predicted positive)", stats["tp"], _CONFUSION_COLORS["tp"])],
            ),
            (
                "actual_negative_stacked", "Attention weight range — actual negative (TN+FP stacked)",
                [("FP (predicted positive)", stats["fp"], _CONFUSION_COLORS["fp"]), ("TN (predicted negative)", stats["tn"], _CONFUSION_COLORS["tn"])],
            ),
        ]
        all_bucket_values = [v for v in stats.values() if v.size > 0]
        shared_density_xlim = (0.0, float(max(v.max() for v in all_bucket_values))) if all_bucket_values else None
        for stack_name, stack_title, groups in stacked_plots:
            out_path = _plot_stacked_histogram(
                groups, stack_title, bins, out_dir / f"attention_range_histogram_{stack_name}.png", xlabel, [],
                density=False,
            )
            if out_path:
                print(f"Saved {stack_name} range histogram -> {out_path}")
            out_path = _plot_stacked_normalized_density(
                groups, f"{stack_title}, per-group density", bins,
                out_dir / f"attention_range_histogram_{stack_name}_density.png", xlabel, [],
                xlim=shared_density_xlim,
            )
            if out_path:
                print(f"Saved {stack_name}_density range histogram -> {out_path}")

        # Grouped by actual label (positive vs negative), colored by prediction within each plot.
        grouped_plots = [
            (
                "actual_positive", "Attention weight range — actual positive (TP vs FN)",
                [("TP (predicted positive)", stats["tp"], _CONFUSION_COLORS["tp"]), ("FN (predicted negative)", stats["fn"], _CONFUSION_COLORS["fn"])],
            ),
            (
                "actual_negative", "Attention weight range — actual negative (FP vs TN)",
                [("FP (predicted positive)", stats["fp"], _CONFUSION_COLORS["fp"]), ("TN (predicted negative)", stats["tn"], _CONFUSION_COLORS["tn"])],
            ),
            # Correct predictions (TP vs TN) and incorrect predictions (FP vs FN).
            (
                "tp_vs_tn", "Attention weight range — correct predictions (TP vs TN)",
                [("TP", stats["tp"], _CONFUSION_COLORS["tp"]), ("TN", stats["tn"], _CONFUSION_COLORS["tn"])],
            ),
            (
                "fp_vs_fn", "Attention weight range — incorrect predictions (FP vs FN)",
                [("FP", stats["fp"], _CONFUSION_COLORS["fp"]), ("FN", stats["fn"], _CONFUSION_COLORS["fn"])],
            ),
        ]
        for scheme_name, title, groups in grouped_plots:
            out_path = _plot_grouped_histogram(
                groups, title, bins, out_dir / f"attention_range_histogram_{scheme_name}.png", xlabel,
            )
            if out_path:
                print(f"Saved {scheme_name} range histogram -> {out_path}")

        # TP vs FP and TN vs FN, each pair in its own plot, raw event counts (not density).
        count_plots = [
            (
                "tp_vs_fp_counts", "Attention weight range — TP vs FP (raw counts)",
                [("TP", stats["tp"], _CONFUSION_COLORS["tp"]), ("FP", stats["fp"], _CONFUSION_COLORS["fp"])],
            ),
            (
                "tn_vs_fn_counts", "Attention weight range — TN vs FN (raw counts)",
                [("TN", stats["tn"], _CONFUSION_COLORS["tn"]), ("FN", stats["fn"], _CONFUSION_COLORS["fn"])],
            ),
        ]
        for scheme_name, title, groups in count_plots:
            out_path = _plot_grouped_histogram(
                groups, title, bins, out_dir / f"attention_range_histogram_{scheme_name}.png", xlabel,
                density=False,
            )
            if out_path:
                print(f"Saved {scheme_name} range histogram -> {out_path}")

        # Same TP vs FP / TN vs FN pairs, as density instead of raw counts.
        density_plots = [
            (
                "tp_vs_fp_density", "Attention weight range — TP vs FP (density)",
                [("TP", stats["tp"], _CONFUSION_COLORS["tp"]), ("FP", stats["fp"], _CONFUSION_COLORS["fp"])],
            ),
            (
                "tn_vs_fn_density", "Attention weight range — TN vs FN (density)",
                [("TN", stats["tn"], _CONFUSION_COLORS["tn"]), ("FN", stats["fn"], _CONFUSION_COLORS["fn"])],
            ),
        ]
        for scheme_name, title, groups in density_plots:
            out_path = _plot_grouped_histogram(
                groups, title, bins, out_dir / f"attention_range_histogram_{scheme_name}.png", xlabel,
                density=True,
            )
            if out_path:
                print(f"Saved {scheme_name} range histogram -> {out_path}")


def analyze_attention_distribution(
    attention: dict, layer: int | None, head: int | None,
    plot: bool = False, bins: int = 60, out_dir: Path | None = None,
) -> None:
    """Task (a): distribution of per-AR attention weights, split by global
    (per-timestamp) label, under three normalization schemes (see
    NORMALIZATION_SCHEMES):
      - bag_size:       scale by bag size N (uniform attention = 1.0)
      - max:             scale by this timestamp's own max value (max = 1.0)
      - uniform_to_max:  piecewise 0 -> 0, uniform -> 0.5, max -> 1.0

    Also prints sequence-length (bag size) stats, since the bag_size scheme's
    "uniform" is mechanically tied to it, and per-timestamp uniformity
    (max - min raw attention weight) stats.
    """
    analyze_sequence_length(attention)

    for scheme_name, (title_fragment, transform, xlabel, ref_lines) in NORMALIZATION_SCHEMES.items():
        if scheme_name == "bag_size":
            positive_values, negative_values = collect_attention_stats(attention, layer, head)
        else:
            positive_values, negative_values = collect_normalized_attention_stats(attention, layer, head, transform)

        print(f"\n--- Attention weight distribution, {title_fragment} ---")
        print_stats("Positive (global label)", positive_values)
        print_stats("Negative (global label)", negative_values)

        if plot:
            pos_path, neg_path = plot_separate_histograms(
                positive_values, negative_values, bins, out_dir, scheme_name, title_fragment, xlabel, ref_lines,
                shared_xlim=(scheme_name == "bag_size"),
            )
            if pos_path:
                print(f"Saved positive-label histogram -> {pos_path}")
            if neg_path:
                print(f"Saved negative-label histogram -> {neg_path}")

    analyze_uniformity(attention, layer, head, plot=plot, bins=bins, out_dir=out_dir)
    check_max_normalization(attention, layer, head)
    analyze_attention_distribution_by_confusion(attention, layer, head, plot=plot, bins=bins, out_dir=out_dir)


def analyze_attention_distribution_by_confusion(
    attention: dict, layer: int | None, head: int | None,
    plot: bool = False, bins: int = 60, out_dir: Path | None = None,
) -> None:
    """Per-AR attention weight distribution, split into TP/FP/TN/FN buckets (global
    label x prediction) instead of just positive/negative label, under the "max"
    (per-timestamp max = 1.0) and "bag_size" (per-timestamp uniform/mean = 1.0)
    normalization schemes -- 4 buckets x 2 schemes = 8 plots when --plot is set."""
    for scheme_name in ("bag_size", "max"):
        title_fragment, transform, xlabel, ref_lines = NORMALIZATION_SCHEMES[scheme_name]
        stats = collect_normalized_attention_stats_by_confusion(attention, layer, head, transform)

        print(f"\n--- Attention weight distribution by TP/FP/TN/FN, {title_fragment} ---")
        for key in ("tp", "fp", "tn", "fn"):
            print_stats(key.upper(), stats[key])

        if plot:
            for key in ("tp", "fp", "tn", "fn"):
                values = stats[key]
                if values.size == 0:
                    continue
                out_path = _plot_single_histogram(
                    values, f"Attention weights — {key.upper()}, {title_fragment}", _CONFUSION_COLORS[key],
                    bins, out_dir / f"attention_histogram_{key}_{scheme_name}.png", xlabel, ref_lines,
                )
                print(f"Saved {key.upper()} {scheme_name} histogram -> {out_path}")

            # Predicted positive (TP+FP) and predicted negative (FN+TN), each its own
            # plot, bars stacked by actual label so they sum to the predicted total.
            stacked_plots = [
                (
                    "predicted_positive_stacked",
                    f"Attention weights — predicted positive (TP+FP stacked), {title_fragment}",
                    [("FP (actual negative)", stats["fp"], _CONFUSION_COLORS["fp"]), ("TP (actual positive)", stats["tp"], _CONFUSION_COLORS["tp"])],
                ),
                (
                    "predicted_negative_stacked",
                    f"Attention weights — predicted negative (FN+TN stacked), {title_fragment}",
                    [("TN (actual negative)", stats["tn"], _CONFUSION_COLORS["tn"]), ("FN (actual positive)", stats["fn"], _CONFUSION_COLORS["fn"])],
                ),
                # Actual positive (TP+FN) and actual negative (TN+FP), each its own
                # plot, bars stacked by prediction so they sum to the actual-label total.
                (
                    "actual_positive_stacked",
                    f"Attention weights — actual positive (TP+FN stacked), {title_fragment}",
                    [("FN (predicted negative)", stats["fn"], _CONFUSION_COLORS["fn"]), ("TP (predicted positive)", stats["tp"], _CONFUSION_COLORS["tp"])],
                ),
                (
                    "actual_negative_stacked",
                    f"Attention weights — actual negative (TN+FP stacked), {title_fragment}",
                    [("FP (predicted positive)", stats["fp"], _CONFUSION_COLORS["fp"]), ("TN (predicted negative)", stats["tn"], _CONFUSION_COLORS["tn"])],
                ),
            ]
            all_bucket_values = [v for v in stats.values() if v.size > 0]
            shared_density_xlim = (0.0, float(max(v.max() for v in all_bucket_values))) if all_bucket_values else None
            for stack_name, stack_title, groups in stacked_plots:
                out_path = _plot_stacked_histogram(
                    groups, stack_title, bins, out_dir / f"attention_histogram_{stack_name}_{scheme_name}.png",
                    xlabel, ref_lines, density=False,
                )
                if out_path:
                    print(f"Saved {stack_name} {scheme_name} histogram -> {out_path}")
                out_path = _plot_stacked_normalized_density(
                    groups, f"{stack_title}, per-group density", bins,
                    out_dir / f"attention_histogram_{stack_name}_{scheme_name}_density.png",
                    xlabel, ref_lines, xlim=shared_density_xlim,
                )
                if out_path:
                    print(f"Saved {stack_name}_density {scheme_name} histogram -> {out_path}")


def collect_topk_stats(
    attention: dict, catalog_df: pd.DataFrame, layer: int | None, head: int | None, ks: list[int],
) -> dict:
    """Task (b): among positive-global-label timestamps where >=1 AR in the bag actually
    emits an M+ flare in the next 24h (per `catalog_df`), how often is a flaring AR
    within the top-k attention-weighted ARs, for each k in `ks`. Negative-label
    timestamps are excluded entirely up front -- they never contribute to n_eval or
    any of the skip-reason counts below.

    Every timestamp counted in n_eval has a per-AR-confirmed *actual* positive (an
    AR in its bag really did flare), so the model's global prediction on it is
    either a true positive (correctly predicted positive) or a false negative
    (missed it) -- there's no true/false-negative case here by construction. Hits
    are tallied overall and separately for these two groups (`hits_by_pred`), to
    see whether correctly ranking the flaring AR's attention actually correlates
    with the aggregated prediction being right.

    Timestamps with no AR-level match are split into two distinct skip reasons,
    since they have very different causes:
      - n_skipped_out_of_catalog_coverage: the window start is already past the
        per-AR catalog's last recorded flare (`catalog_df["flare_start"].max()`),
        so no match is possible no matter which ARs are in the bag -- e.g. a
        pre-2018 val timestamp whose 24h window pokes past the SWAN catalog's
        actual coverage cutoff, even though the *global* label (built from a
        broader/longer catalog) is positive.
      - n_skipped_ar_not_in_bag: the window is within the catalog's coverage, but
        none of this timestamp's `sharp_nums` match a harp_id that flared in that
        window -- i.e. the catalog has no record of *this bag's* ARs flaring,
        whether because the true flaring region wasn't tracked/segmented into the
        bag, a harp_id numbering mismatch, or genuine catalog incompleteness.
    """
    ks = sorted(set(ks))
    hits = {k: 0 for k in ks}
    n_eval = 0
    n_skipped_no_attn = 0
    n_skipped_out_of_catalog_coverage = 0
    n_skipped_ar_not_in_bag = 0

    pred_groups = ("global_TP", "global_FN")
    hits_by_pred = {g: {k: 0 for k in ks} for g in pred_groups}
    n_eval_by_pred = {g: 0 for g in pred_groups}
    skipped_timestamps: list[dict] = []

    catalog_max_dt = catalog_df["flare_start"].max() if len(catalog_df) else None

    for timestamp, entry in attention.items():
        # Skip reasons/n_eval are only meaningful for positive-global-label timestamps
        # (only those can possibly have an AR-level flare match) -- negative-label
        # timestamps are excluded entirely, not counted under any skip reason.
        if not is_positive_global_label(entry.get("label")):
            continue

        method = entry.get("aggregation_method")
        if method not in ("abmil_attention", "CLS"):
            n_skipped_no_attn += 1
            skipped_timestamps.append({"timestamp": timestamp, "skip_reason": "no_attn", "sharp_nums": entry.get("sharp_nums")})
            continue

        sharp_nums = entry.get("sharp_nums") or []
        if not sharp_nums:
            n_skipped_ar_not_in_bag += 1
            skipped_timestamps.append({"timestamp": timestamp, "skip_reason": "ar_not_in_bag", "sharp_nums": sharp_nums})
            continue

        dt = _parse_timestamp_key(timestamp)
        window_end = dt + timedelta(hours=24)

        if catalog_max_dt is None or dt > catalog_max_dt:
            n_skipped_out_of_catalog_coverage += 1
            skipped_timestamps.append({"timestamp": timestamp, "skip_reason": "out_of_catalog_coverage", "sharp_nums": sharp_nums})
            continue

        hits_df = catalog_df[
            catalog_df["harp_id"].isin(sharp_nums)
            & (catalog_df["flare_start"] >= dt)
            & (catalog_df["flare_start"] < window_end)
        ]
        flaring_sharp_nums = set(hits_df["harp_id"].unique().tolist())
        if not flaring_sharp_nums:
            n_skipped_ar_not_in_bag += 1
            skipped_timestamps.append({"timestamp": timestamp, "skip_reason": "ar_not_in_bag", "sharp_nums": sharp_nums})
            continue

        try:
            values, _value_label = _attention_values(entry, layer, head)
        except ValueError:
            n_skipped_no_attn += 1
            skipped_timestamps.append({"timestamp": timestamp, "skip_reason": "no_attn", "sharp_nums": sharp_nums})
            continue

        logit = entry.get("logit")
        logit_val = float(np.atleast_1d(np.asarray(logit, dtype=float))[0]) if logit is not None else None
        pred_group = "global_TP" if (logit_val is not None and sigmoid(logit_val) >= 0.5) else "global_FN"

        n_eval += 1
        n_eval_by_pred[pred_group] += 1
        ranking = np.argsort(np.asarray(values))[::-1]  # descending attention
        ranked_sharp_nums = [sharp_nums[i] for i in ranking]
        for k in ks:
            if flaring_sharp_nums.intersection(ranked_sharp_nums[:k]):
                hits[k] += 1
                hits_by_pred[pred_group][k] += 1

    return {
        "n_eval": n_eval,
        "hits": hits,
        "n_eval_by_pred": n_eval_by_pred,
        "hits_by_pred": hits_by_pred,
        "n_skipped_no_attn": n_skipped_no_attn,
        "n_skipped_out_of_catalog_coverage": n_skipped_out_of_catalog_coverage,
        "n_skipped_ar_not_in_bag": n_skipped_ar_not_in_bag,
        "skipped_timestamps": skipped_timestamps,
    }


def _print_topk_line(prefix: str, hits: dict[int, int], n_eval: int) -> None:
    for k, n_hit in hits.items():
        pct = 100.0 * n_hit / n_eval if n_eval else float("nan")
        print(f"{prefix}top-{k}: {n_hit}/{n_eval} ({pct:.1f}%)")


def analyze_topk_accuracy(
    attention: dict, catalog_df: pd.DataFrame, layer: int | None, head: int | None, ks: list[int],
    out_dir: Path | None = None,
) -> None:
    stats = collect_topk_stats(attention, catalog_df, layer, head, ks)
    print("\n--- Top-k attention accuracy (does the flaring AR rank in the top-k?) ---")
    print(f"Timestamps evaluated (>=1 AR with a matched M+ flare in the next 24h): {stats['n_eval']}")
    if stats["n_skipped_no_attn"]:
        print(f"  skipped {stats['n_skipped_no_attn']} with no per-AR attention (mean/max aggregation)")
    if stats["n_skipped_out_of_catalog_coverage"]:
        print(
            f"  skipped {stats['n_skipped_out_of_catalog_coverage']} with the window start past the "
            "per-AR catalog's coverage (no AR-level match is possible regardless of bag membership)"
        )
    if stats["n_skipped_ar_not_in_bag"]:
        print(
            f"  skipped {stats['n_skipped_ar_not_in_bag']} within catalog coverage but with no bag AR "
            "matching a flaring harp_id in the next 24h"
        )

    if out_dir is not None and stats["skipped_timestamps"]:
        skipped_df = pd.DataFrame(stats["skipped_timestamps"])
        out_path = out_dir / "topk_skipped_timestamps.csv"
        out_dir.mkdir(parents=True, exist_ok=True)
        skipped_df.to_csv(out_path, index=False)
        print(f"Saved {len(skipped_df)} skipped timestamp(s) -> {out_path}")

    print("Overall:")
    _print_topk_line("  ", stats["hits"], stats["n_eval"])

    print(
        "\nSplit by the model's global prediction on these (all actual-positive) timestamps "
        "-- correctly predicted positive (global_TP) vs. missed (global_FN):"
    )
    for group in ("global_TP", "global_FN"):
        print(f"  {group} (n={stats['n_eval_by_pred'][group]}):")
        _print_topk_line("    ", stats["hits_by_pred"][group], stats["n_eval_by_pred"][group])


_FLARING_AR_ATTENTION_SCHEMES: dict[str, tuple[str, callable, str, list[tuple[float, str]]]] = {
    "raw": ("raw attention weight", lambda values, n_ars: values, "Attention weight (raw)", []),
    "bag_size": (
        "normalized by uniform weight (1/N)", _normalize_bag_size,
        "Attention weight (relative to uniform 1/N)", [(1.0, "Uniform attention (1/N)")],
    ),
    "max": (
        "normalized by this timestamp's max value", _normalize_max,
        "Attention weight (relative to this timestamp's max)", [(1.0, "Max attention this timestamp")],
    ),
}


def collect_flaring_vs_nonflaring_attention(
    attention: dict, confirmed_catalog_df: pd.DataFrame, layer: int | None, head: int | None,
) -> dict[str, dict[str, np.ndarray]]:
    """Pool per-AR attention weights into "flaring" vs "non-flaring" buckets, under
    three normalization schemes (see _FLARING_AR_ATTENTION_SCHEMES). One datapoint per
    (timestamp, AR) pair -- every visible AR in every eligible timestamp contributes
    its own attention weight, labeled by its OWN next-24h outcome (not by the
    timestamp's aggregated/global label):

      - "flaring":     this AR's harp_id has a per-AR flare CONFIRMED against the
                        global catalog (`confirmed_catalog_df`, i.e. the intersection
                        of the global XRS catalog and the per-AR SWAN catalog within
                        +-1h) with flare_start in [timestamp, timestamp+24h).
      - "nonflaring":   every other visible AR in that same (multi-AR) bag.

    Two exclusions:
      - Single-AR bags -- their attention weight is trivially 1.0 (softmax over one
        element) regardless of the model.
      - Timestamps at/after FLARE_CATALOG_CUTOFF -- the confirmed catalog has no
        coverage there, so an AR's absence from it wouldn't mean "did not flare",
        only "unknown"; including those would silently mislabel them "nonflaring".
    """
    buckets = {name: {"flaring": [], "nonflaring": []} for name in _FLARING_AR_ATTENTION_SCHEMES}

    n_skipped_no_attn = 0
    n_skipped_single_ar = 0
    n_skipped_out_of_catalog_coverage = 0
    n_timestamps_used = 0

    for timestamp, entry in attention.items():
        method = entry.get("aggregation_method")
        sharp_nums = entry.get("sharp_nums") or []
        if method not in ("abmil_attention", "CLS") or not sharp_nums:
            n_skipped_no_attn += 1
            continue

        n_ars = len(sharp_nums)
        if n_ars <= 1:
            n_skipped_single_ar += 1
            continue

        dt = _parse_timestamp_key(timestamp)
        if dt >= FLARE_CATALOG_CUTOFF:
            n_skipped_out_of_catalog_coverage += 1
            continue
        window_end = dt + timedelta(hours=24)

        hits_df = confirmed_catalog_df[
            confirmed_catalog_df["harp_id"].isin(sharp_nums)
            & (confirmed_catalog_df["flare_start"] >= dt)
            & (confirmed_catalog_df["flare_start"] < window_end)
        ]
        flaring_sharp_nums = set(hits_df["harp_id"].unique().tolist())

        try:
            values, _value_label = _attention_values(entry, layer, head)
        except ValueError:
            n_skipped_no_attn += 1
            continue
        values = np.asarray(values, dtype=float)

        n_timestamps_used += 1
        for scheme_name, (_title, transform, _xlabel, _ref_lines) in _FLARING_AR_ATTENTION_SCHEMES.items():
            transformed = transform(values, n_ars)
            if transformed is None:
                continue
            for sharp_num, val in zip(sharp_nums, transformed):
                bucket = "flaring" if sharp_num in flaring_sharp_nums else "nonflaring"
                buckets[scheme_name][bucket].append(float(val))

    print(f"Timestamps: {len(attention)} total, {n_timestamps_used} used")
    if n_skipped_no_attn:
        print(f"  skipped {n_skipped_no_attn} with no per-AR attention (mean/max aggregation) or empty bag")
    if n_skipped_single_ar:
        print(f"  skipped {n_skipped_single_ar} single-AR bags (trivial attention weight = 1.0)")
    if n_skipped_out_of_catalog_coverage:
        print(
            f"  skipped {n_skipped_out_of_catalog_coverage} at/after {FLARE_CATALOG_CUTOFF.date()} "
            "(outside the confirmed catalog's coverage)"
        )

    return {name: {key: np.asarray(vals) for key, vals in d.items()} for name, d in buckets.items()}


def analyze_flaring_ar_attention(
    attention: dict, confirmed_catalog_df: pd.DataFrame, layer: int | None, head: int | None,
    plot: bool = False, bins: int = 60, out_dir: Path | None = None,
) -> None:
    """Per-AR attention weight, split into the AR that actually flares within the
    next 24h vs. every other (non-flaring) AR in the same bag -- see
    collect_flaring_vs_nonflaring_attention for the exact filtering conditions."""
    stats = collect_flaring_vs_nonflaring_attention(attention, confirmed_catalog_df, layer, head)

    for scheme_name, (title_fragment, _transform, xlabel, ref_lines) in _FLARING_AR_ATTENTION_SCHEMES.items():
        flaring = stats[scheme_name]["flaring"]
        nonflaring = stats[scheme_name]["nonflaring"]
        print(f"\n--- Attention weight, flaring vs. non-flaring AR ({title_fragment}) ---")
        print_stats("Flaring AR", flaring)
        print_stats("Non-flaring AR (same bag)", nonflaring)

        if plot and out_dir is not None:
            out_path = _plot_grouped_histogram(
                [("Non-flaring AR", nonflaring, _NONFLARING_COLOR), ("Flaring AR", flaring, _FLARING_COLOR)],
                f"Attention weight: flaring vs. non-flaring AR ({title_fragment})", bins,
                out_dir / f"attention_flaring_vs_nonflaring_{scheme_name}.png", xlabel, ref_lines=ref_lines,
            )
            if out_path:
                print(f"Saved flaring_vs_nonflaring {scheme_name} histogram -> {out_path}")


def collect_confusion_matrix(attention: dict, layer: int | None = None, head: int | None = None) -> dict:
    """Task (c): confusion matrix of the global label vs. sigmoid(logit) >= 0.5.
    Also collects the raw probs/labels so TSS/HSS can be computed via
    training.metrics._binary_metrics_from_probs (the same function the training
    pipeline itself uses).

    Restricted to the same eligible timestamps as collect_uniformity_stats_by_confusion
    (per-AR attention weights accessible -- aggregation_method in {abmil_attention, CLS}
    -- and a multi-AR bag), so the TP/FP/TN/FN counts here match the attention-weight-range
    breakdown exactly instead of also including single-AR bags / mean-max-pooling runs that
    have no per-AR attention to show."""
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    n_skipped = 0
    probs: list[float] = []
    labels: list[float] = []
    for _timestamp, entry in attention.items():
        actual = is_positive_global_label(entry.get("label"))
        logit = entry.get("logit")
        if actual is None or logit is None:
            n_skipped += 1
            continue
        method = entry.get("aggregation_method")
        if method not in ("abmil_attention", "CLS"):
            n_skipped += 1
            continue
        try:
            values, _value_label = _attention_values(entry, layer, head)
        except ValueError:
            n_skipped += 1
            continue
        if np.asarray(values).size <= 1:
            n_skipped += 1
            continue
        logit_val = float(np.atleast_1d(np.asarray(logit, dtype=float))[0])
        prob = sigmoid(logit_val)
        predicted = prob >= 0.5
        if actual and predicted:
            counts["tp"] += 1
        elif actual and not predicted:
            counts["fn"] += 1
        elif not actual and predicted:
            counts["fp"] += 1
        else:
            counts["tn"] += 1
        probs.append(prob)
        labels.append(1.0 if actual else 0.0)
    counts["n_skipped"] = n_skipped
    counts["probs"] = probs
    counts["labels"] = labels
    return counts


def analyze_confusion_matrix(attention: dict, layer: int | None = None, head: int | None = None) -> None:
    counts = collect_confusion_matrix(attention, layer, head)
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    total = tp + fp + tn + fn
    print("\n--- Confusion matrix (global label vs. sigmoid(logit) >= 0.5), restricted to timestamps with per-AR attention (multi-AR bag) ---")
    if counts["n_skipped"]:
        print(f"  skipped {counts['n_skipped']} timestamps with no label/logit, no per-AR attention, or a single-AR bag")
    print(f"{'':>14}predicted +  predicted -")
    print(f"{'actual +':>12}  {tp:>9}  {fn:>11}")
    print(f"{'actual -':>12}  {fp:>9}  {tn:>11}")
    if total:
        accuracy = (tp + tn) / total
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        print(f"n={total}  accuracy={accuracy:.4f}  precision={precision:.4f}  recall={recall:.4f}")

        metrics = _binary_metrics_from_probs(counts["probs"], counts["labels"], threshold=0.5)
        print(f"TSS={metrics['tss']:.4f}  HSS={metrics['hss']:.4f}")


def main() -> int:
    args = parse_args()

    if args.task == "multi_flare_2017":
        analyze_multi_flare_2017(Path(args.total_csv), Path(args.per_ar_catalog))
        return 0

    if args.run_dir is None:
        raise ValueError(f"--run_dir is required for --task {args.task}")
    run_dir = Path(args.run_dir)
    attention_path = find_attention_file(run_dir, args.attention_file)
    print(f"Loading {attention_path}")
    attention = torch.load(attention_path, weights_only=False)

    out_dir = Path(args.out_dir) if args.out_dir is not None else run_dir / "attention"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --task all always saves every histogram, regardless of --plot -- --plot only
    # controls plotting for a single-task run.
    plot = True if args.task == "all" else args.plot

    if args.task in ("attention_distribution", "all"):
        analyze_attention_distribution(
            attention, args.layer, args.head,
            plot=plot, bins=args.bins, out_dir=out_dir,
        )
    elif args.task == "sequence_length":
        analyze_sequence_length(attention)
    if args.task in ("topk_accuracy", "all"):
        catalog_df = load_raw_per_ar_catalog(Path(args.per_ar_catalog))
        analyze_topk_accuracy(attention, catalog_df, args.layer, args.head, args.ks, out_dir=out_dir)
    if args.task in ("confusion_matrix", "all"):
        analyze_confusion_matrix(attention, args.layer, args.head)
    if args.task in ("uniformity_by_confusion", "all"):
        analyze_uniformity_by_confusion(
            attention, args.layer, args.head,
            plot=plot, bins=args.bins, out_dir=out_dir,
        )
    if args.task in ("flaring_ar_attention", "all"):
        confirmed_catalog_df = _load_flare_catalog(Path(args.flare_catalog))
        analyze_flaring_ar_attention(
            attention, confirmed_catalog_df, args.layer, args.head,
            plot=plot, bins=args.bins, out_dir=out_dir,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

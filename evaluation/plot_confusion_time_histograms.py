"""Histogram, over time, of validation-set timestamps in each confusion-matrix category.

Loads the whole attention.pt file produced by evaluation/extract_attention.py
(same file evaluation/plot_attention.py and plot_attention_histograms.py read),
classifies every timestamp as TP/FP/TN/FN by thresholding sigmoid(logit) at
--threshold against the true label, and plots one time histogram per category
(TP, FP, TN, FN) over the full validation-set timeframe.

Also plots a second figure with a plain histogram over the true labels
(Positive = TP+FN, Negative = FP+TN) over the same timeframe, showing the
underlying class balance independent of model predictions.

Example
-------
    uv run python evaluation/plot_confusion_time_histograms.py \\
        --run_dir $BZ_EXPERIMENTS_ROOT/mil/fixed_size_images/resnet18/flare_MIL_undersampling_abmil_from_scratch_till_2017_val_2018/
"""

from __future__ import annotations

import argparse
import sys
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

from surya.utils.visualization_utils import str_to_datetime  # noqa: E402
from evaluation.plot_attention_histograms import find_attention_file, is_positive_global_label  # noqa: E402

CATEGORIES = ("TP", "FP", "TN", "FN")
CATEGORY_COLORS = {"TP": "tab:green", "FP": "tab:red", "TN": "tab:blue", "FN": "tab:orange"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="Run dir containing attention/*.pt")
    parser.add_argument(
        "--attention_file", default=None,
        help="Explicit path to the attention .pt file. Default: looks for "
             "<run_dir>/attention/val_attention.pt, then <run_dir>/attention/attention.pt.",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for the positive class")
    parser.add_argument("--bins", type=int, default=40, help="Number of time bins per histogram")
    parser.add_argument("-o", "--output", default=None, help="Output path for the TP/FP/TN/FN figure")
    parser.add_argument(
        "--label_output", default=None,
        help="Output path for the true-label (Positive/Negative) figure",
    )
    parser.add_argument(
        "--fp_csv", default=None,
        help="Output path for the CSV of FP timestamps (default: <run_dir>/attention/fp_timestamps.csv)",
    )
    return parser.parse_args()


def _parse_timestamp(timestamp: str):
    try:
        return str_to_datetime(str(timestamp))
    except ValueError:
        return pd.to_datetime(timestamp).to_pydatetime()


def classify_entry(entry: dict, threshold: float) -> tuple[str, float] | tuple[None, None]:
    """Return (category, max_prob) for one attention entry -- category is
    "TP"/"FP"/"TN"/"FN", or None if unlabeled.

    Mirrors plot_attention_histograms.is_positive_global_label: a multi-component
    label/logit (e.g. Bz_bidir's [neg, pos]) counts as positive if any component
    is positive.
    """
    actual = is_positive_global_label(entry.get("label"))
    if actual is None:
        return None, None
    logit = entry.get("logit")
    if logit is None:
        return None, None
    probs = 1.0 / (1.0 + np.exp(-np.atleast_1d(np.asarray(logit, dtype=float))))
    max_prob = float(probs.max())
    predicted = max_prob >= threshold

    if actual and predicted:
        return "TP", max_prob
    if actual and not predicted:
        return "FN", max_prob
    if not actual and predicted:
        return "FP", max_prob
    return "TN", max_prob


def collect_category_records(attention: dict, threshold: float) -> dict[str, list[dict]]:
    """Per category, a list of {timestamp, datetime, label, logit, prob} records."""
    records: dict[str, list[dict]] = {cat: [] for cat in CATEGORIES}
    n_skipped_unlabeled = 0
    for timestamp, entry in attention.items():
        category, prob = classify_entry(entry, threshold)
        if category is None:
            n_skipped_unlabeled += 1
            continue
        records[category].append({
            "timestamp": timestamp,
            "datetime": _parse_timestamp(timestamp),
            "label": entry.get("label"),
            "logit": entry.get("logit"),
            "prob": prob,
        })

    print(f"Timestamps: {len(attention)} total")
    if n_skipped_unlabeled:
        print(f"  skipped {n_skipped_unlabeled} with no label/logit")
    for cat in CATEGORIES:
        print(f"  {cat}: n={len(records[cat])}")
    return records


def category_time_buckets(records: dict[str, list[dict]]) -> dict[str, list]:
    return {cat: [r["datetime"] for r in cat_records] for cat, cat_records in records.items()}


def save_category_csv(records: list[dict], out_path: Path) -> Path:
    df = pd.DataFrame(records).sort_values("datetime")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path


def plot_category_time_histograms(buckets: dict[str, list], bins: int, out_path: Path) -> Path:
    all_times = [t for cat_times in buckets.values() for t in cat_times]
    t_min, t_max = min(all_times), max(all_times)
    bin_edges = pd.date_range(t_min, t_max, periods=bins + 1)

    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    for ax, cat in zip(axes, CATEGORIES):
        times = buckets[cat]
        ax.hist(times, bins=bin_edges, color=CATEGORY_COLORS[cat], edgecolor="black", linewidth=0.3)
        ax.set_ylabel("count")
        ax.set_title(f"{cat} (n={len(times)})")
        ax.grid(axis="y", alpha=0.3)
    axes[-1].set_xlabel("time")
    fig.autofmt_xdate()
    fig.suptitle("Confusion-matrix category counts over time (validation set)")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def label_timestamps_from_buckets(buckets: dict[str, list]) -> dict[str, list]:
    """Derive true-label buckets from the TP/FP/TN/FN buckets: Positive = TP+FN
    (actual==1 regardless of prediction), Negative = FP+TN (actual==0)."""
    return {
        "Positive": buckets["TP"] + buckets["FN"],
        "Negative": buckets["FP"] + buckets["TN"],
    }


def plot_label_time_histogram(label_buckets: dict[str, list], bins: int, out_path: Path) -> Path:
    all_times = [t for times in label_buckets.values() for t in times]
    t_min, t_max = min(all_times), max(all_times)
    bin_edges = pd.date_range(t_min, t_max, periods=bins + 1)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    colors = {"Positive": "tab:red", "Negative": "tab:blue"}
    for ax, name in zip(axes, ("Positive", "Negative")):
        times = label_buckets[name]
        ax.hist(times, bins=bin_edges, color=colors[name], edgecolor="black", linewidth=0.3)
        ax.set_ylabel("count")
        ax.set_title(f"{name} (n={len(times)})")
        ax.grid(axis="y", alpha=0.3)
    axes[-1].set_xlabel("time")
    fig.autofmt_xdate()
    fig.suptitle("True-label counts over time (validation set)")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir)

    attention_path = find_attention_file(run_dir, args.attention_file)
    print(f"Loading {attention_path}")
    attention = torch.load(attention_path, weights_only=False)

    records = collect_category_records(attention, args.threshold)
    buckets = category_time_buckets(records)

    fp_csv_path = Path(args.fp_csv) if args.fp_csv else run_dir / "attention" / "fp_timestamps.csv"
    save_category_csv(records["FP"], fp_csv_path)
    print(f"Saved -> {fp_csv_path}")

    out_path = Path(args.output) if args.output else run_dir / "attention" / "confusion_category_time_histograms.png"
    plot_category_time_histograms(buckets, args.bins, out_path)
    print(f"Saved -> {out_path}")

    label_buckets = label_timestamps_from_buckets(buckets)
    label_out_path = (
        Path(args.label_output) if args.label_output
        else run_dir / "attention" / "true_label_time_histogram.png"
    )
    plot_label_time_histogram(label_buckets, args.bins, label_out_path)
    print(f"Saved -> {label_out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

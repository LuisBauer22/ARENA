"""Plot histograms of per-AR attention weights, split by global (per-timestamp) label.

Unlike evaluation/plot_attention.py (which renders one full-disk frame per
timestamp), this script loads the *entire* attention.pt file produced by
evaluation/extract_attention.py, pools every per-AR attention value across all
timestamps, and reports/plots the distribution separately for timestamps with
a positive vs. negative global label.

Each timestamp's attention values (`abmil_weights` or the CLS<->AR Q·K score,
depending on `aggregation_method`) are normalized the same way as
plot_attention.py's `compute_plot_values`: multiplied by the bag size N so
that "uniform attention" always corresponds to 1.0, regardless of how many
ARs were on disk at that timestamp. This makes weights comparable across
timestamps with different numbers of regions/tokens.

Example
-------
    uv run python evaluation/plot_attention_histograms.py \\
        --run_dir $BZ_EXPERIMENTS_ROOT/.../flare_MIL_.../
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.plot_attention import _attention_values, compute_plot_values  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="Run dir containing attention/*.pt")
    parser.add_argument(
        "--attention_file", default=None,
        help="Explicit path to the attention .pt file. Default: looks for "
             "<run_dir>/attention/val_attention.pt, then <run_dir>/attention/attention.pt.",
    )
    parser.add_argument("--layer", type=int, default=None, help="Self-attn layer index to use (default: mean over all layers)")
    parser.add_argument("--head", type=int, default=None, help="Self-attn head index to use (default: mean over all heads)")
    parser.add_argument("--bins", type=int, default=60)
    parser.add_argument("-o", "--output", default=None)
    return parser.parse_args()


def find_attention_file(run_dir: Path, explicit: str | None) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found.")
        return path

    candidates = [
        run_dir / "attention" / "val_attention.pt",
        run_dir / "attention" / "attention.pt",
    ]
    for path in candidates:
        if path.exists():
            return path

    attn_dir = run_dir / "attention"
    if attn_dir.is_dir():
        pt_files = sorted(attn_dir.glob("*.pt"))
        if pt_files:
            return pt_files[0]

    raise FileNotFoundError(
        f"No attention .pt file found under {attn_dir} — run evaluation/extract_attention.py first."
    )


def is_positive_global_label(label) -> bool | None:
    """`entry["label"]` is the global (whole-timestamp) label: a scalar for
    binary flare/CME tasks, or a 2-element [neg_bz, pos_bz] vector for
    Bz_bidir. Positive iff any component is 1. Returns None if unlabeled."""
    if label is None:
        return None
    values = np.atleast_1d(np.asarray(label, dtype=float))
    return bool((values == 1).any())


def collect_attention_stats(
    attention: dict, layer: int | None, head: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool normalized per-AR attention weights across all timestamps, split by
    global label. Returns (positive_values, negative_values)."""
    positive_values: list[float] = []
    negative_values: list[float] = []
    n_skipped_no_attn = 0
    n_skipped_unlabeled = 0
    n_skipped_empty = 0
    n_skipped_single_ar = 0

    for timestamp, entry in attention.items():
        method = entry.get("aggregation_method")
        if method not in ("abmil_attention", "CLS"):
            n_skipped_no_attn += 1
            continue

        is_positive = is_positive_global_label(entry.get("label"))
        if is_positive is None:
            n_skipped_unlabeled += 1
            continue

        try:
            values, value_label = _attention_values(entry, layer, head)
        except ValueError:
            n_skipped_no_attn += 1
            continue

        n_ars = len(values)
        if n_ars == 0:
            n_skipped_empty += 1
            continue
        if n_ars == 1:
            # A single-AR bag's attention weight is trivially 1.0 (softmax over one
            # element) regardless of the model, so it contributes a meaningless spike
            # to every normalization scheme -- skip it rather than let it inflate the
            # "concentrated attention" end of the distribution.
            n_skipped_single_ar += 1
            continue

        plot_values, _ = compute_plot_values(values, value_label, entry, n_ars)
        bucket = positive_values if is_positive else negative_values
        bucket.extend(np.asarray(plot_values).tolist())

    print(f"Timestamps: {len(attention)} total")
    if n_skipped_no_attn:
        print(f"  skipped {n_skipped_no_attn} with no per-AR attention (mean/max aggregation)")
    if n_skipped_unlabeled:
        print(f"  skipped {n_skipped_unlabeled} with no global label")
    if n_skipped_empty:
        print(f"  skipped {n_skipped_empty} with an empty AR bag")
    if n_skipped_single_ar:
        print(f"  skipped {n_skipped_single_ar} with a single-AR bag (trivial attention weight = 1.0)")

    return np.asarray(positive_values), np.asarray(negative_values)


def print_stats(name: str, values: np.ndarray) -> None:
    if values.size == 0:
        print(f"{name}: no values")
        return
    print(
        f"{name}: n={values.size}  mean={values.mean():.4f}  std={values.std():.4f}  "
        f"median={np.median(values):.4f}  min={values.min():.4f}  max={values.max():.4f}"
    )


def plot_histograms(
    positive_values: np.ndarray, negative_values: np.ndarray, bins: int, out_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))

    all_values = np.concatenate([v for v in (positive_values, negative_values) if v.size > 0])
    bin_edges = np.histogram_bin_edges(all_values, bins=bins)

    if negative_values.size > 0:
        ax.hist(
            negative_values, bins=bin_edges, density=True, alpha=0.5,
            color="tab:blue", label=f"Negative (n={negative_values.size})",
        )
    if positive_values.size > 0:
        ax.hist(
            positive_values, bins=bin_edges, density=True, alpha=0.5,
            color="tab:red", label=f"Positive (n={positive_values.size})",
        )

    ax.axvline(1.0, color="black", linestyle="--", linewidth=1, label="Uniform attention (1/N)")
    ax.set_xlabel("Attention weight (relative to uniform 1/N)")
    ax.set_ylabel("Density")
    ax.set_title("Per-AR attention weight distribution by global label")
    ax.legend()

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

    positive_values, negative_values = collect_attention_stats(attention, args.layer, args.head)
    print_stats("Positive", positive_values)
    print_stats("Negative", negative_values)

    out_path = Path(args.output) if args.output else run_dir / "attention" / "attention_histogram.png"
    plot_histograms(positive_values, negative_values, args.bins, out_path)
    print(f"Saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

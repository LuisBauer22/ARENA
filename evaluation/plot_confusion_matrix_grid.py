"""Plot a grid of 2x2 confusion matrix heatmaps (rows: aggregation method,
columns: validation month pair) from the per-run CSVs produced by
confusion_matrix_from_predictions.py, for a quick overview across runs.

Each cell is normalized per actual class (row-normalized: TN/TP as a
fraction of that run's actual-negative/actual-positive count) so cells are
comparable despite the runs having different class balances; raw counts are
annotated alongside the percentage.

Usage:
    <venv>/bin/python evaluation/plot_confusion_matrix_grid.py <confusion_matrix_dir> [--output grid.png]
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

MONTH_PAIR_ORDER = ["jan_feb", "march_april", "may_june", "july_august", "september_october"]
MONTH_PAIR_LABELS = {
    "jan_feb": "Jan–Feb",
    "march_april": "Mar–Apr",
    "may_june": "May–Jun",
    "july_august": "Jul–Aug",
    "september_october": "Sep–Oct",
}
MONTH_PAIR_PATTERN = re.compile(
    r"(?i)(january_february|jan_febr?|march_april|may_june|july_august|september_october)"
)
AGGREGATION_ORDER = ["abmil", "self_attn_CLS"]
AGGREGATION_LABELS = {"abmil": "ABMIL attention", "self_attn_CLS": "Self-attn CLS"}
AGGREGATION_PATTERNS = [
    ("self_attn_CLS", re.compile(r"self_attn_CLS", re.IGNORECASE)),
    ("abmil", re.compile(r"abmil", re.IGNORECASE)),
]

# dataviz skill: sequential ramp, single hue (blue), light -> dark
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "sequential_blue",
    ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)


def parse_month_pair(name: str) -> str:
    m = MONTH_PAIR_PATTERN.search(name)
    if m is None:
        return "unknown"
    text = m.group(0).lower()
    return "jan_feb" if text.startswith("jan") else text


def parse_aggregation_method(name: str) -> str:
    for label, pattern in AGGREGATION_PATTERNS:
        if pattern.search(name):
            return label
    return "unknown"


def load_runs(cm_dir: Path) -> pd.DataFrame:
    csv_paths = sorted(cm_dir.glob("*_confusion_matrix.csv"))
    rows = []
    for csv_path in csv_paths:
        run_name = csv_path.name.removesuffix("_confusion_matrix.csv")
        cm = pd.read_csv(csv_path, index_col=0)
        rows.append({
            "run_name": run_name,
            "aggregation_method": parse_aggregation_method(run_name),
            "val_month_pair": parse_month_pair(run_name),
            "tn": int(cm.loc["actual_negative", "predicted_negative"]),
            "fp": int(cm.loc["actual_negative", "predicted_positive"]),
            "fn": int(cm.loc["actual_positive", "predicted_negative"]),
            "tp": int(cm.loc["actual_positive", "predicted_positive"]),
        })
    return pd.DataFrame(rows)


def plot_grid(runs: pd.DataFrame, output_path: Path, title: str | None = None) -> None:
    methods = [m for m in AGGREGATION_ORDER if m in runs["aggregation_method"].unique()]
    methods += sorted(set(runs["aggregation_method"]) - set(methods))
    months = [m for m in MONTH_PAIR_ORDER if m in runs["val_month_pair"].unique()]
    months += sorted(set(runs["val_month_pair"]) - set(months))

    n_rows, n_cols = len(methods), len(months)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(2.6 * n_cols, 2.9 * n_rows), squeeze=False,
    )

    tick_labels = ["Actual pos", "Actual neg"]
    pred_labels = ["Pred pos", "Pred neg"]

    for i, method in enumerate(methods):
        for j, month in enumerate(months):
            ax = axes[i][j]
            match = runs[(runs["aggregation_method"] == method) & (runs["val_month_pair"] == month)]
            if match.empty:
                ax.set_facecolor("#f0efec")
                ax.text(0.5, 0.5, "missing", ha="center", va="center", color="#6b6b68", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            else:
                row = match.iloc[0]
                # top-left=TP, top-right=FN, bottom-left=FP, bottom-right=TN
                counts = np.array([[row["tp"], row["fn"]], [row["fp"], row["tn"]]])
                totals = counts.sum(axis=1, keepdims=True)
                fractions = counts / totals

                ax.imshow(fractions, cmap=SEQUENTIAL_BLUE, vmin=0, vmax=1, aspect="equal")
                for r in range(2):
                    for c in range(2):
                        frac = fractions[r, c]
                        text_color = "white" if frac > 0.6 else "#1a1a19"
                        ax.text(
                            c, r, f"{counts[r, c]:,}\n{frac * 100:.1f}%",
                            ha="center", va="center", fontsize=8.5, color=text_color,
                        )
                ax.set_xticks([0, 1])
                ax.set_yticks([0, 1])
                for spine in ax.spines.values():
                    spine.set_visible(False)

            if i == 0:
                ax.set_title(MONTH_PAIR_LABELS.get(month, month), fontsize=11, color="#1a1a19", pad=10)
            if j == 0:
                ax.set_ylabel(AGGREGATION_LABELS.get(method, method), fontsize=11, color="#1a1a19")

            if i == n_rows - 1 and not match.empty:
                ax.set_xticklabels(pred_labels, fontsize=8, color="#4a4a48")
            else:
                ax.set_xticklabels([])
            if j == 0 and not match.empty:
                ax.set_yticklabels(tick_labels, fontsize=8, color="#4a4a48")
            else:
                ax.set_yticklabels([])
            ax.tick_params(length=0)

    fig.suptitle(
        title or (
            "Test-set confusion matrices by aggregation method and validation month pair\n"
            "(cell color/% = row-normalized, i.e. fraction of each actual class)"
        ),
        fontsize=12, color="#1a1a19", y=0.995,
    )

    sm = plt.cm.ScalarMappable(cmap=SEQUENTIAL_BLUE, norm=plt.Normalize(vmin=0, vmax=1))
    cbar = fig.colorbar(sm, ax=axes, orientation="vertical", fraction=0.02, pad=0.02)
    cbar.set_label("Fraction of actual class", fontsize=9, color="#4a4a48")
    cbar.ax.tick_params(labelsize=8, length=0)

    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved confusion matrix grid to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confusion_matrix_dir", type=Path, help="Directory containing *_confusion_matrix.csv files")
    parser.add_argument("--output", type=Path, default=None, help="Output image path (default: <dir>/confusion_matrix_grid.png)")
    parser.add_argument("--title", type=str, default=None, help="Override the default figure suptitle")
    args = parser.parse_args()

    cm_dir = args.confusion_matrix_dir.resolve()
    runs = load_runs(cm_dir)
    if runs.empty:
        print(f"WARNING: no *_confusion_matrix.csv files found in {cm_dir}")
        return

    output_path = args.output.resolve() if args.output is not None else cm_dir / "confusion_matrix_grid.png"
    plot_grid(runs, output_path, title=args.title)


if __name__ == "__main__":
    main()

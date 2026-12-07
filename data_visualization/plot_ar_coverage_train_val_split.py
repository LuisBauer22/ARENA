"""Bar chart: M/X-class flares per year vs. per-AR flare-label coverage.

Shows why the current flare-prediction run trains on 2010-2016 (weak
supervision, per-AR label coverage not required) and validates only on the
subset of 2017 flares that are covered by per-AR labels (SWAN) -- proper
per-AR evaluation needs the label, training does not. 2018-2024 have no
per-AR label coverage at all and are unused.

Run with: uv run python data_visualization/plot_ar_coverage_train_val_split.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

FLARE_DIR = Path(__file__).resolve().parent.parent / "data" / "Flare_dataset" / "full_disk_dataset"
TOTAL_CSV = FLARE_DIR / "NOAA_XRS_MX_flares_start_times_and_class.csv"
NOT_COVERED_CSV = FLARE_DIR / "NOAA_XRS_MX_flares_not_covered_by_perAR_labels_1h.csv"

TRAIN_YEARS = range(2010, 2017)
VAL_YEAR = 2017

TRAIN = "#2a78d6"
VAL = "#eb6834"
NOLABEL = "#c3c2b7"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"
PAGE = "#f9f9f7"

OUT_PATH = Path(__file__).resolve().parent / "ar_coverage_train_val_split.png"


def load_year_counts():
    total = pd.read_csv(TOTAL_CSV)
    not_covered = pd.read_csv(NOT_COVERED_CSV)
    total["Flare_Start_Time"] = pd.to_datetime(total["Flare_Start_Time"], format="mixed", errors="coerce")
    not_covered["Flare_Start_Time"] = pd.to_datetime(not_covered["Flare_Start_Time"], format="mixed", errors="coerce")
    total["year"] = total["Flare_Start_Time"].dt.year
    not_covered["year"] = not_covered["Flare_Start_Time"].dt.year

    total_by_year = total.groupby("year").size()
    not_covered_by_year = not_covered.groupby("year").size()

    years = range(total_by_year.index.min(), total_by_year.index.max() + 1)
    rows = []
    for year in years:
        year_total = int(total_by_year.get(year, 0))
        year_not_covered = int(not_covered_by_year.get(year, 0))
        year_covered = year_total - year_not_covered
        if year in TRAIN_YEARS:
            role = "train"
        elif year == VAL_YEAR:
            role = "val"
        else:
            role = "none"
        rows.append((year, year_total, year_covered, role))
    return rows


def plot(data):
    role_color = {"train": TRAIN, "val": VAL}

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(11.5, 5.9), dpi=200)
    fig.patch.set_facecolor(PAGE)
    ax.set_facecolor(SURFACE)

    years = [d[0] for d in data]
    totals = [d[1] for d in data]
    x = list(range(len(data)))
    bar_width = 0.68

    for xi, (year, total, covered, role) in zip(x, data):
        if role == "train":
            # weak supervision: all training-year flares are used regardless of per-AR coverage
            ax.add_patch(Rectangle((xi - bar_width / 2, 0), bar_width, total,
                                    facecolor=TRAIN, edgecolor="none", zorder=3))
        else:
            not_covered = total - covered
            if covered > 0:
                ax.add_patch(Rectangle((xi - bar_width / 2, 0), bar_width, covered,
                                        facecolor=role_color[role], edgecolor="none", zorder=3))
            if not_covered > 0:
                ax.add_patch(Rectangle((xi - bar_width / 2, covered), bar_width, not_covered,
                                        facecolor=NOLABEL, edgecolor="none", zorder=3))
        ax.text(xi, total + 14, str(total), ha="center", va="bottom",
                fontsize=11, color=TEXT_SECONDARY)

    max_total = max(totals)
    ax.set_xlim(-0.85, len(data) - 0.15)
    ax.set_ylim(0, max_total * 1.06)
    ax.set_xticks(x)
    ax.set_xticklabels(years, fontsize=12, color=TEXT_SECONDARY)
    ax.tick_params(axis="x", length=0)

    ax.yaxis.set_visible(True)
    yticks = list(range(0, int(max_total * 1.02) + 1, 200))
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticks, fontsize=11, color=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.axhline(0, color=BASELINE, linewidth=1, zorder=2)

    for spine in ax.spines.values():
        spine.set_visible(False)

    legend_items = [
        (TRAIN, "Train (2010–2016), weak supervision"),
        (VAL, "Validation (2017), covered by per-AR labels"),
        (NOLABEL, "No per-AR flare labels"),
    ]
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="none") for color, _ in legend_items]
    labels = [label for _, label in legend_items]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13),
              ncol=3, frameon=False, fontsize=11.5, labelcolor=TEXT_SECONDARY,
              handlelength=1.2, handleheight=1.2, columnspacing=1.4)

    fig.suptitle("M/X-class flares vs per-AR Flare label coverage, 2010–2024",
                 fontsize=17, fontweight="bold", color=TEXT_PRIMARY, x=0.07, y=0.99, ha="left")

    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.1)
    fig.savefig(OUT_PATH, facecolor=fig.get_facecolor())
    print("saved", OUT_PATH)


if __name__ == "__main__":
    plot(load_year_counts())

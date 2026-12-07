"""
Histogram of per-AR flare catalogue events per year, split into:
  - flares that have a flare from a DIFFERENT AR within a 24h window
  - flares that do not (isolated to their own AR within 24h)
Stacked so each year's bar sums to the total flare count for that year.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FLARE_CSV = Path("data/Flare_dataset/per_AR_dataset/all_flare_entries_SWAN_normalized.csv")
OUT_DIR = Path("data_visualization/Flare_statistics")
WINDOW = pd.Timedelta(hours=24)


def load_flares():
    df = pd.read_csv(FLARE_CSV, parse_dates=["flare_start"])
    return df.sort_values("flare_start").reset_index(drop=True)


def flag_cross_ar_overlap(df, window=WINDOW):
    """Mark each flare True if a flare from a different AR occurs within +/- window."""
    times = df["flare_start"].to_numpy()
    ars = df["noaa_ar"].to_numpy()
    n = len(df)
    overlap = [False] * n

    left = 0
    right = 0
    for i in range(n):
        t0 = times[i]
        while left < n and times[left] < t0 - window:
            left += 1
        while right < n and times[right] <= t0 + window:
            right += 1
        if any(ars[k] != ars[i] for k in range(left, right) if k != i):
            overlap[i] = True

    df = df.copy()
    df["cross_ar_overlap_24h"] = overlap
    return df


def plot_stacked_yearly_histogram(df, out_path):
    df = df.copy()
    df["year"] = df["flare_start"].dt.year

    counts = df.groupby(["year", "cross_ar_overlap_24h"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[False, True], fill_value=0)
    counts = counts.sort_index()

    fig, ax = plt.subplots(figsize=(10, 6))
    years = counts.index.astype(str)
    ax.bar(years, counts[False], label="No cross-AR flare within 24h", color="#4C72B0")
    ax.bar(
        years,
        counts[True],
        bottom=counts[False],
        label="Cross-AR flare within 24h",
        color="#DD8452",
    )

    for i, year in enumerate(counts.index):
        total = counts.loc[year, False] + counts.loc[year, True]
        ax.text(i, total + 1, str(total), ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Year")
    ax.set_ylabel("Number of flare events")
    ax.set_title("Per-AR flare events per year (SWAN catalogue), split by 24h cross-AR overlap")
    ax.legend()
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Saved histogram to {out_path}")


def main():
    df = load_flares()
    df = flag_cross_ar_overlap(df)

    n_overlap = df["cross_ar_overlap_24h"].sum()
    print(f"Total flares: {len(df)}")
    print(f"Flares with a cross-AR flare within 24h: {n_overlap} ({n_overlap / len(df):.1%})")

    plot_stacked_yearly_histogram(df, OUT_DIR / "cross_ar_flare_overlap_per_year.png")


if __name__ == "__main__":
    main()

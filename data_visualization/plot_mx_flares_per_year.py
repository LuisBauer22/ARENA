"""
Plot a histogram of M+ class (M and X) solar flare counts per year (2010-2024),
using the NOAA XRS flare start-time catalogue.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FULL_DISK_DIR = Path("data/Flare_dataset/full_disk_dataset")
NOAA_CSV = FULL_DISK_DIR / "NOAA_XRS_MX_flares_start_times_and_class.csv"
OUT_DIR = Path("data_visualization/Flare_statistics")


def load_flares():
    df = pd.read_csv(NOAA_CSV)
    df["Flare_Start_Time"] = pd.to_datetime(df["Flare_Start_Time"])
    return df


def plot_year_histogram(df, out_path):
    years = range(2010, 2025)
    counts = df["Flare_Start_Time"].dt.year.value_counts().reindex(years, fill_value=0)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(list(years), counts.values, color="#3B7DD8", alpha=0.85)
    ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_xticks(list(years))
    ax.set_xticklabels(list(years), rotation=45)
    ax.set_xlabel("Year")
    ax.set_ylabel("M+ flare count")
    ax.set_title("NOAA XRS M+ Class Flare Counts per Year (2010-2024)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_flares()
    print(f"rows: {len(df)}, date range: {df['Flare_Start_Time'].min()} -> {df['Flare_Start_Time'].max()}")
    plot_year_histogram(df, OUT_DIR / "mx_flares_per_year.png")


if __name__ == "__main__":
    main()

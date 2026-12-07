"""
Compare the Plutino-derived and NOAA-XRS M/X flare catalogues:
  - basic count/date-range/class-split statistics
  - timestamp cross-matching (nearest match within a tolerance window)
  - histograms of flare counts per year and per (aggregated) month, for both catalogues
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FULL_DISK_DIR = Path("data/Flare_dataset/full_disk_dataset")
PLUTINO_CSV = FULL_DISK_DIR / "Plutino" / "flare_fused_timestamp_fclass_2010_05__2024_12_MX.csv"
NOAA_CSV = FULL_DISK_DIR / "NOAA_XRS_MX_flares_start_times_and_class.csv"
OUT_DIR = Path("data_visualization/Flare_statistics")

MATCH_TOLERANCE = pd.Timedelta("5min")


def load_catalogues():
    plutino = pd.read_csv(PLUTINO_CSV)
    plutino["timestamp"] = pd.to_datetime(plutino["timestamp"])

    noaa = pd.read_csv(NOAA_CSV)
    noaa = noaa.rename(columns={"Flare_Start_Time": "timestamp", "Flare_Class": "fclass"})
    noaa["timestamp"] = pd.to_datetime(noaa["timestamp"])

    return plutino.sort_values("timestamp").reset_index(drop=True), noaa.sort_values(
        "timestamp"
    ).reset_index(drop=True)


def print_basic_stats(plutino, noaa):
    for name, df in [("Plutino", plutino), ("NOAA XRS", noaa)]:
        print(f"\n=== {name} ===")
        print(f"rows: {len(df)}")
        print(f"date range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
        print("class counts:")
        print(df["fclass"].str[0].value_counts())


def print_cross_match_stats(plutino, noaa):
    end = min(plutino["timestamp"].max(), noaa["timestamp"].max())
    start = max(plutino["timestamp"].min(), noaa["timestamp"].min())
    plu_common = plutino[(plutino["timestamp"] >= start) & (plutino["timestamp"] <= end)]
    noaa_common = noaa[(noaa["timestamp"] >= start) & (noaa["timestamp"] <= end)]

    print(f"\n=== Cross-match in common window {start} -> {end} ===")
    print(f"Plutino rows in window: {len(plu_common)}")
    print(f"NOAA rows in window: {len(noaa_common)}")

    merged = pd.merge_asof(
        plu_common.sort_values("timestamp"),
        noaa_common.sort_values("timestamp"),
        on="timestamp",
        direction="nearest",
        tolerance=MATCH_TOLERANCE,
        suffixes=("_plut", "_noaa"),
    )
    matched = merged["fclass_noaa"].notna()
    print(f"Plutino rows matched to NOAA within {MATCH_TOLERANCE}: {matched.sum()}/{len(plu_common)}")
    same_letter = (
        merged.loc[matched, "fclass_plut"].str[0] == merged.loc[matched, "fclass_noaa"].str[0]
    ).sum()
    print(f"same class letter among matched: {same_letter}/{matched.sum()}")

    merged_rev = pd.merge_asof(
        noaa_common.sort_values("timestamp"),
        plu_common.sort_values("timestamp"),
        on="timestamp",
        direction="nearest",
        tolerance=MATCH_TOLERANCE,
        suffixes=("_noaa", "_plut"),
    )
    matched_rev = merged_rev["fclass_plut"].notna()
    print(f"NOAA rows matched to Plutino within {MATCH_TOLERANCE}: {matched_rev.sum()}/{len(noaa_common)}")

    yc = pd.DataFrame(
        {
            "NOAA": noaa_common.groupby(noaa_common["timestamp"].dt.year).size(),
            "Plutino": plu_common.groupby(plu_common["timestamp"].dt.year).size(),
        }
    ).fillna(0).astype(int)
    print("\nPer-year counts in common window:")
    print(yc)


def plot_year_histogram(plutino, noaa, out_path):
    years = range(
        min(plutino["timestamp"].dt.year.min(), noaa["timestamp"].dt.year.min()),
        max(plutino["timestamp"].dt.year.max(), noaa["timestamp"].dt.year.max()) + 1,
    )
    plu_counts = plutino["timestamp"].dt.year.value_counts().reindex(years, fill_value=0)
    noaa_counts = noaa["timestamp"].dt.year.value_counts().reindex(years, fill_value=0)

    x = range(len(years))
    width = 0.4
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar([i - width / 2 for i in x], plu_counts.values, width, label="Plutino", alpha=0.8)
    ax.bar([i + width / 2 for i in x], noaa_counts.values, width, label="NOAA XRS", alpha=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(list(years), rotation=45)
    ax.set_xlabel("Year")
    ax.set_ylabel("M/X flare count")
    ax.set_title("M/X Flare Counts per Year: Plutino vs NOAA XRS")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def plot_month_histogram(plutino, noaa, out_path):
    month_names = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    plu_counts = plutino["timestamp"].dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    noaa_counts = noaa["timestamp"].dt.month.value_counts().reindex(range(1, 13), fill_value=0)

    x = range(12)
    width = 0.4
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar([i - width / 2 for i in x], plu_counts.values, width, label="Plutino", alpha=0.8)
    ax.bar([i + width / 2 for i in x], noaa_counts.values, width, label="NOAA XRS", alpha=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(month_names)
    ax.set_xlabel("Month")
    ax.set_ylabel("M/X flare count (aggregated over all years)")
    ax.set_title("M/X Flare Counts per Month: Plutino vs NOAA XRS")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plutino, noaa = load_catalogues()

    print_basic_stats(plutino, noaa)
    print_cross_match_stats(plutino, noaa)

    plot_year_histogram(plutino, noaa, OUT_DIR / "mx_flares_per_year_plutino_vs_noaa.png")
    plot_month_histogram(plutino, noaa, OUT_DIR / "mx_flares_per_month_plutino_vs_noaa.png")


if __name__ == "__main__":
    main()

"""Per-year class balance and 24h positive-streak counts for the index files.

A streak = run of consecutive label=1 rows (sorted by time) whose gaps are <= GAP_H hours.
Outputs: CSV of stats + histograms in data_visualization/dataset_year_stats/.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data/index_files"
OUT = Path(__file__).resolve().parent / "dataset_year_stats"
DATASETS = {
    "flare_full": "aggregate_flare_24h_lookahead_2h_cadence",
    "flare_n108": "aggregate_flare_24h_lookahead_2h_cadence_n108_events",
    "flare_n695": "aggregate_flare_24h_lookahead_2h_cadence_n695_events",
    "Bz": "Bz_prediction_2h_cadence",
    "CME_eruption": "CME_eruption_prediction_24h_forecast_2h_cadence",
}
GAP_H = 24


def count_streaks(df):
    pos = df[df.label == 1].sort_values("timestamp")
    if pos.empty:
        return pd.Series(dtype=int)
    gap = pos.timestamp.diff() > pd.Timedelta(hours=GAP_H)
    sid = gap.cumsum()
    first = pos.groupby(sid).timestamp.min()  # streak assigned to year of its start
    return first.dt.year.value_counts().sort_index()


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for name, d in DATASETS.items():
        df = pd.read_csv(ROOT / d / "total.csv", parse_dates=["timestamp"])
        df["year"] = df.timestamp.dt.year
        g = df.groupby("year").label.agg(n="size", pos="sum")
        g["neg"] = g.n - g.pos
        g["pos_frac"] = g.pos / g.n
        g["streaks"] = count_streaks(df).reindex(g.index).fillna(0).astype(int)
        g.insert(0, "dataset", name)
        rows.append(g.reset_index())
        tot = len(df), int(df.label.sum()), int(g.streaks.sum())
        print(f"{name}: n={tot[0]} pos={tot[1]} ({tot[1]/tot[0]:.1%}) streaks={tot[2]}")
        fig, ax = plt.subplots(1, 2, figsize=(13, 4))
        ax[0].bar(g.index, g.pos_frac * 100)
        ax[0].set_ylabel("positive fraction [%]")
        ax[0].set_title(f"{name}: class balance per year")
        ax[1].bar(g.index, g.streaks, color="C1")
        ax[1].set_ylabel("# positive streaks")
        ax[1].set_title(f"{name}: 24h positive streaks per year")
        for a in ax:
            a.set_xlabel("year")
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=120)
        plt.close(fig)
    res = pd.concat(rows)
    res.to_csv(OUT / "year_stats.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()

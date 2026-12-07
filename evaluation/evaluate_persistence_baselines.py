"""Naive persistence-model baselines for the hourly MX-flare label CSV.

Evaluates two "predict without a model" baselines against the hourly
NOAA XRS MX-flare labels, over several timeframes, using ``training.metrics.FlareMetrics``.

Model 1 - "previous hour": predict label[t] = label[t-1].
Model 2 - "24h any-positive": predict label[t] = 1 if any positive label occurred
    in the preceding 24h (t-24h, t), else 0. I.e. once a positive is seen, the
    next 24 hourly timestamps are predicted positive.
Model 3 - "24h all-positive": predict label[t] = 1 only if every one of the
    preceding 24 hourly labels (t-24h, t) was positive, else 0.

All models only score timestamps where the required history is a fully
contiguous 1h grid (no missing hours) - rows without enough history are
dropped and counted in ``n_dropped_no_history``.

Usage
-----
    uv run python evaluation/evaluate_persistence_baselines.py

Outputs
-------
    evaluation/outputs/persistence_baselines/previous_hour_metrics.csv
    evaluation/outputs/persistence_baselines/24h_window_any_metrics.csv
    evaluation/outputs/persistence_baselines/24h_window_all_metrics.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from training.metrics import FlareMetrics

CSV = "data/Flare_dataset/full_disk_dataset/NOAA_XRS_hourly_labels_MX_Flares_24h_2010-2024.csv"
OUT_DIR = Path("evaluation/outputs/persistence_baselines")

PERIODS = {
    "All February": lambda ts: ts.dt.month == 2,
    "All March": lambda ts: ts.dt.month == 3,
    "All May": lambda ts: ts.dt.month == 5,
    "09-12/2024": lambda ts: (ts >= "2024-09-01") & (ts < "2025-01-01"),
    "2020-2024": lambda ts: (ts >= "2020-01-01") & (ts < "2025-01-01"),
}


def _evaluate(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    """Compute FlareMetrics per period for a given prediction column (0/1, may contain NaN)."""
    rows = []
    for name, mask_fn in PERIODS.items():
        mask = mask_fn(df["timestamp"])
        valid = mask & df[pred_col].notna()
        n_dropped = int((mask & df[pred_col].isna()).sum())

        sub = df[valid]
        labels = torch.tensor(sub["label"].values, dtype=torch.float32)
        preds = sub[pred_col].values
        # encode binary prediction as a confident logit so sigmoid/threshold recovers it exactly
        logits = torch.tensor((preds * 2 - 1) * 10, dtype=torch.float32)

        m = FlareMetrics(threshold=0.5)
        m.accumulate(logits, labels)
        metrics = m.compute()

        rows.append({
            "period": name,
            "n": len(sub),
            "n_dropped_no_history": n_dropped,
            "n_pos": int(labels.sum().item()),
            **metrics,
        })

    return pd.DataFrame(rows).set_index("period")


def main() -> None:
    df = pd.read_csv(CSV, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    # Model 1: previous hour persistence. Valid only where the gap to the previous
    # row is exactly 1h (i.e. no missing hour in between).
    gap = df["timestamp"].diff()
    df["prev_hour_pred"] = df["label"].shift(1)
    df.loc[gap != pd.Timedelta(hours=1), "prev_hour_pred"] = float("nan")

    # Model 2: 24h-window persistence. Reindex onto a strict hourly grid so that
    # a 24-row rolling window always spans exactly 24h with no silent gaps.
    full_index = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    full = df.set_index("timestamp")["label"].reindex(full_index)
    shifted = full.shift(1)
    window_any_pred = shifted.rolling(window=24, min_periods=24).max()
    df["window24h_any_pred"] = df["timestamp"].map(window_any_pred)

    # Model 3: 24h all-positive persistence - predict positive only if every one
    # of the preceding 24 hours was positive.
    window_all_pred = shifted.rolling(window=24, min_periods=24).min()
    df["window24h_all_pred"] = df["timestamp"].map(window_all_pred)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    print("=== Model 1: previous-hour persistence ===")
    result1 = _evaluate(df, "prev_hour_pred")
    print(result1.to_string())
    result1.to_csv(OUT_DIR / "previous_hour_metrics.csv")

    print("\n=== Model 2: 24h-window any-positive persistence ===")
    result2 = _evaluate(df, "window24h_any_pred")
    print(result2.to_string())
    result2.to_csv(OUT_DIR / "24h_window_any_metrics.csv")

    print("\n=== Model 3: 24h-window all-positive persistence ===")
    result3 = _evaluate(df, "window24h_all_pred")
    print(result3.to_string())
    result3.to_csv(OUT_DIR / "24h_window_all_metrics.csv")

    print(f"\nSaved metrics to {OUT_DIR}/")


if __name__ == "__main__":
    main()

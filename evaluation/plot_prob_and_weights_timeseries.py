"""Run a trained MIL model over a time window and plot its flare probability and the per-AR
attention weights as time series.

Two stacked panels share the time axis:
  - top:    flare probability sigmoid(logit) per hour
  - bottom: ABMIL attention weight of every active region (one line per HARP), relative to
            uniform attention (weight x N, so 1 = uniform)
Hours whose label is positive (an M/X flare starts within the next 24 h) are shaded, and the
start times of the actual M/X flares (NOAA GOES XRS list) are drawn as dashed lines.
A second figure, "*_raw_weights", shows the raw weights (summing to 1 per hour).

Inputs, either
  * a model (`--model_dir` with config.yaml + model_best.pt, default: the checkpoint in
    checkpoints/) and the AR bags of every hour in the window (`--aarp_base`, layout
    YYYY/MM/YYYYMMDD_HHMM.h5), which are run through the model here; the predictions are saved
    as a .pt file in the same format as the attention files written during training; or
  * an existing predictions/attention file (`--predictions`, e.g. <run_dir>/attention/test_attention.pt).

Examples
--------
    # inference on the bundled sample data (hourly bags of 11-13 June 2010)
    uv run python evaluation/plot_prob_and_weights_timeseries.py \\
        --aarp_base data/tiny_test_datasets/ar_aggregate --start 20100611_2000 --end 20100613_0800

    # inference on the full data, every 2 h
    uv run python evaluation/plot_prob_and_weights_timeseries.py \\
        --start 20170902_0000 --end 20170908_1200 --cadence_hours 2

    # plot an existing attention file of a training run
    uv run python evaluation/plot_prob_and_weights_timeseries.py \\
        --predictions <run_dir>/attention/test_attention.pt --start 20170902_0000 --end 20170908_1200
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dataloader.paths import AARP_BY_TIMESTAMP_DIR, resolve_config_paths, resolve_path  # noqa: E402

DEFAULT_MODEL_DIR = _REPO_ROOT / "checkpoints" / "7ch_2016_2017_split_best_run_sept_oct_val"
FLARE_DIR = _REPO_ROOT / "data" / "Flare_dataset" / "full_disk_dataset"
DEFAULT_FLARE_CATALOG = FLARE_DIR / "NOAA_XRS_MX_flares_start_times_and_class.csv"
HOURLY_LABELS = FLARE_DIR / "NOAA_XRS_hourly_labels_MX_Flares_24h_2010-2024.csv"

# Okabe & Ito colour-blind-safe palette
OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "sky_blue": "#56B4E9", "bluish_green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "reddish_purple": "#CC79A7",
}
POSITIVE_COLOR = OKABE_ITO["vermillion"]
AR_COLORS = [c for name, c in OKABE_ITO.items() if name != "black"]
AR_LINESTYLES = ["-", "--", "-.", ":"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", required=True, help="First hour, YYYYMMDD_HHMM")
    parser.add_argument("--end", required=True, help="Last hour (inclusive), YYYYMMDD_HHMM")
    parser.add_argument("--cadence_hours", type=int, default=1, help="Use every n-th hour (default 1)")
    parser.add_argument("--model_dir", default=str(DEFAULT_MODEL_DIR),
                        help="Directory with config.yaml and model_best.pt (default: %(default)s)")
    parser.add_argument("--aarp_base", default=str(AARP_BY_TIMESTAMP_DIR),
                        help="AR bags, YYYY/MM/YYYYMMDD_HHMM.h5 (default: $BZ_DATA_ROOT/AARPs_by_timestamp)")
    parser.add_argument("--predictions", default=None,
                        help="Plot this existing predictions/attention .pt file instead of running the model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--flare_catalog", default=str(DEFAULT_FLARE_CATALOG))
    parser.add_argument("--no_flare_events", action="store_true", help="Don't draw the actual flare start times")
    parser.add_argument("--show_ar_legend", action="store_true", help="Add a legend with the HARP numbers")
    parser.add_argument("-o", "--output", default=None,
                        help="Output figure (.png or .pdf; default: experiments/timeseries/<start>_<end>_prob_and_weights.png)")
    return parser.parse_args()


def to_datetime(timestamp: str) -> datetime:
    for fmt in ("%Y%m%d_%H%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(str(timestamp), fmt)
        except ValueError:
            continue
    raise ValueError(f"Cannot parse timestamp {timestamp!r}")


def sigmoid(logit: float) -> float:
    return 1.0 / (1.0 + np.exp(-float(logit)))


# ── Inference ───────────────────────────────────────────────────────────────


def load_mil_model(model_dir: Path, device: str = "cpu"):
    """Build the MIL model described by <model_dir>/config.yaml and load <model_dir>/model_best.pt
    (weights only; float16 weights are cast to float32). Returns (model, cfg)."""
    from evaluation.evaluate_roc_tss import build_model_from_cfg

    cfg = yaml.safe_load(open(model_dir / "config.yaml"))
    resolve_config_paths(cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        model, _ = build_model_from_cfg(cfg)
    checkpoint = torch.load(model_dir / "model_best.pt", map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.to(device).eval(), cfg


def hourly_labels() -> pd.Series:
    df = pd.read_csv(HOURLY_LABELS, parse_dates=["timestamp"])
    return df.set_index("timestamp")["label"]


def run_inference(model, cfg: dict, aarp_base: Path, start: datetime, end: datetime,
                  cadence_hours: int = 1, device: str = "cpu") -> dict:
    """Run the model on every bag file in [start, end]. Returns a dict keyed by YYYYMMDD_HHMM with
    sharp_nums, label, logit, aggregation_method and abmil_weights (the format of the attention
    files written during training)."""
    from dataloader.aggregate_dataset import AggregateARDataset, collate_disk_batch

    labels = hourly_labels()
    rows = []
    t = start
    while t <= end:
        rel = Path(t.strftime("%Y")) / t.strftime("%m") / f"{t:%Y%m%d_%H%M}.h5"
        if (aarp_base / rel).exists():
            label = labels.get(pd.Timestamp(t), np.nan)
            rows.append({"timestamp": pd.Timestamp(t), "filepath": str(rel),
                         "label": 0 if pd.isna(label) else int(label), "lookahead_hours": 24.0,
                         "has_label": not pd.isna(label)})
        t += timedelta(hours=cadence_hours)
    if not rows:
        raise FileNotFoundError(f"No bag files for {start:%Y%m%d_%H%M}–{end:%Y%m%d_%H%M} in {aarp_base}")
    index = pd.DataFrame(rows)
    print(f"Running the model on {len(index)} hours from {aarp_base}")

    with tempfile.TemporaryDirectory() as tmp:
        index_dir = Path(tmp) / "flare_timeseries"  # the dataset infers the task from "flare" in the name
        index_dir.mkdir()
        index.drop(columns="has_label").to_csv(index_dir / "total.csv", index=False)
        data_cfg = dict(cfg["data"], aarp_base=str(aarp_base), index_dir=str(index_dir), val_index_dir=None,
                        # whole days; the index above already restricts the hours to [start, end]
                        test_date_range=[f"{start:%Y-%m-%d}", f"{end + timedelta(days=1):%Y-%m-%d}"])
        with contextlib.redirect_stdout(io.StringIO()):
            dataset = AggregateARDataset(data_cfg=data_cfg, model_cfg=cfg["model"], train_cfg=cfg.get("training", {}),
                                         mode="test", run_dir=tmp)
        has_label = dict(zip(index["timestamp"].dt.strftime("%Y%m%d_%H%M"), index["has_label"]))
        results = {}
        with torch.no_grad():
            for i in range(len(dataset)):
                images, aux, mask, batch_labels, metas = collate_disk_batch([dataset[i]])
                meta = metas[0]
                logits, info = model.forward_with_attention(
                    images.to(device), mask.to(device), aux_features=aux.to(device) if aux.shape[-1] > 0 else None,
                )
                key = f"{to_datetime(meta['timestamp']):%Y%m%d_%H%M}"
                weights = info["abmil_weights"]
                results[key] = {
                    "sharp_nums": list(meta["sharp_nums"]),
                    "label": float(batch_labels[0]) if has_label.get(key, True) else None,
                    "logit": float(logits[0]),
                    "aggregation_method": cfg["model"]["aggregation_method"],
                    "abmil_weights": weights[0, :meta["n_ars"]].cpu().numpy() if weights is not None else None,
                }
                if (i + 1) % 20 == 0 or i + 1 == len(dataset):
                    print(f"  {i + 1}/{len(dataset)}", flush=True)
    return results


# ── Plot ────────────────────────────────────────────────────────────────────


def select_frames(predictions: dict, start: datetime, end: datetime) -> list[tuple[datetime, dict]]:
    frames = sorted(
        ((to_datetime(k), e) for k, e in predictions.items() if start <= to_datetime(k) <= end),
        key=lambda item: item[0],
    )
    if not frames:
        raise ValueError(f"No predictions between {start} and {end}")
    return frames


def load_flare_events(catalog: Path, start: datetime, end: datetime) -> list[datetime]:
    df = pd.read_csv(catalog, parse_dates=["Flare_Start_Time"])
    times = df["Flare_Start_Time"]
    return sorted(times[(times >= start) & (times <= end)].dt.to_pydatetime())


def frame_spans(dts: list[datetime]) -> list[tuple[datetime, datetime]]:
    """Half-way points between neighbouring samples, so irregularly spaced frames become
    contiguous background spans."""
    if len(dts) == 1:
        half = timedelta(minutes=30)
        return [(dts[0] - half, dts[0] + half)]
    spans = []
    for i in range(len(dts)):
        left = dts[i] - (dts[i] - dts[i - 1]) / 2 if i > 0 else dts[i] - (dts[1] - dts[0]) / 2
        right = dts[i] + (dts[i + 1] - dts[i]) / 2 if i < len(dts) - 1 else dts[i] + (dts[i] - dts[i - 1]) / 2
        spans.append((left, right))
    return spans


def positive_spans(dts: list[datetime], positive: list[bool]) -> list[tuple[datetime, datetime]]:
    merged, run_start = [], None
    for i, (is_pos, (left, right)) in enumerate(zip(positive, frame_spans(dts))):
        if is_pos and run_start is None:
            run_start = left
        if is_pos and (i == len(dts) - 1 or not positive[i + 1]):
            merged.append((run_start, right))
            run_start = None
    return merged


def plot_timeseries(frames: list[tuple[datetime, dict]], flare_events: list[datetime] | None = None,
                    normalize_weights: bool = True, show_ar_legend: bool = False, title: str | None = None):
    """Return a figure with the probability (top) and per-AR attention weights (bottom)."""
    dts = [dt for dt, _ in frames]
    probs = [sigmoid(e["logit"]) if e.get("logit") is not None else np.nan for _, e in frames]
    positive = [e.get("label") is not None and float(e["label"]) >= 0.5 for _, e in frames]

    harps = sorted({sn for _, e in frames for sn in (e.get("sharp_nums") or [])})
    series = {sn: [] for sn in harps}
    for _, e in frames:
        sharp_nums = e.get("sharp_nums") or []
        weights = e.get("abmil_weights")
        if weights is not None and len(sharp_nums):
            values = np.asarray(weights, dtype=float) * (len(sharp_nums) if normalize_weights else 1.0)
        else:
            values = np.full(len(sharp_nums), np.nan)
        by_harp = dict(zip(sharp_nums, values))
        for sn in harps:
            series[sn].append(by_harp.get(sn, np.nan))

    fig, (ax_prob, ax_attn) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=[1, 2])
    for ax in (ax_prob, ax_attn):
        for left, right in positive_spans(dts, positive):
            ax.axvspan(left, right, color=POSITIVE_COLOR, alpha=0.18, linewidth=0, zorder=0)
        for event in flare_events or []:
            ax.axvline(event, color="black", linestyle="--", linewidth=0.8, alpha=0.8, zorder=1.5)

    ax_prob.plot(dts, probs, color="black", linewidth=0.9, marker="o", ms=2, zorder=3)
    ax_prob.axhline(0.5, color="grey", linestyle=":", linewidth=1.0, zorder=2)
    ax_prob.set_ylabel("Flare probability")
    ax_prob.set_ylim(-0.02, 1.02)
    handles = [mpatches.Patch(facecolor=POSITIVE_COLOR, alpha=0.18, label="label 1: M/X flare in next 24 h"),
               plt.Line2D([], [], color="grey", linestyle=":", label="decision threshold 0.5")]
    if flare_events:
        handles.append(plt.Line2D([], [], color="black", linestyle="--", linewidth=0.8, label="M/X flare start"))
    ax_prob.legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.9)

    styles = itertools.cycle(itertools.product(AR_LINESTYLES, AR_COLORS))
    for sn in harps:
        linestyle, color = next(styles)
        ax_attn.plot(dts, series[sn], color=color, linestyle=linestyle, linewidth=1.2, label=f"HARP {sn}", zorder=3)
    if normalize_weights:
        ax_attn.axhline(1.0, color="grey", linestyle=":", linewidth=1.0, zorder=2)
        ax_attn.set_ylabel("Attention weight × N\n(1 = uniform)")
    else:
        ax_attn.set_ylabel("Attention weight")
    ax_attn.set_xlabel("Time (UTC)")
    ax_attn.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    if show_ar_legend:
        ax_attn.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def main() -> int:
    args = parse_args()
    start, end = to_datetime(args.start), to_datetime(args.end)

    if args.predictions:
        predictions = torch.load(args.predictions, weights_only=False)
        source = Path(args.predictions).name
    else:
        model, cfg = load_mil_model(Path(args.model_dir), args.device)
        predictions = run_inference(model, cfg, resolve_path(args.aarp_base), start, end,
                                    args.cadence_hours, args.device)
        source = Path(args.model_dir).name

    out = Path(args.output) if args.output else (
        _REPO_ROOT / "experiments" / "timeseries" / f"{args.start}_{args.end}_prob_and_weights.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not args.predictions:
        pred_path = out.with_name(f"{out.stem}_predictions.pt")
        torch.save(predictions, pred_path)
        print(f"Saved predictions -> {pred_path}")

    frames = select_frames(predictions, start, end)
    events = None if args.no_flare_events else load_flare_events(Path(args.flare_catalog), start, end)
    for normalize, suffix in ((True, ""), (False, "_raw_weights")):
        fig = plot_timeseries(frames, events, normalize_weights=normalize, show_ar_legend=args.show_ar_legend,
                              title=f"{source}: {start:%Y-%m-%d %H:%M} – {end:%Y-%m-%d %H:%M}")
        path = out.with_name(f"{out.stem}{suffix}{out.suffix}")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Plot the global flare-probability and per-AR attention-weight time series
leading up to a chosen timestamp.

Two stacked panels sharing a time axis:
  - top:    global flare probability (sigmoid(logit)) per frame
  - bottom: per-AR ABMIL attention weight (relative to uniform 1/n_ars) per frame,
            one line per active region (sharp_num)

Ground-truth positive frames (entry["label"] == 1, i.e. an M+ flare confirmed in
the 24h following that frame) are marked with a shared red background band across
both panels rather than thicker lines/markers on the data itself.

Actual flare events (GOES XRS M/X-class flare start times, independent of the
model's 24h-ahead label window) are marked with a shared dashed vertical line
across both panels, drawn from the global flare catalog at
global_data/Flare_dataset/full_disk_dataset/NOAA_XRS_MX_flares_start_times_and_class.csv.

Only frames that actually have an entry in the attention checkpoint are plotted
(no synthetic hourly grid), so irregular cadences show up as irregular spacing
rather than gaps.

Two PDFs are produced per run: the default one normalizes each frame's
abmil_weights relative to uniform (weight * n_ars), and a second
"*_raw_weights.pdf" plots the raw abmil_weights straight from the checkpoint,
with no sequence-length normalization.

Data: a `*_attention_flare_2017_*.pt` dict keyed by timestamp string (compact
`YYYYMMDD_HHMM` or ISO-ish), each entry holding sharp_nums / label / logit /
aggregation_method / abmil_weights -- see global_data/attention_weights/Readme.md.

Example
-------
    uv run python 10th_plot_prob_and_weights_time_series/scripts/plot_prob_and_weights_timeseries.py \\
        --timestamp 20170908_1300 --hours 100
"""

from __future__ import annotations

import argparse
import csv
import itertools
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rc_file(str(Path(__file__).resolve().parents[2] / "matplotlibrc_ml"))
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from cb_colors import palettes

SCRIPT_DIR = Path(__file__).resolve().parent
PLOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PLOT_DIR.parent

# DEFAULT_ATTENTION_CHECKPOINT = (
#     REPO_ROOT / "global_data" / "attention_weights" / "cross_val_pre_2017"
#     / "confirmed_or_no_flare_subset" / "march_april_test_attention_flare_2017_confirmed_or_no_flare.pt"
# )
DEFAULT_ATTENTION_CHECKPOINT = (
    REPO_ROOT / "global_data" / "2017_cross_val_7_ch_results" / "september_october" / "attention" / "test_attention.pt"
)
DEFAULT_OUTPUT_DIR = PLOT_DIR / "plots"
DEFAULT_FLARE_CATALOG = (
    REPO_ROOT / "global_data" / "Flare_dataset" / "full_disk_dataset"
    / "NOAA_XRS_MX_flares_start_times_and_class.csv"
)

# NeurIPS full text width (397.5pt), per the repo's plotting guide.
_INCHES_PER_PT = 1.0 / 72.27
FIGWIDTH = 397.5 * _INCHES_PER_PT
FIGHEIGHT = FIGWIDTH * 0.68

_okabe_ito = palettes.okabe_and_ito()
POSITIVE_COLOR = _okabe_ito["vermillion"]
PROB_COLOR = _okabe_ito["black"]
THRESHOLD_COLOR = "grey"
FLARE_EVENT_COLOR = _okabe_ito["black"]
_AR_COLORS = [c for name, c in _okabe_ito.items() if name != "black"]
_AR_LINESTYLES = ["-", "--", "-.", ":"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timestamp", default="20170719_0600", help="End (last-frame) timestamp, e.g. '20170908_1300' (yyyymmdd_hhmm)")
    parser.add_argument("--hours", type=float, default=310.0, help="Hours before --timestamp to include (inclusive of --timestamp itself)")
    parser.add_argument(
        "--attention_checkpoint", default=str(DEFAULT_ATTENTION_CHECKPOINT),
        help="Path to a *_attention_*.pt dict keyed by timestamp.",
    )
    parser.add_argument(
        "--flare_catalog", default=str(DEFAULT_FLARE_CATALOG),
        help="Path to a CSV with Flare_Start_Time/Flare_Class columns (actual GOES M/X-class flare events).",
    )
    parser.add_argument(
        "--show_flare_events", action=argparse.BooleanOptionalAction, default=True,
        help="Draw a dashed vertical line across both panels at each actual flare event's start time "
             "(from --flare_catalog). On by default; pass --no-show_flare_events to hide.",
    )
    parser.add_argument("-o", "--output", default=None, help="Output PDF path (default: <plots>/<timestamp>_<hours>h_prob_and_weights_timeseries.pdf)")
    parser.add_argument(
        "--show_ar_legend", action=argparse.BooleanOptionalAction, default=False,
        help="Show the per-SHARP-number legend below the bottom panel. Off by default -- "
             "with many ARs in the window it gets crowded; pass --show_ar_legend to show it.",
    )
    parser.add_argument(
        "--show_prob_legend", action=argparse.BooleanOptionalAction, default=False,
        help="Show the top panel's legend (decision threshold / confirmed-flare inlay). "
             "Off by default; pass --show_prob_legend to show it.",
    )
    return parser.parse_args()


def str_to_datetime(timestamp: str) -> datetime:
    return datetime.strptime(timestamp, "%Y%m%d_%H%M")


def parse_timestamp_key(key: str) -> datetime:
    """Attention dict keys are e.g. '20170201_0000' (compact) or ISO-ish strings."""
    key = str(key)
    for fmt in ("%Y%m%d_%H%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.strptime(key, fmt)
        except ValueError:
            continue
    raise ValueError(f"Could not parse attention checkpoint timestamp key: {key!r}")


def sigmoid(logit: float) -> float:
    return 1.0 / (1.0 + np.exp(-float(logit)))


def is_positive_label(label) -> bool:
    return label is not None and not np.isnan(float(label)) and float(label) >= 0.5


def load_window_frames(checkpoint_path: Path, end_dt: datetime, hours: float) -> list[tuple[datetime, dict]]:
    attention = torch.load(checkpoint_path, weights_only=False)
    start_dt = end_dt - timedelta(hours=hours)
    frames = [
        (parse_timestamp_key(key), entry) for key, entry in attention.items()
        if start_dt <= parse_timestamp_key(key) <= end_dt
    ]
    frames.sort(key=lambda item: item[0])
    if not frames:
        raise ValueError(
            f"No attention entries found in [{start_dt}, {end_dt}] in {checkpoint_path} "
            f"({len(attention)} entries total)."
        )
    return frames


def load_flare_events(catalog_path: Path, start_dt: datetime, end_dt: datetime) -> list[datetime]:
    """Actual GOES M/X-class flare start times in [start_dt, end_dt], from the global
    flare catalog (independent of the model's per-frame 24h-ahead label)."""
    events = []
    with open(catalog_path, newline="") as f:
        for row in csv.DictReader(f):
            dt = datetime.strptime(row["Flare_Start_Time"], "%Y-%m-%d %H:%M:%S")
            if start_dt <= dt <= end_dt:
                events.append(dt)
    return sorted(events)


def frame_boundaries(dts: list[datetime]) -> list[tuple[datetime, datetime]]:
    """Half-way points between consecutive samples, used to turn irregularly-spaced
    point samples into contiguous background spans (a span per frame, merged later
    for consecutive positive frames) without assuming a fixed cadence."""
    n = len(dts)
    if n == 1:
        half = timedelta(minutes=30)
        return [(dts[0] - half, dts[0] + half)]
    boundaries = []
    for i in range(n):
        left = dts[i] - (dts[i] - dts[i - 1]) / 2 if i > 0 else dts[i] - (dts[1] - dts[0]) / 2
        right = dts[i] + (dts[i + 1] - dts[i]) / 2 if i < n - 1 else dts[i] + (dts[i] - dts[i - 1]) / 2
        boundaries.append((left, right))
    return boundaries


def evenly_spaced_ticks(dts: list[datetime], n_ticks: int = 7) -> list[datetime]:
    """`n_ticks` timestamps evenly spaced (in time, not by sample index) between the
    first and last frame, so tick spacing stays uniform regardless of the checkpoint's
    (possibly irregular) sampling cadence."""
    start, end = dts[0], dts[-1]
    if start == end:
        return [start]
    step = (end - start) / (n_ticks - 1)
    return [start + step * i for i in range(n_ticks)]


def merge_positive_spans(dts: list[datetime], positive: list[bool]) -> list[tuple[datetime, datetime]]:
    boundaries = frame_boundaries(dts)
    spans = []
    run_start = None
    for i, (is_pos, (left, right)) in enumerate(zip(positive, boundaries)):
        if is_pos and run_start is None:
            run_start = left
        if is_pos and (i == len(dts) - 1 or not positive[i + 1]):
            spans.append((run_start, right))
            run_start = None
    return spans


def build_plot(
    frames: list[tuple[datetime, dict]], out_path: Path,
    show_ar_legend: bool = False, show_prob_legend: bool = False,
    normalize_weights: bool = True, flare_events: list[datetime] | None = None,
) -> Path:
    frame_dts = [dt for dt, _ in frames]
    labels = [entry.get("label") for _, entry in frames]
    probs = [sigmoid(entry["logit"]) if entry.get("logit") is not None else np.nan for _, entry in frames]
    positive = [is_positive_label(label) for label in labels]

    sharp_num_set = sorted({sn for _, entry in frames for sn in (entry.get("sharp_nums") or [])})
    attn_series: dict[int, list[float]] = {sn: [] for sn in sharp_num_set}
    for _, entry in frames:
        sharp_nums = entry.get("sharp_nums") or []
        n_ars = len(sharp_nums)
        weights = entry.get("abmil_weights")
        if entry.get("aggregation_method") == "abmil_attention" and weights is not None and n_ars > 0:
            weights = np.asarray(weights, dtype=float)
            plot_vals = weights * n_ars if normalize_weights else weights  # relative to uniform (1/n_ars)
        else:
            plot_vals = np.full(n_ars, np.nan)
        val_by_sn = dict(zip(sharp_nums, plot_vals))
        for sn in sharp_num_set:
            attn_series[sn].append(val_by_sn.get(sn, np.nan))

    positive_spans = merge_positive_spans(frame_dts, positive)

    fig, (ax_prob, ax_attn) = plt.subplots(
        2, 1, figsize=(FIGWIDTH, FIGHEIGHT), sharex=True, height_ratios=[1, 2],
    )

    for ax in (ax_prob, ax_attn):
        for left, right in positive_spans:
            ax.axvspan(left, right, color=POSITIVE_COLOR, alpha=0.18, linewidth=0, zorder=0)
        for event_dt in flare_events or []:
            ax.axvline(event_dt, color=FLARE_EVENT_COLOR, linestyle="--", linewidth=0.8, alpha=0.8, zorder=1.5)

    ax_prob.plot(frame_dts, probs, color=PROB_COLOR, linewidth=0.8, marker="o", ms=1.6, zorder=3)
    ax_prob.axhline(0.5, color=THRESHOLD_COLOR, linestyle=":", linewidth=1.0, label="decision threshold", zorder=2)
    ax_prob.set_ylabel("Flare probability")
    ax_prob.set_ylim(-0.02, 1.02)
    if show_prob_legend:
        positive_patch = mpatches.Patch(facecolor=POSITIVE_COLOR, alpha=0.18, label="Confirmed M+ flare (next 24h)")
        threshold_handle, _ = ax_prob.get_legend_handles_labels()
        legend_handles = [*threshold_handle, positive_patch]
        if flare_events:
            flare_event_handle = plt.Line2D(
                [], [], color=FLARE_EVENT_COLOR, linestyle="--", linewidth=0.8, label="Actual M+/X flare event",
            )
            legend_handles.append(flare_event_handle)
        ax_prob.legend(
            handles=legend_handles, loc="center left",
            bbox_to_anchor=(1.02, 0.5), borderaxespad=0,
        )

    color_style_cycle = itertools.cycle(itertools.product(_AR_LINESTYLES, _AR_COLORS))
    for sn in sharp_num_set:
        linestyle, color = next(color_style_cycle)
        ax_attn.plot(
            frame_dts, attn_series[sn], color=color, linestyle=linestyle,
            linewidth=1.2, label=f"SHARP {sn}", zorder=3,
        )
    if normalize_weights:
        ax_attn.axhline(1.0, color=THRESHOLD_COLOR, linestyle=":", linewidth=1.0, label="uniform attention", zorder=2)
        ax_attn.set_ylabel("Sequence length-normalized \n Per-AR attention weight: $\\alpha_i / N_t$")
    else:
        ax_attn.set_ylabel("Per-AR attention weight $\\alpha_i$")
    ax_attn.set_xlabel("Time (UTC)")

    ax_attn.set_xticks(evenly_spaced_ticks(frame_dts))
    ax_attn.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%Y"))

    if show_prob_legend:
        fig.subplots_adjust(right=0.78)

    if show_ar_legend:
        n_attn_handles = len(sharp_num_set) + (1 if normalize_weights else 0)  # + uniform-attention line
        ncol = min(6, max(1, n_attn_handles))
        fig.legend(
            *ax_attn.get_legend_handles_labels(), loc="upper center",
            bbox_to_anchor=(0.5, 0.0), ncol=ncol,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> int:
    args = parse_args()
    end_dt = str_to_datetime(args.timestamp)

    frames = load_window_frames(Path(args.attention_checkpoint), end_dt, args.hours)
    start_dt = end_dt - timedelta(hours=args.hours)
    print(f"Loaded {len(frames)} frame(s) in [{start_dt}, {end_dt}].")

    flare_events = None
    if args.show_flare_events:
        flare_events = load_flare_events(Path(args.flare_catalog), start_dt, end_dt)
        print(f"Loaded {len(flare_events)} actual flare event(s) in the same window.")

    out_path = (
        Path(args.output) if args.output
        else DEFAULT_OUTPUT_DIR / f"{args.timestamp}_{args.hours:g}h_prob_and_weights_timeseries.pdf"
    )
    build_plot(
        frames, out_path, show_ar_legend=args.show_ar_legend, show_prob_legend=args.show_prob_legend,
        normalize_weights=True, flare_events=flare_events,
    )
    print(f"Saved -> {out_path}")

    raw_out_path = out_path.with_name(f"{out_path.stem}_raw_weights{out_path.suffix}")
    build_plot(
        frames, raw_out_path, show_ar_legend=args.show_ar_legend, show_prob_legend=args.show_prob_legend,
        normalize_weights=False, flare_events=flare_events,
    )
    print(f"Saved -> {raw_out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

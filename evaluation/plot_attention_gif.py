"""Render the 24h run-up to a flare event (or a chosen non-event timestamp) as a GIF.

For a given reference `--timestamp`:
  1. checks data/Flare_dataset/full_disk_dataset/NOAA_XRS_MX_flares_covered_by_perAR_labels_1h.csv
     (or --event_list) — i.e. only CONFIRMED (per-AR matched) M/X-class flares — for
     an event starting in that hour.
       - if found: prints it and proceeds.
       - if not found: prints any confirmed events in the surrounding +/-24h window
         (for reference) and *raises* — unless --allow_non_event is passed, in which
         case it proceeds anyway (for building control/non-event timelines).
  1b. per-frame, any AR with a per-AR flare that exists in the raw (unconfirmed)
      per-AR catalog but did NOT survive the confirmation match also raises —
      that frame is skipped (not plotted) and logged, the rest of the batch continues.
  2. renders one evaluation/plot_attention.py-style frame per hour for the
     `--n_hours` hours before `--timestamp` (inclusive of `--timestamp` itself),
     using a process pool sized to the available CPUs.
  3. stitches the frames (in chronological order) into an animated GIF.
  4. plots the same window as a time-series: one curve per AR of its
     (uniform-normalized) attention value, plus the global flare probability
     curve on a secondary axis.

Example
-------
    uv run python evaluation/plot_attention_gif.py \\
        --run_dir $BZ_EXPERIMENTS_ROOT/.../flare_MIL_.../ \\
        --timestamp 20120301_1500 --channel hmi_m
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.plot_attention import (  # noqa: E402
    DEFAULT_FLARE_CATALOG,
    FLARE_CATALOG_CUTOFF,
    RAW_PER_AR_CATALOG,
    _find_attention_entry,
    _load_flare_catalog,
    _load_raw_per_ar_catalog,
    compute_plot_values,
    compute_sequence_max_value,
    is_positive_flare_label,
    load_attention,
    load_frame_inputs,
    render_attention_plot,
    sigmoid,
)
from surya.utils.visualization_utils import str_to_datetime  # noqa: E402

# Only confirmed (per-AR matched) events are used to validate --timestamp; if it's
# not in here, check_event() raises rather than silently proceeding.
DEFAULT_EVENT_LIST = DEFAULT_FLARE_CATALOG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="Run dir containing attention/val_attention.pt and train_settings.yaml")
    parser.add_argument("--timestamp", required=True, help="Reference (last-frame) timestamp, e.g. '20120301_1500' (yyyymmdd_hhmm, minutes assumed 00)")
    parser.add_argument("--channel", default="hmi_m")
    parser.add_argument("--layer", type=int, default=None, help="Self-attn layer index to show (default: mean over all layers)")
    parser.add_argument("--head", type=int, default=None, help="Self-attn head index to show (default: mean over all heads)")
    parser.add_argument("--n_hours", type=int, default=24, help="Hourly frames span --timestamp minus this many hours, up to --timestamp (inclusive)")
    parser.add_argument(
        "--num_hours", type=int, default=None,
        help="Alias/override for --n_hours: if passed, both the GIF and the time-series "
             "plot span this many hours before --timestamp instead of the --n_hours default (24).",
    )
    parser.add_argument(
        "--flare_catalog", default=str(DEFAULT_FLARE_CATALOG),
        help="CSV of pre-2018 M+ class flares used to label each AR box with its next-24h flare outcome.",
    )
    parser.add_argument(
        "--event_list", default=str(DEFAULT_EVENT_LIST),
        help="CSV of CONFIRMED (per-AR matched) M/X flare start times (Flare_Start_Time, "
             "Flare_Class) used to validate --timestamp is an actual confirmed event. "
             "Raises if --timestamp isn't in here (unless --allow_non_event).",
    )
    parser.add_argument(
        "--allow_non_event", action="store_true",
        help="Proceed even if --timestamp doesn't match a confirmed event in --event_list "
             "(for deliberately building a non-event/control timeline).",
    )
    parser.add_argument("--colormap-mode", 
        default = "fixed_factor",
        choices = ["fixed_factor", "sequence_max"],
        help="Colormap normalization mode for attention values: 'fixed_factor' (default) uses a fixed normalization factor for all frames, 'sequence_max' normalizes each frame by its own max attention value (per-frame dynamic range)."
    )
    parser.add_argument(
        "--sanity_check", action="store_true",
        help="Re-derive AR order via AggregateARDataset for every frame. Slow (rebuilds the dataset index each time) — off by default in batch mode.",
    )
    parser.add_argument("--output_dir", default=None, help="Where per-frame PNGs are written (default: <run_dir>/attention/timeline_<timestamp>)")
    parser.add_argument("--gif_output", default=None, help="Path of the final GIF (default: <output_dir>/<timestamp>_<channel>_24h.gif)")
    parser.add_argument(
        "--skip_gif", action="store_true",
        help="Skip loading SDO images and rendering/stitching per-frame PNGs -- only compute "
             "the numeric attention/probability summary and save the time-series plot. Much "
             "faster since it avoids the SDO image reads and matplotlib frame rendering.",
    )
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes (default: all available CPUs)")
    parser.add_argument("--no_ar_labels", action="store_true", help="Don't annotate AR boxes with their sharp_num in each frame")
    return parser.parse_args()


def _load_event_list(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    parsed = pd.to_datetime(df["Flare_Start_Time"], errors="coerce")
    bad = parsed.isna() & df["Flare_Start_Time"].notna()
    if bad.any():
        raise ValueError(
            f"{path} has {bad.sum()} row(s) with an unparseable Flare_Start_Time: "
            f"{df.loc[bad, 'Flare_Start_Time'].tolist()} — fix the CSV rather than "
            "silently dropping these confirmed-event rows."
        )
    df["Flare_Start_Time"] = parsed
    return df


def _print_events(rows: pd.DataFrame) -> None:
    for _, row in rows.sort_values("Flare_Start_Time").iterrows():
        print(f"    {row['Flare_Start_Time']}  {row['Flare_Class']}")


def check_event(event_df: pd.DataFrame, dt, allow_non_event: bool, event_list_path: Path) -> bool:
    """Print what the (confirmed-match) event list says about `dt`. Returns True if
    an event was found or --allow_non_event was passed; raises ValueError otherwise —
    only confirmed matches are used for evaluation, so an unconfirmed/absent event is
    a hard error rather than a silent skip."""
    hour_start = pd.Timestamp(dt)
    hour_end = hour_start + timedelta(hours=1)
    at_ts = event_df[(event_df["Flare_Start_Time"] >= hour_start) & (event_df["Flare_Start_Time"] < hour_end)]
    if not at_ts.empty:
        print(f"[event check] {len(at_ts)} event(s) found at {dt}:")
        _print_events(at_ts)
        return True

    print(f"[event check] No confirmed event found at {dt}.")
    window_start = hour_start - timedelta(hours=24)
    window_end = hour_end + timedelta(hours=24)
    nearby = event_df[(event_df["Flare_Start_Time"] >= window_start) & (event_df["Flare_Start_Time"] < window_end)]
    if nearby.empty:
        print("  No confirmed events in the surrounding +/-24h window either.")
    else:
        print(f"  Confirmed events in the surrounding +/-24h window ({len(nearby)}):")
        _print_events(nearby)

    if allow_non_event:
        print("  --allow_non_event set -> proceeding anyway.")
        return True
    raise ValueError(
        f"No confirmed (per-AR matched) M+ flare event at {dt} in {event_list_path}. "
        "Pass --allow_non_event to build a timeline for a deliberate non-event timestamp."
    )


def _render_one_frame(task: dict) -> dict:
    """Runs in a worker process. Renders the frame PNG and returns a numeric summary
    (per-AR normalized attention values + global flare probability) for the time-series plot."""
    ts_str = task["timestamp_str"]
    result = {
        "timestamp_str": ts_str, "out_path": None,
        "sharp_nums": [], "plot_values": [], "plot_label": None, "prob": None, "label": None,
        "positive_sharp_nums": [],
    }
    run_dir = Path(task["run_dir"])
    try:
        frame = load_frame_inputs(
            run_dir=run_dir,
            timestamp_key=task["timestamp_key"],
            entry=task["entry"],
            timestamp_str=ts_str,
            channel=task["channel"],
            layer=task["layer"],
            head=task["head"],
            flare_catalog_df=task["flare_catalog_df"],
            run_sanity_check=task["sanity_check"],
            raw_flare_catalog_df=task["raw_flare_catalog_df"],
            color_map_mode=task["color_map_mode"],
            load_image=not task["skip_gif"],
        )
    except Exception as exc:  # noqa: BLE001 - report and skip this frame, don't kill the batch
        print(f"[frame {ts_str}] SKIPPED: {exc}")
        return result

    n_ars = len(frame["boxes"])
    plot_values, plot_label = compute_plot_values(frame["values"], frame["value_label"], frame["entry"], n_ars)
    logit = frame["entry"].get("logit")
    sharp_nums = [box["sharp_num"] for box in frame["boxes"]]
    result.update({
        "sharp_nums": sharp_nums,
        "plot_values": [float(v) for v in plot_values],
        "plot_label": plot_label,
        "prob": sigmoid(logit) if logit is not None else None,
        "label": frame["entry"].get("label"),
        "positive_sharp_nums": [
            sn for sn, fl in zip(sharp_nums, frame["flare_labels"]) if is_positive_flare_label(fl)
        ],
    })

    if task["skip_gif"]:
        print(f"[frame {ts_str}] summary computed (--skip_gif set, no PNG rendered)")
        return result

    out_path = Path(task["output_dir"]) / "single_frames" / f"{ts_str}_{task['channel']}_attention.png"
    os.makedirs(out_path.parent, exist_ok=True)
    try:
        render_attention_plot(
            image_data=frame["image_data"],
            channel=task["channel"],
            boxes=frame["boxes"],
            values=frame["values"],
            value_label=frame["value_label"],
            entry=frame["entry"],
            flare_labels=frame["flare_labels"],
            timestamp_key=frame["timestamp_key"],
            out_path=out_path,
            norm_mode=frame["color_map_mode"],
            sequence_max_override=task.get("sequence_max_override"),
            show_ar_labels=task["show_ar_labels"],
        )
    except Exception as exc:  # noqa: BLE001 - keep the numeric summary even if plotting failed
        print(f"[frame {ts_str}] plotting FAILED: {exc}")
        return result

    result["out_path"] = str(out_path)
    print(f"[frame {ts_str}] saved -> {out_path}")
    return result


def _default_worker_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def build_gif(frame_paths: list[Path], gif_path: Path, fps: float) -> Path:
    import imageio.v2 as imageio

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [imageio.imread(p) for p in frame_paths]

    # bbox_inches="tight" in render_attention_plot crops each PNG to its own
    # content bounding box, so frames whose annotations/colorbar label differ
    # in length can come out a few pixels off in size from the rest -- pad
    # them all up to the max shape (white background) so imageio can stack them.
    max_h = max(f.shape[0] for f in frames)
    max_w = max(f.shape[1] for f in frames)
    padded_frames = []
    for f in frames:
        if f.shape[:2] == (max_h, max_w):
            padded_frames.append(f)
            continue
        canvas = np.full((max_h, max_w, f.shape[2]), 255, dtype=f.dtype)
        canvas[: f.shape[0], : f.shape[1]] = f
        padded_frames.append(canvas)

    imageio.mimsave(gif_path, padded_frames, duration=1.0 / fps, loop=0)
    return gif_path


def build_timeseries_plot(frame_dts: list, results_by_ts: dict, out_path: Path) -> Path:
    """Two stacked panels sharing a time axis: the global flare probability on top,
    and one curve per AR (sharp_num) of its normalized attention value below. They're
    different quantities, so they get separate diagrams rather than a shared/twin
    axis. Frames with no attention entry / a failed load show up as gaps (NaN)
    rather than being dropped, so the x-axis stays evenly spaced in hours."""
    sharp_num_set = sorted({sn for r in results_by_ts.values() for sn in r["sharp_nums"]})
    attn_series = {sn: [] for sn in sharp_num_set}
    positive_flags = {sn: [] for sn in sharp_num_set}
    prob_series = []
    plot_label = "Per-AR attention value (relative to uniform)"

    for dt in frame_dts:
        ts_str = dt.strftime("%Y%m%d_%H00")
        r = results_by_ts.get(ts_str)
        if r is None or not r["sharp_nums"]:
            for sn in sharp_num_set:
                attn_series[sn].append(np.nan)
                positive_flags[sn].append(False)
            prob_series.append(np.nan)
            continue
        plot_label = r["plot_label"] or plot_label
        val_by_sn = dict(zip(r["sharp_nums"], r["plot_values"]))
        positive_set = set(r.get("positive_sharp_nums", []))
        for sn in sharp_num_set:
            attn_series[sn].append(val_by_sn.get(sn, np.nan))
            positive_flags[sn].append(sn in positive_set)
        prob_series.append(r["prob"] if r["prob"] is not None else np.nan)

    # A frame counts as an "event" frame for the global-probability curve if any AR
    # on disk that frame has a confirmed M+ flare in the next 24h (i.e. any per-AR
    # positive_flags is True) -- the same definition already used for the fat
    # per-AR overlay below, just OR'd across ARs.
    frame_has_event = [
        any(positive_flags[sn][i] for sn in sharp_num_set) for i in range(len(frame_dts))
    ]

    fig, (ax_prob, ax_attn) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, height_ratios=[1, 2],
    )

    fat_linewidth = 2.0
    fat_ms = 8

    ax_prob.plot(frame_dts, prob_series, color="black", linewidth=2.0, marker="o", ms=3)
    fat_prob_vals = [v if ev else np.nan for v, ev in zip(prob_series, frame_has_event)]
    if any(frame_has_event):
        ax_prob.plot(
            frame_dts, fat_prob_vals, marker="o", ms=fat_ms, linewidth=fat_linewidth,
            color="black", alpha=0.9, zorder=5, label="M+ flare in next 24h (event)",
        )
        ax_prob.legend(fontsize=7, loc="lower left")
    ax_prob.axhline(0.5, color="grey", linestyle=":", linewidth=1)
    ax_prob.set_ylabel("Global flare probability", fontsize=9)
    ax_prob.set_ylim(0, 1)
    ax_prob.set_title("Global flare forecast", fontsize=10)
    ax_prob.grid(alpha=0.3)

    cmap = plt.get_cmap("tab20")
    any_positive = False
    for i, sn in enumerate(sharp_num_set):
        color = cmap(i % 20)
        ax_attn.plot(frame_dts, attn_series[sn], marker="o", ms=3, linewidth=1.2, color=color, label=f"AR {sn}")
        # NaN out the non-positive frames so consecutive positive stretches get a fat
        # overlay without matplotlib drawing a spurious line across the gaps between them.
        fat_vals = [v if pos else np.nan for v, pos in zip(attn_series[sn], positive_flags[sn])]
        if any(positive_flags[sn]):
            any_positive = True
            ax_attn.plot(frame_dts, fat_vals, marker="o", ms=fat_ms, linewidth=fat_linewidth, color=color, alpha=0.9, zorder=5)
    if any_positive:
        ax_attn.plot([], [], marker="o", ms=fat_ms, linewidth=fat_linewidth, color="grey", label="M+ flare in next 24h (this AR)")
    ax_attn.axhline(1.0, color="grey", linestyle=":", linewidth=1, label="uniform attention")
    ax_attn.set_ylabel(plot_label, fontsize=9)
    ax_attn.set_title("Per-AR attention", fontsize=10)
    ax_attn.set_xlabel("Time (UTC)")
    ax_attn.tick_params(axis="x", rotation=45)
    ax_attn.grid(alpha=0.3)
    ax_attn.legend(fontsize=7, loc="upper left", ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main() -> int:
    args = parse_args()
    color_map_mode = args.colormap_mode
    run_dir = Path(args.run_dir)
    event_dt = str_to_datetime(args.timestamp)

    event_df = _load_event_list(Path(args.event_list))
    check_event(event_df, event_dt, args.allow_non_event, Path(args.event_list))

    attention = load_attention(run_dir)

    flare_catalog_df = _load_flare_catalog(Path(args.flare_catalog))
    raw_flare_catalog_df = _load_raw_per_ar_catalog(RAW_PER_AR_CATALOG)
    if pd.Timestamp(event_dt) >= FLARE_CATALOG_CUTOFF:
        print(
            f"[flare labels] {args.timestamp} is on/after {FLARE_CATALOG_CUTOFF.date()} — "
            "outside the flare catalog's coverage, per-AR flare-outcome annotations will be skipped for these frames."
        )

    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "attention" / f"timeline_{args.timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    n_hours = args.num_hours if args.num_hours is not None else args.n_hours
    frame_dts = [event_dt - timedelta(hours=h) for h in range(n_hours, -1, -1)]
    tasks = []
    for dt in frame_dts:
        ts_str = dt.strftime("%Y%m%d_%H00")
        try:
            timestamp_key, entry = _find_attention_entry(attention, ts_str)
        except KeyError as exc:
            print(f"[frame {ts_str}] SKIPPED: {exc}")
            continue
        tasks.append({
            "run_dir": str(run_dir),
            "timestamp_key": timestamp_key,
            "entry": entry,
            "timestamp_str": ts_str,
            "channel": args.channel,
            "layer": args.layer,
            "head": args.head,
            "flare_catalog_df": flare_catalog_df,
            "raw_flare_catalog_df": raw_flare_catalog_df,
            "sanity_check": args.sanity_check,
            "output_dir": str(output_dir),
            "color_map_mode": color_map_mode,
            "skip_gif": args.skip_gif,
            "show_ar_labels": not args.no_ar_labels,
        })

    if not tasks:
        print("No frames with attention entries found in the requested window — nothing to render.")
        return 1

    sequence_max_override = None
    if color_map_mode == "sequence_max":
        sequence_max_override = compute_sequence_max_value(
            [t["entry"] for t in tasks], args.layer, args.head,
        )
        print(f"[colormap] sequence_max over {len(tasks)} frame(s) = {sequence_max_override:.3f} — using it as the shared colorbar max for the whole GIF.")
        for t in tasks:
            t["sequence_max_override"] = sequence_max_override

    n_workers = args.workers or min(_default_worker_count(), len(tasks))
    print(f"Rendering {len(tasks)} frames using {n_workers} worker process(es)...")

    from concurrent.futures import ProcessPoolExecutor, as_completed

    results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(_render_one_frame, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            results[result["timestamp_str"]] = result

    have_data = any(r["sharp_nums"] for r in results.values())

    if args.skip_gif:
        print("--skip_gif set — no per-frame PNGs or GIF produced.")
    else:
        ordered_paths = [Path(results[t["timestamp_str"]]["out_path"]) for t in tasks if results[t["timestamp_str"]]["out_path"]]
        n_skipped = len(tasks) - len(ordered_paths)
        if n_skipped:
            print(f"{n_skipped}/{len(tasks)} frame(s) skipped (see warnings above).")

        if ordered_paths:
            gif_path = Path(args.gif_output) if args.gif_output else output_dir / f"{args.timestamp}_{args.channel}_24h.gif"
            build_gif(ordered_paths, gif_path, args.fps)
            print(f"Saved GIF ({len(ordered_paths)} frames) -> {gif_path}")
        else:
            print("All frames failed to render — no GIF produced.")

    if have_data:
        timeseries_path = output_dir / f"{args.timestamp}_{args.channel}_attention_timeseries.png"
        build_timeseries_plot(frame_dts, results, timeseries_path)
        print(f"Saved attention/probability time-series -> {timeseries_path}")
    else:
        print("No frame data available — skipping time-series plot.")

    return 0 if have_data else 1


if __name__ == "__main__":
    raise SystemExit(main())

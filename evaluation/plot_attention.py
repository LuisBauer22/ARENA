"""Plot per-AR attention/interpretability weights over a full-disk image.

For a given timestamp and channel:
  1. loads the full-disk image from SDO_BASE/<yyyy>/<mm>/<yyyymmdd_hh00>.nc
  2. loads the AR bag for that timestamp from AARP_TIMESTAMP_BASE/<yyyy>/<mm>/<timestamp>.h5
  3. loads the matching entry from <run_dir>/attention/val_attention.pt
     (produced by evaluation/extract_attention.py)
  4. draws one rectangle per AR at its (x1_pad, y1_pad, x2_pad, y2_pad) full-disk
     pixel bounding box, shaded by:
       - abmil_attention  -> the AR's softmax attention weight
       - CLS + self-attn  -> the raw Q·K^T score between the CLS token and
                              that AR token (averaged over --layer/--head, or
                              all by default)
       - mean / max aggregation -> NotImplementedError (no attention to show)
  5. optionally re-derives the AR bag order via AggregateARDataset for the
     same timestamp and checks it matches the order recorded during
     extraction — a sanity check that attention index i really corresponds
     to sharp_num[i], since the network itself never sees sharp_num.

For pre-2018 timestamps, AR box flare-outcome annotations are drawn only from
per-AR flares CONFIRMED against the global M/X catalog within +-1h
(NOAA_XRS_MX_flares_covered_by_perAR_labels_1h.csv). If an AR has a flare in the
raw (unconfirmed) per-AR catalog that did not survive that match, this raises an
error rather than silently mislabeling or omitting it — only confirmed matches
are used for evaluation.

The single-frame loading/plotting logic (`load_attention`, `load_frame_inputs`,
`render_attention_plot`) is reused by evaluation/plot_attention_gif.py to render
a 24h timeline of frames leading up to a flare event.

Example
-------
    uv run python evaluation/plot_attention.py \\
        --run_dir $BZ_EXPERIMENTS_ROOT/.../flare_MIL_.../ \\
        --timestamp 20120301_1500 --channel hmi_m
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from surya.utils.visualization_utils import (  # noqa: E402
    CHANNEL_COLORMAPS,
    compute_vmin_vmax,
    load_sdo_image,
    str_to_datetime,
)
from dataloader.aggregate_dataset import AggregateARDataset  # noqa: E402
from dataloader.paths import DATA_ROOT

AARP_TIMESTAMP_BASE = (DATA_ROOT / "AARPs_by_timestamp")
# Per-AR flare-outcome annotations are drawn only from *confirmed* matches -- i.e.
# per-AR (SWAN) flares that also appear in the global M/X flare catalog within +-1h
# (see the comparison in this conversation / data/index_files/aggregate_flare_24h_lookahead_per_AR_confirmed/).
DEFAULT_FLARE_CATALOG = _REPO_ROOT / "data/Flare_dataset/full_disk_dataset/NOAA_XRS_MX_flares_covered_by_perAR_labels_1h.csv"
# Raw (unconfirmed) per-AR catalog, used only to detect the case where an AR has a
# flare in the raw catalog that did NOT survive the confirmation match -- that's
# raised as an error rather than silently plotted or silently omitted.
RAW_PER_AR_CATALOG = _REPO_ROOT / "data/Flare_dataset/per_AR_dataset/all_flare_entries_SWAN_normalized.csv"
# Neither catalog contains flares from 2018 onward; timestamps from 2018 onward
# have no coverage, so flare-outcome annotations are skipped entirely for them
# rather than misleadingly reporting "No M+ Flare in 24h".
FLARE_CATALOG_CUTOFF = pd.Timestamp("2018-01-01")

#already done for:
#.  flare_MIL_7_ch_undersampling_self_attn_CLS_from_scratch/
#   flare_MIL_weighted_sampling_abmil_attn_ImageNet_pretrained_only_EUV/

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="Run dir containing attention/val_attention.pt and train_settings.yaml")
    parser.add_argument("--timestamp", required=True, help="e.g. '20120301_1500' (yyyymmdd_hhmm, minutes assumed 00)")
    parser.add_argument("--channel", default="hmi_m")
    parser.add_argument("--layer", type=int, default=None, help="Self-attn layer index to show (default: mean over all layers)")
    parser.add_argument("--head", type=int, default=None, help="Self-attn head index to show (default: mean over all heads)")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--no_sanity_check", action="store_true", help="Skip re-deriving AR order via the dataloader")
    parser.add_argument("--no_ar_labels", action="store_true", help="Don't annotate AR boxes with their sharp_num")
    parser.add_argument(
        "--colormaps", nargs="+", default=["cividis"],
        help="AR-box colormap(s) to render, one output file per colormap x norm_mode. "
             "'white_red_black' is the historical custom map; any other name is looked up "
             "as a Matplotlib colormap, e.g. one of "
             f"{list(PERCEPTUALLY_UNIFORM_COLORMAPS)} (default: cividis, chosen for "
             "colorblind-accessibility).",
    )
    parser.add_argument(
        "--flare_catalog", default=str(DEFAULT_FLARE_CATALOG),
        help="CSV of pre-2018 M+ class per-AR flares CONFIRMED against the global catalog "
             "(matched_harp_id, matched_per_AR_flare_start, matched_per_AR_flare_class, ...), "
             "used to label each AR box with its next-24h flare outcome. If an AR has an "
             "unconfirmed per-AR flare in the raw catalog, plotting raises an error instead.",
    )
    return parser.parse_args()


def _find_attention_entry(attention: dict, timestamp: str) -> tuple[str, dict]:
    if timestamp in attention:
        return timestamp, attention[timestamp]
    target_dt = str_to_datetime(timestamp)
    for key, entry in attention.items():
        try:
            if str_to_datetime(str(key)) == target_dt:
                return key, entry
        except ValueError:
            continue
    raise KeyError(
        f"No attention entry found for timestamp {timestamp!r} in val_attention.pt "
        f"(has {len(attention)} entries)."
    )


def _load_ar_boxes(h5_path: Path) -> list[dict]:
    """Return list of {sharp_num, x1_pad, y1_pad, x2_pad, y2_pad} sorted by sharp key, matching
    the same sharp_key ordering used in AggregateARDataset.__getitem__."""
    boxes = []
    with h5py.File(h5_path, "r") as f:
        sharp_keys = sorted(k for k in f.keys() if k.startswith("sharp_"))
        for key in sharp_keys:
            grp = f[key]
            if not isinstance(grp, h5py.Group):
                continue
            attrs = grp.attrs
            boxes.append({
                "sharp_num": int(attrs.get("sharp_num", attrs.get("HARPNUM", -1))),
                "x1_pad": float(attrs.get("x1_pad", 0)),
                "y1_pad": float(attrs.get("y1_pad", 0)),
                "x2_pad": float(attrs.get("x2_pad", 0)),
                "y2_pad": float(attrs.get("y2_pad", 0)),
            })
    return boxes


def _attention_values(entry: dict, layer: int | None, head: int | None) -> tuple[np.ndarray, str]:
    method = entry["aggregation_method"]
    if method == "abmil_attention":
        weights = entry["abmil_weights"]
        if weights is None:
            raise ValueError("Entry has aggregation_method=abmil_attention but no abmil_weights saved.")
        return np.asarray(weights), "ABMIL attention weight"
    if method == "CLS":
        qk = entry["self_attn_cls_qk"]
        if qk is None:
            raise ValueError("Entry has aggregation_method=CLS but no self_attn_cls_qk saved.")
        qk = np.asarray(qk)  # (num_layers, num_heads, N)
        layers = [layer] if layer is not None else range(qk.shape[0])
        heads = [head] if head is not None else range(qk.shape[1])
        sub = qk[np.ix_(list(layers), list(heads))]  # (n_layers, n_heads, N)
        values = sub.mean(axis=(0, 1))
        label = "CLS ↔ AR Q·K score"
        label += f" (layer {layer})" if layer is not None else " (mean over layers)"
        label += f" (head {head})" if head is not None else " (mean over heads)"
        return values, label
    raise NotImplementedError(
        f"aggregation_method={method!r} (mean/max pooling) produces no per-AR attention weights to plot."
    )


def _load_flare_catalog(path: Path) -> pd.DataFrame:
    """Load the confirmed-match catalog (NOAA_XRS_MX_flares_covered_by_perAR_labels_1h.csv)
    and normalize its matched_* columns to the harp_id/flare_start/flare_class shape
    the rest of this module expects."""
    df = pd.read_csv(path)
    df = df.rename(columns={
        "matched_harp_id": "harp_id",
        "matched_per_AR_flare_start": "flare_start",
        "matched_per_AR_flare_class": "flare_class",
    })
    df = df.dropna(subset=["harp_id"])
    df["harp_id"] = df["harp_id"].astype(int)
    df["flare_start"] = pd.to_datetime(df["flare_start"])
    return df.drop_duplicates(subset=["harp_id", "flare_start"])[["harp_id", "flare_start", "flare_class"]]


def _load_raw_per_ar_catalog(path: Path) -> pd.DataFrame:
    """Load the raw (unconfirmed) per-AR/SWAN catalog -- used only to detect flares
    that exist per-AR but did NOT survive the +-1h confirmation match against the
    global catalog, so we can raise instead of silently mis-annotating."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["harp_id"])
    df["harp_id"] = df["harp_id"].astype(int)
    df["flare_start"] = pd.to_datetime(df["flare_start"])
    return df[["harp_id", "flare_start", "flare_class"]]


def _raise_if_unconfirmed_flare(
    boxes: list[dict], dt, raw_catalog_df: pd.DataFrame, confirmed_catalog_df: pd.DataFrame,
) -> None:
    """Raise if any AR box has a per-AR flare in [dt, dt+24h) in the raw catalog
    that is not present (same harp_id + flare_start) in the confirmed catalog."""
    window_end = dt + timedelta(hours=24)
    dt_ts = pd.Timestamp(dt)
    for box in boxes:
        sharp_num = box["sharp_num"]
        raw_hits = raw_catalog_df[
            (raw_catalog_df["harp_id"] == sharp_num)
            & (raw_catalog_df["flare_start"] >= dt_ts)
            & (raw_catalog_df["flare_start"] < window_end)
        ]
        if raw_hits.empty:
            continue
        confirmed_hits = confirmed_catalog_df[
            (confirmed_catalog_df["harp_id"] == sharp_num)
            & (confirmed_catalog_df["flare_start"] >= dt_ts)
            & (confirmed_catalog_df["flare_start"] < window_end)
        ]
        if confirmed_hits.empty:
            raise ValueError(
                f"AR {sharp_num} has per-AR flare(s) at {raw_hits['flare_start'].tolist()} "
                f"in the 24h window after {dt_ts}, but none of them are a confirmed match "
                f"against the global flare catalog (see {DEFAULT_FLARE_CATALOG}). "
                "Refusing to plot an unconfirmed event -- only confirmed matches are used "
                "for evaluation."
            )


def is_positive_flare_label(flare_label: str | None) -> bool:
    """True iff `flare_label` (as returned by `_flare_label`) reports an actual
    M+ flare imminent, rather than "No M+ ... imminent" or an unlabeled (None) AR."""
    return flare_label is not None and not flare_label.lower().startswith("no m+")


def _flare_label(sharp_num: int, dt, flare_catalog: pd.DataFrame) -> str:
    """Label an AR box with its outcome in the 24h following `dt`.

    Presence in `flare_catalog` means the HARP emitted an M+ class flare at
    some point (the catalog only contains pre-2018 M+ entries); absence does
    not mean the AR is flare-quiet, only that it's outside the catalog.
    """
    ar_flares = flare_catalog[flare_catalog["harp_id"] == sharp_num]
    if ar_flares.empty:
        return "No M+ flare imminent"

    window_end = dt + timedelta(hours=24)
    dt_ts = pd.Timestamp(dt)
    in_window = ar_flares[(ar_flares["flare_start"] >= dt_ts) & (ar_flares["flare_start"] < window_end)]
    if in_window.empty:
        return "No M+ Flare imminent"

    row = in_window.loc[in_window["flare_start"].idxmin()]
    delta = row["flare_start"] - dt_ts
    hh, rem = divmod(int(delta.total_seconds()), 3600)
    mm = rem // 60
    return f"{row['flare_class']} class Flare in {hh:02d}:{mm:02d}"


def _sanity_check_ar_order(run_dir: Path, timestamp_key: str, h5_sharp_nums: list[int]) -> None:
    cfg_path = run_dir / "train_settings.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    val_ds = AggregateARDataset(
        data_cfg=cfg["data"], model_cfg=cfg.get("model", {}), train_cfg=cfg.get("training", {}),
        mode="val", run_dir=run_dir,
    )
    matches = val_ds._items_df.index[val_ds._items_df["timestamp"].astype(str) == timestamp_key].tolist()
    if not matches:
        # timestamp column may be a pandas Timestamp dtype rather than the raw file_ts
        # string — str(t) renders as "YYYY-MM-DD HH:MM:SS" (space, no "T"), which
        # str_to_datetime() doesn't parse, so compare via pd.Timestamp directly instead.
        target_dt = pd.Timestamp(str_to_datetime(timestamp_key))
        ts_col = pd.to_datetime(val_ds._items_df["timestamp"])
        matches = val_ds._items_df.index[ts_col == target_dt].tolist()
    if not matches:
        print(f"[sanity check] Could not locate timestamp {timestamp_key!r} in val dataset index — skipping.")
        return
    idx = matches[0]
    _ar_tensors, _ar_aux, _labels, meta = val_ds[idx]
    ds_sharp_nums = list(meta["sharp_nums"])
    print(f"[sanity check] dataloader AR order:  {ds_sharp_nums}")
    print(f"[sanity check] direct h5 AR order:   {h5_sharp_nums}")
    if ds_sharp_nums == h5_sharp_nums:
        print("[sanity check] OK — orders match, attention index i really is AR sharp_nums[i].")
    else:
        print("[sanity check] MISMATCH — do not trust the AR<->attention-index mapping below!")


def load_attention(run_dir: Path) -> dict:
    """Load <run_dir>/attention/val_attention.pt (produced by extract_attention.py)."""
    attention_path = run_dir / "attention" / "val_attention.pt"
    if not attention_path.exists():
        raise FileNotFoundError(
            f"{attention_path} not found — run evaluation/extract_attention.py first."
        )
    return torch.load(attention_path, weights_only=False)


def load_frame_inputs(
    run_dir: Path,
    timestamp_key: str,
    entry: dict,
    timestamp_str: str,
    channel: str,
    layer: int | None,
    head: int | None,
    flare_catalog_df: pd.DataFrame | None,
    run_sanity_check: bool = True,
    raw_flare_catalog_df: pd.DataFrame | None = None,
    color_map_mode: str = "fixed_factor",
    load_image: bool = True,
) -> dict:
    """Gather everything `render_attention_plot` needs for one frame: the full-disk
    image, AR boxes, per-AR attention values, and flare-outcome labels.

    `timestamp_key`/`entry` are the result of `_find_attention_entry(attention, timestamp_str)` —
    resolved by the caller so batch callers only need to ship the (small) matched entry
    to worker processes instead of the whole (potentially large) attention dict.

    `load_image=False` skips reading SDO pixel data (`image_data` comes back `None`) —
    for callers that only need the numeric attention/flare-label summary (e.g. a
    time-series-only run), this is the expensive part to skip.
    """
    values, value_label = _attention_values(entry, layer, head)

    dt = str_to_datetime(timestamp_str)
    image_data, _ds, _ts_str, _dt, _header = load_sdo_image(
        dt, channel=channel, downsample_factor=1, load_image=load_image, print_m=False,
    )

    year, month = dt.strftime("%Y"), dt.strftime("%m")
    h5_stem = timestamp_str.strip()
    h5_path = AARP_TIMESTAMP_BASE / year / month / f"{h5_stem}.h5"
    if not h5_path.exists():
        raise FileNotFoundError(f"AR h5 file not found: {h5_path}")
    boxes = _load_ar_boxes(h5_path)
    h5_sharp_nums = [b["sharp_num"] for b in boxes]

    entry_sharp_nums = entry["sharp_nums"]
    if entry_sharp_nums != h5_sharp_nums:
        print(
            f"WARNING: sharp_num order at extraction time ({entry_sharp_nums}) differs from "
            f"the order read directly from {h5_path.name} now ({h5_sharp_nums}). "
            "The two lists should match since both are `sorted(sharp_* keys)` of the same file; "
            "double-check you're pointing at the same AARP base directory used for extraction."
        )
    if len(values) != len(boxes):
        raise ValueError(
            f"Attention vector has {len(values)} entries but {h5_path.name} has {len(boxes)} AR groups."
        )

    if run_sanity_check:
        _sanity_check_ar_order(run_dir, timestamp_key, h5_sharp_nums)

    if flare_catalog_df is not None and pd.Timestamp(dt) < FLARE_CATALOG_CUTOFF:
        if raw_flare_catalog_df is not None:
            _raise_if_unconfirmed_flare(boxes, dt, raw_flare_catalog_df, flare_catalog_df)
        flare_labels = [_flare_label(box["sharp_num"], dt, flare_catalog_df) for box in boxes]
    else:
        flare_labels = [None] * len(boxes)

    return {
        "timestamp_key": timestamp_key,
        "entry": entry,
        "values": values,
        "value_label": value_label,
        "image_data": image_data,
        "boxes": boxes,
        "flare_labels": flare_labels,
        "dt": dt,
        "color_map_mode": color_map_mode,
    }


def sigmoid(logit: float) -> float:
    return 1.0 / (1.0 + np.exp(-float(logit)))


def compute_plot_values(values: np.ndarray, value_label: str, entry: dict, n_ars: int) -> tuple[np.ndarray, str]:
    """Rescale raw attention/QK values into the units actually plotted (and their label)."""
    method = entry["aggregation_method"]
    if method == "abmil_attention" and n_ars > 0:
        # abmil_weights sum to 1, so their scale is mechanically tied to n_ars
        # (uniform attention is 1/n_ars) — rescale to "x uniform" units so the
        # same color always means the same thing regardless of bag size.
        plot_values = values * n_ars
        plot_label = f"{value_label} (relative to uniform 1/{n_ars})"
    else:
        plot_values = values
        plot_label = value_label
    return plot_values, plot_label


def compute_sequence_max_value(entries: list[dict], layer: int | None, head: int | None) -> float:
    """Max plot_value across a whole batch of attention entries (e.g. every frame in a
    24h GIF timeline), so all frames can share one "sequence_max" colorbar normalization
    instead of each frame normalizing to its own max. `entry["sharp_nums"]` gives the AR
    count for free, so this doesn't need to touch any h5/image files."""
    global_max = 0.0
    for entry in entries:
        values, value_label = _attention_values(entry, layer, head)
        n_ars = len(entry.get("sharp_nums", values))
        plot_values, _ = compute_plot_values(values, value_label, entry, n_ars)
        if len(plot_values) > 0:
            global_max = max(global_max, float(np.max(plot_values)))
    return global_max


PERCEPTUALLY_UNIFORM_COLORMAPS = ("viridis", "inferno", "cividis")


def _resolve_attn_colormap(attn_colormap: str) -> mcolors.Colormap:
    """Resolve the colormap used to shade AR attention boxes.

    "white_red_black" (the historical default) is a custom diverging-looking
    map built for the fixed_factor norm; any other name is looked up as a
    Matplotlib colormap (e.g. one of PERCEPTUALLY_UNIFORM_COLORMAPS).
    """
    if attn_colormap == "white_red_black":
        return mcolors.LinearSegmentedColormap.from_list(
            "white_red_black", [(0.0, "black"), (0.4, "red"), (1.0, "white")]
        )
    return plt.get_cmap(attn_colormap)


def render_attention_plot(
    image_data: np.ndarray,
    channel: str,
    boxes: list[dict],
    values: np.ndarray,
    value_label: str,
    entry: dict,
    flare_labels: list[str | None],
    timestamp_key: str,
    out_path: Path,
    norm_mode: str = "fixed_factor",
    sequence_max_override: float | None = None,
    attn_colormap: str = "cividis",
    show_ar_labels: bool = True,
) -> Path:
    """Draw one full-disk frame with per-AR attention-shaded boxes and save it to `out_path`.

    `norm_mode`:
      - "fixed_factor": colormap normalized to [0, max_factor * mean(plot_values)]
        (max_factor hard-coded below) — same color means the same thing across plots.
      - "sequence_max": colormap normalized to [0, max(plot_values)]. By default that max
        is taken over this frame only; pass `sequence_max_override` (e.g. the max over an
        entire 24h GIF timeline, computed once up front) to use a shared max across frames
        instead of a per-frame one.

    `attn_colormap`: name of the colormap used to shade AR boxes -- either "white_red_black"
    (the historical black/red/white map) or any Matplotlib colormap name, e.g. one of
    PERCEPTUALLY_UNIFORM_COLORMAPS ("viridis", "inferno", "cividis").

    `show_ar_labels`: annotate each AR box with its sharp_num (bottom-left corner).
    """
    cmap_img = CHANNEL_COLORMAPS.get(channel, "gray")
    px_vmin, px_vmax = compute_vmin_vmax(image_data)
    norm_img = mcolors.Normalize(vmin=px_vmin, vmax=px_vmax)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(image_data, origin="lower", interpolation="nearest", cmap=cmap_img, norm=norm_img)

    n_ars = len(boxes)
    plot_values, plot_label = compute_plot_values(values, value_label, entry, n_ars)

    if norm_mode == "fixed_factor":
        # White at 0, red at the uniform-average value, black at max_factor x the average
        # (the most extreme value observed so far) — a fixed color mapping so the
        # same color always means the same thing across plots.
        avg_value = float(np.mean(plot_values)) if n_ars > 0 else 0.0
        max_factor = 6.7 #4.6#2.89
        v_max = max_factor * avg_value if avg_value > 0 else 1.0
        if n_ars > 0 and max(plot_values) > v_max:
            print(
                f"WARNING: max attention value {max(plot_values):.3f} exceeds v_max={v_max:.3f} "
                f"({max_factor} x the mean) — color mapping will saturate."
            )
        plot_label = f"{plot_label} (norm: 0-{max_factor}x mean)"
    elif norm_mode == "sequence_max":
        if sequence_max_override is not None:
            # Shared max over an entire multi-frame sequence (e.g. a 24h GIF timeline),
            # computed once up front -- color mapping is comparable across those frames.
            v_max = sequence_max_override if sequence_max_override > 0 else 1.0
            if n_ars > 0 and max(plot_values) > v_max:
                print(
                    f"WARNING: max attention value {max(plot_values):.3f} exceeds the "
                    f"sequence-wide v_max={v_max:.3f} — color mapping will saturate."
                )
            plot_label = f"{plot_label} (norm: 0-max over sequence)"
        else:
            # Normalized to this frame's own max value -- color mapping is only
            # comparable within this single plot, not across plots.
            v_max = float(max(plot_values)) if n_ars > 0 and max(plot_values) > 0 else 1.0
            plot_label = f"{plot_label} (norm: 0-max of this frame)"
    else:
        raise ValueError(f"Unknown norm_mode={norm_mode!r}")

    attn_cmap = _resolve_attn_colormap(attn_colormap)
    attn_norm = mcolors.Normalize(vmin=0.0, vmax=v_max)

    for box, val, flare_label in zip(boxes, plot_values, flare_labels):
        color = attn_cmap(attn_norm(val))
        rect = mpatches.Rectangle(
            (box["x1_pad"], box["y1_pad"]),
            box["x2_pad"] - box["x1_pad"],
            box["y2_pad"] - box["y1_pad"],
            linewidth=2.0,
            edgecolor=color,
            facecolor=color,
            alpha=0.35,
        )
        ax.add_patch(rect)
        if show_ar_labels:
            ax.annotate(
                f"AR {box['sharp_num']}",
                xy=(box["x1_pad"], box["y1_pad"]),
                xytext=(2, 2),
                textcoords="offset points",
                color="yellow",
                fontsize=7,
                fontweight="bold",
            )
        if flare_label is not None:
            ax.annotate(
                flare_label,
                xy=(box["x1_pad"], box["y2_pad"]),
                xytext=(2, 2),
                textcoords="offset points",
                color="cyan",
                fontsize=7,
                fontweight="bold",
            )

    cb = fig.colorbar(plt.cm.ScalarMappable(norm=attn_norm, cmap=attn_cmap), ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(plot_label, fontsize=9)

    label = entry.get("label")
    logit = entry.get("logit")
    prob = sigmoid(logit) if logit is not None else None
    prob_str = f"{prob:.3f}" if prob is not None else "None"
    ax.set_title(f"{channel} | {timestamp_key} | label={label} prob={prob_str}", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir)

    attention = load_attention(run_dir)
    timestamp_key, entry = _find_attention_entry(attention, args.timestamp)

    flare_catalog_df = _load_flare_catalog(Path(args.flare_catalog))
    raw_flare_catalog_df = _load_raw_per_ar_catalog(RAW_PER_AR_CATALOG)
    if pd.Timestamp(str_to_datetime(args.timestamp)) >= FLARE_CATALOG_CUTOFF:
        print(
            f"[flare labels] {args.timestamp} is on/after {FLARE_CATALOG_CUTOFF.date()} — "
            "outside the flare catalog's coverage, skipping flare-outcome annotations."
        )

    frame = load_frame_inputs(
        run_dir=run_dir,
        timestamp_key=timestamp_key,
        entry=entry,
        timestamp_str=args.timestamp,
        channel=args.channel,
        layer=args.layer,
        head=args.head,
        flare_catalog_df=flare_catalog_df,
        run_sanity_check=not args.no_sanity_check,
        raw_flare_catalog_df=raw_flare_catalog_df,
    )

    base_out_path = Path(args.output) if args.output else run_dir / "attention" / f"{args.timestamp}_{args.channel}_attention.png"
    for norm_mode, norm_suffix in (("fixed_factor", "fixed_factor"), ("sequence_max", "seq_max")):
        for colormap in args.colormaps:
            out_path = base_out_path.with_name(f"{base_out_path.stem}_{norm_suffix}_{colormap}{base_out_path.suffix}")
            render_attention_plot(
                image_data=frame["image_data"],
                channel=args.channel,
                boxes=frame["boxes"],
                values=frame["values"],
                value_label=frame["value_label"],
                entry=frame["entry"],
                flare_labels=frame["flare_labels"],
                timestamp_key=frame["timestamp_key"],
                out_path=out_path,
                norm_mode=norm_mode,
                show_ar_labels=not args.no_ar_labels,
                attn_colormap=colormap,
            )
            print(f"Saved -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

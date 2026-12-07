"""
Plot per-AR attention weights over a full-disk SDO image.

Minimal, self-contained version of the original cluster script: takes a
timestamp, channel, and attention checkpoint, and draws one rectangle per
active region (AR) at its full-disk pixel bounding box, shaded by that AR's
attention weight.

Inputs (see ../data/ and ../../global_data/):
  1. full-disk image:      data/full_disk_images/<yyyy>/<mm>/<timestamp>.nc
  2. AR bounding boxes:    data/AARP_cutouts/<yyyy>/<mm>/<timestamp>.h5
  3. attention checkpoint: a val_attention.pt dict keyed by timestamp, each
     entry holding sharp_nums / aggregation_method / abmil_weights /
     self_attn_cls_qk (produced by the model's evaluation/extract_attention.py)
  4. per-AR flare catalog: global_data/Flare_dataset/per_AR_dataset/all_flare_entries_SWAN_normalized.csv
     (raw/unconfirmed SWAN per-AR M/X flare entries -- NOT cross-checked against the
     global M/X catalog, so an AR box with no flare label just means no matching entry
     was found in this catalog, not that the AR was confirmed quiet)

Only two aggregation methods produce per-AR weights to plot:
  - "abmil_attention" -> the AR's softmax attention weight
  - "CLS"             -> the raw Q.K^T score between the CLS token and that
                          AR token, averaged over all layers/heads

Example
-------
    uv run python "1st_plot_architecture_full_disk_region_heatmap/script/plot_attention.py" \\
        --timestamp 20170907_0100 --channel aia171
"""

from __future__ import annotations

import argparse
import colorsys
from datetime import datetime, timedelta
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
matplotlib.rc_file(str(Path(__file__).resolve().parents[2] / "matplotlibrc_ml"))
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sunpy.visualization.colormaps as sunpy_cm
import torch
import xarray as xr
try:
    from scipy import ndimage as _ndimage
    _SCIPY_AVAILABLE = True
except ImportError:
    _ndimage = None
    _SCIPY_AVAILABLE = False

SCRIPT_DIR = Path(__file__).resolve().parent
PLOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PLOT_DIR.parent

AARP_BASE = PLOT_DIR / "data" / "AARP_cutouts"
SDO_BASE = PLOT_DIR / "data" / "full_disk_images"
DEFAULT_OUTPUT_DIR = PLOT_DIR / "plots"
DEFAULT_ATTENTION_CHECKPOINT = (
    REPO_ROOT / "global_data" / "attention_weights" / "pre_2017_train_2017_val_not_test_run" / "val_attention.pt"
)
DEFAULT_FLARE_CATALOG = (
    REPO_ROOT / "global_data" / "Flare_dataset" / "per_AR_dataset" / "all_flare_entries_SWAN_normalized.csv"
)

# AR boxes manually excluded from the plot, keyed by timestamp -- not real/relevant
# regions (e.g. tiny non-NOAA-numbered fragments overlapping a real AR), rather than
# something derivable from a general size/NOAA-number heuristic.
EXCLUDED_SHARP_NUMS: dict[str, set[int]] = {
    "20170907_0100": {7128},  # 146x66 px, NOAA_AR=0 -- tiny fragment overlapping AR 7115
}

CHANNEL_COLORMAPS = {
    "aia94": sunpy_cm.cmlist["sdoaia94"],
    "aia131": sunpy_cm.cmlist["sdoaia131"],
    "aia171": sunpy_cm.cmlist["sdoaia171"],
    "aia193": sunpy_cm.cmlist["sdoaia193"],
    "aia211": sunpy_cm.cmlist["sdoaia211"],
    "aia304": sunpy_cm.cmlist["sdoaia304"],
    "aia335": sunpy_cm.cmlist["sdoaia335"],
    "aia1600": sunpy_cm.cmlist["sdoaia1600"],
    "hmi_m": plt.get_cmap("Greys_r"),
    "hmi_bx": plt.get_cmap("Greys_r"),
    "hmi_by": plt.get_cmap("Greys_r"),
    "hmi_bz": plt.get_cmap("Greys_r"),
    "hmi_v": plt.get_cmap("bwr"),
}


def alpha_ramp_cmap(
    base_cmap_name: str, gamma: float = 1.5, alpha_min: float = 0.12, alpha_max: float = 0.55, n: int = 256,
) -> mcolors.ListedColormap:
    """Wrap an existing sequential colormap with an alpha ramp from `alpha_min` at 0 (kept
    > 0 so weakly-highlighted regions stay faintly visible instead of vanishing) to
    `alpha_max` at 1 (kept < 1 so the image stays visible underneath even at peak
    attention). gamma>1 delays the climb from alpha_min towards alpha_max."""
    base = plt.get_cmap(base_cmap_name)
    colors = base(np.linspace(0, 1, n))
    colors[:, -1] = alpha_min + (alpha_max - alpha_min) * np.linspace(0, 1, n) ** gamma
    return mcolors.ListedColormap(colors)


def custom_highlight_cmap(alpha_min: float = 0.12, alpha_max: float = 0.55) -> mcolors.LinearSegmentedColormap:
    """Hand-picked alpha_min-at-0 -> alpha_max-at-1 highlight ramp: blue -> magenta -> white,
    floored above 0 and capped below full opacity so every AR box stays visible against its
    background while the underlying image always stays visible through even the strongest box."""
    span = alpha_max - alpha_min
    stops = [
        (0.0, (0.0, 0.0, 1.0, alpha_min)),
        (0.4, (0.2, 0.2, 1.0, alpha_min + 0.4 * span)),
        (0.7, (1.0, 0.0, 1.0, alpha_min + 0.8 * span)),
        (1.0, (1.0, 1.0, 1.0, alpha_max)),
    ]
    return mcolors.LinearSegmentedColormap.from_list(
        "custom_highlight", [(pos, rgba) for pos, rgba in stops]
    )


def highlight_hue_cmap(
    hue: float, alpha_min: float = 0.12, alpha_max: float = 0.55, n: int = 256,
) -> mcolors.ListedColormap:
    """Alpha_min-at-0 -> alpha_max-at-1 highlight ramp at a single, fixed hue and full
    saturation -- only lightness changes along the ramp (a lighter, pastel version of the hue
    at 0 -> the vivid, fully-saturated hue at 1). No black and no desaturated/pale colors
    anywhere, so even low-attention boxes read as clearly, solidly colored rather than dark or
    washed out, while still ending at a bright, saturated color at max value."""
    lightness = np.linspace(0.72, 0.5, n)  # pastel -> vivid (l=0.5, s=1 == fully saturated hue)
    colors = np.array([colorsys.hls_to_rgb(hue, l, 1.0) for l in lightness])
    alpha = alpha_min + (alpha_max - alpha_min) * np.linspace(0, 1, n)
    return mcolors.ListedColormap(np.column_stack([colors, alpha]))


# Hues (0-1, HLS convention) for the fixed-hue highlight_* colormaps below.
_HIGHLIGHT_HUES = {
    "highlight_red": 0.0,
    "highlight_blue": 2 / 3,
    "highlight_cyan": 0.5,
    "highlight_magenta": 5 / 6,
}


# Colormaps whose RGBA alpha channel itself ramps alpha_min (faint but visible) -> alpha_max
# (translucent, never fully opaque) with value, so AR boxes fade in continuously instead of
# using a fixed patch alpha, while the underlying image always stays visible through even the
# strongest box, and no box -- however weak -- fully disappears.
ALPHA_RAMP_COLORMAP_BUILDERS = {
    "alpha_cool": lambda alpha_min, alpha_max: alpha_ramp_cmap("cool", alpha_min=alpha_min, alpha_max=alpha_max),
    "alpha_plasma": lambda alpha_min, alpha_max: alpha_ramp_cmap("plasma", alpha_min=alpha_min, alpha_max=alpha_max),
    "alpha_viridis": lambda alpha_min, alpha_max: alpha_ramp_cmap("viridis", alpha_min=alpha_min, alpha_max=alpha_max),
    "custom_highlight": custom_highlight_cmap,
    **{
        name: (lambda alpha_min, alpha_max, hue=hue: highlight_hue_cmap(hue, alpha_min, alpha_max))
        for name, hue in _HIGHLIGHT_HUES.items()
    },
}


def resolve_attention_cmap(
    colormap: str, alpha_min: float = 0.12, alpha_max: float = 0.55,
) -> tuple[mcolors.Colormap, bool]:
    """Returns (cmap, has_native_alpha_ramp)."""
    if colormap in ALPHA_RAMP_COLORMAP_BUILDERS:
        return ALPHA_RAMP_COLORMAP_BUILDERS[colormap](alpha_min, alpha_max), True
    return plt.get_cmap(colormap), False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timestamp", default ='20170907_0100', help="e.g. '20170907_0100' (yyyymmdd_hhmm)")
    parser.add_argument("--channel", default="aia171", help=f"one of {sorted(CHANNEL_COLORMAPS)}")
    parser.add_argument(
        "--attention_checkpoint", default=str(DEFAULT_ATTENTION_CHECKPOINT),
        help="Path to a val_attention.pt dict keyed by timestamp.",
    )
    parser.add_argument(
        "--colormap", default="highlight_red",
        help="Matplotlib colormap for AR attention boxes, or one of the alpha-ramp "
             f"colormaps: {sorted(ALPHA_RAMP_COLORMAP_BUILDERS)}.",
    )
    parser.add_argument(
        "--highlight_alpha_min", type=float, default=0.22,
        help="Floor opacity (0-1) for alpha-ramp colormaps at zero attention -- kept above 0 "
             "so weakly-highlighted AR boxes stay faintly visible instead of vanishing. "
             "Ignored for regular Matplotlib colormaps (those use a fixed box alpha of 0.35).",
    )
    parser.add_argument(
        "--highlight_alpha_max", type=float, default=0.55,
        help="Peak opacity (0-1) for alpha-ramp colormaps at max attention -- kept below 1 "
             "so the image underneath stays visible even for the strongest AR box. Ignored "
             "for regular Matplotlib colormaps (those use a fixed box alpha of 0.35).",
    )
    parser.add_argument(
        "--flare_catalog", default=str(DEFAULT_FLARE_CATALOG),
        help="Per-AR M/X flare catalog CSV (harp_id, flare_start, flare_class, magnitude, ...), "
             "used to label each AR box with its next-24h flare outcome. Pass '' to disable.",
    )
    parser.add_argument("--show_header", action="store_true", help="Show the title (channel | timestamp | label/prob). Off by default.")
    parser.add_argument(
        "--show_ar_labels", action="store_true",
        help="Annotate each AR box with its sharp_num and next-24h flare outcome. Off by default.",
    )
    parser.add_argument(
        "--remove_zero_background", action=argparse.BooleanOptionalAction, default=True,
        help="Set connected clusters of exact 0.0 pixels larger than --zero_cluster_min_px to "
             "transparent -- removes the flat off-disk background in signed channels like hmi_m. "
             "On by default; pass --no-remove_zero_background to disable.",
    )
    parser.add_argument(
        "--zero_cluster_min_px", type=int, default=10,
        help="Minimum connected-cluster size (pixels) of exact 0.0 to treat as background and "
             "remove with --remove_zero_background. A solid 3x3 block is 9px (default: 10).",
    )
    parser.add_argument("-o", "--output", default=None)
    return parser.parse_args()


def str_to_datetime(timestamp: str) -> datetime:
    return datetime.strptime(timestamp, "%Y%m%d_%H%M")


def compute_vmin_vmax(array: np.ndarray, percentile_low: float = 1.0, percentile_high: float = 99.0) -> tuple[float, float]:
    return float(np.nanpercentile(array, percentile_low)), float(np.nanpercentile(array, percentile_high))


def load_sdo_image(dt: datetime, channel: str) -> np.ndarray:
    """Load one channel's full-disk pixel array from data/full_disk_images/<yyyy>/<mm>/<timestamp>.nc."""
    nc_path = SDO_BASE / dt.strftime("%Y") / dt.strftime("%m") / dt.strftime("%Y%m%d_%H00.nc")
    if not nc_path.exists():
        raise FileNotFoundError(f"Full-disk image not found: {nc_path}")
    with xr.open_dataset(nc_path, engine="h5netcdf", chunks=None, cache=False) as ds:
        if channel not in ds.data_vars:
            raise ValueError(f"Channel {channel!r} not found in {nc_path}. Available: {list(ds.data_vars)}")
        return ds[channel].values


def remove_zero_clusters(image: np.ndarray, min_cluster_px: int = 10) -> np.ndarray:
    """Set connected clusters of exact 0.0 pixels larger than `min_cluster_px` to NaN.
    Signed channels (hmi_m/hmi_bx/hmi_by/hmi_bz/hmi_v) use exactly 0.0 as the flat
    off-disk background; a solid 3x3 block is 9px, so the default of 10 removes any
    larger blob while leaving small same-value clusters of real data untouched.
    Requires scipy; returns the image unchanged if scipy is not installed."""
    if not _SCIPY_AVAILABLE:
        return image
    zero_mask = image == 0.0
    labeled, num_features = _ndimage.label(zero_mask, structure=np.ones((3, 3), dtype=int))
    if num_features == 0:
        return image
    sizes = _ndimage.sum(zero_mask, labeled, index=np.arange(1, num_features + 1))
    remove_labels = np.flatnonzero(sizes > min_cluster_px) + 1
    out = image.astype(float).copy()
    out[np.isin(labeled, remove_labels)] = np.nan
    return out


def load_ar_boxes(timestamp: str) -> list[dict]:
    """Load per-AR full-disk pixel bounding boxes from data/AARP_cutouts/<yyyy>/<mm>/<timestamp>.h5,
    sorted by sharp key -- the same order attention weights were extracted in."""
    dt = str_to_datetime(timestamp)
    h5_path = AARP_BASE / dt.strftime("%Y") / dt.strftime("%m") / f"{timestamp}.h5"
    if not h5_path.exists():
        raise FileNotFoundError(f"AR bounding-box file not found: {h5_path}")
    boxes = []
    with h5py.File(h5_path, "r") as f:
        for key in sorted(k for k in f.keys() if k.startswith("sharp_")):
            attrs = f[key].attrs
            boxes.append({
                "sharp_num": int(attrs.get("sharp_num", attrs.get("HARPNUM", -1))),
                "x1_pad": float(attrs["x1_pad"]),
                "y1_pad": float(attrs["y1_pad"]),
                "x2_pad": float(attrs["x2_pad"]),
                "y2_pad": float(attrs["y2_pad"]),
            })
    return boxes


def load_attention_entry(checkpoint_path: Path, timestamp: str) -> dict:
    attention = torch.load(checkpoint_path, weights_only=False)
    if timestamp not in attention:
        raise KeyError(f"No attention entry for timestamp {timestamp!r} in {checkpoint_path} (has {len(attention)} entries).")
    return attention[timestamp]


def attention_values(entry: dict) -> tuple[np.ndarray, str]:
    method = entry["aggregation_method"]
    if method == "abmil_attention":
        return np.asarray(entry["abmil_weights"]), "ABMIL attention weight"
    if method == "CLS":
        qk = np.asarray(entry["self_attn_cls_qk"])  # (num_layers, num_heads, N)
        return qk.mean(axis=(0, 1)), "CLS <-> AR Q.K score (mean over layers/heads)"
    raise NotImplementedError(f"aggregation_method={method!r} (mean/max pooling) produces no per-AR weights to plot.")


def sigmoid(logit: float) -> float:
    return 1.0 / (1.0 + np.exp(-float(logit)))


def load_flare_catalog(path: Path) -> pd.DataFrame:
    """Load the raw per-AR (SWAN) M/X flare catalog. Not cross-checked against the
    global M/X catalog, so treat it as non-comprehensive: absence of an AR here does
    not mean it was confirmed flare-quiet, only that no matching entry was found."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["harp_id"])
    df["harp_id"] = df["harp_id"].astype(int)
    df["flare_start"] = pd.to_datetime(df["flare_start"])
    df["flare_class"] = df["magnitude"].fillna(df["flare_class"])
    return df[["harp_id", "flare_start", "flare_class"]]


def flare_label(sharp_num: int, dt: datetime, flare_catalog: pd.DataFrame) -> str:
    """Label an AR box with its outcome in the 24h following `dt`, per the (non-comprehensive)
    per-AR flare catalog."""
    window_end = dt + timedelta(hours=24)
    dt_ts = pd.Timestamp(dt)
    ar_flares = flare_catalog[flare_catalog["harp_id"] == sharp_num]
    in_window = ar_flares[(ar_flares["flare_start"] >= dt_ts) & (ar_flares["flare_start"] < window_end)]
    if in_window.empty:
        return "No M+ flare imminent"
    row = in_window.loc[in_window["flare_start"].idxmin()]
    delta = row["flare_start"] - dt_ts
    hh, rem = divmod(int(delta.total_seconds()), 3600)
    mm = rem // 60
    return f"{row['flare_class']} class Flare in {hh:02d}:{mm:02d}"


def render_attention_plot(
    image_data: np.ndarray,
    channel: str,
    boxes: list[dict],
    values: np.ndarray,
    value_label: str,
    entry: dict,
    timestamp: str,
    out_path: Path,
    colormap: str = "cividis",
    highlight_alpha_min: float = 0.12,
    highlight_alpha_max: float = 0.55,
    flare_labels: list[str | None] | None = None,
    show_header: bool = False,
    show_ar_labels: bool = False,
    remove_zero_background: bool = True,
    zero_cluster_min_px: int = 10,
) -> Path:
    """Draw the full-disk frame with per-AR attention-shaded boxes and save it to `out_path`."""
    image_data = image_data.astype(float)
    if remove_zero_background:
        image_data = remove_zero_clusters(image_data, min_cluster_px=zero_cluster_min_px)

    cmap_img = CHANNEL_COLORMAPS.get(channel, "gray")
    if isinstance(cmap_img, str):
        cmap_img = plt.get_cmap(cmap_img)
    if remove_zero_background:
        # NaN'd-out background pixels should render as transparent (showing the white
        # axes background) rather than the colormap's default "bad" color.
        cmap_img = cmap_img.copy()
        cmap_img.set_bad(color="white", alpha=0.0)
    px_vmin, px_vmax = compute_vmin_vmax(image_data)
    norm_img = mcolors.Normalize(vmin=px_vmin, vmax=px_vmax)

    inches_per_pt = 1.0 / 72.27
    fig_width = 167.0 * inches_per_pt
    fig, ax = plt.subplots(figsize=(fig_width, fig_width))
    fig.set_size_inches(fig_width, fig_width)
    ax.set_facecolor("white")
    ax.imshow(image_data, origin="lower", interpolation="nearest", cmap=cmap_img, norm=norm_img)

    n_ars = len(boxes)
    # abmil_weights sum to 1, so their scale is mechanically tied to n_ars (uniform
    # attention is 1/n_ars) -- rescale to "x uniform" units so the same color always
    # means the same thing regardless of bag size.
    if entry["aggregation_method"] == "abmil_attention" and n_ars > 0:
        plot_values = values * n_ars
        plot_label = f"{value_label} (relative to uniform 1/{n_ars})"
    else:
        plot_values = values
        plot_label = value_label

    v_max = float(np.max(plot_values)) if n_ars > 0 and np.max(plot_values) > 0 else 1.0
    plot_label = f"{plot_label} (norm: 0-max of this frame)"

    attn_cmap, has_native_alpha = resolve_attention_cmap(
        colormap, alpha_min=highlight_alpha_min, alpha_max=highlight_alpha_max
    )
    attn_norm = mcolors.Normalize(vmin=0.0, vmax=v_max)

    if flare_labels is None:
        flare_labels = [None] * n_ars

    for box, val, flare_lbl in zip(boxes, plot_values, flare_labels):
        color = attn_cmap(attn_norm(val))  # RGBA
        edge_color = (*color[:3], 1.0)
        face_color = color if has_native_alpha else (*color[:3], 0.35)
        rect = mpatches.Rectangle(
            (box["x1_pad"], box["y1_pad"]),
            box["x2_pad"] - box["x1_pad"],
            box["y2_pad"] - box["y1_pad"],
            linewidth=1.0,
            edgecolor=edge_color,
            facecolor=face_color,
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
            if flare_lbl is not None:
                ax.annotate(
                    flare_lbl,
                    xy=(box["x1_pad"], box["y2_pad"]),
                    xytext=(2, 2),
                    textcoords="offset points",
                    color="cyan",
                    fontsize=7,
                    fontweight="bold",
                )

    cb = fig.colorbar(plt.cm.ScalarMappable(norm=attn_norm, cmap=attn_cmap), ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Attention weight")

    if show_header:
        label = entry.get("label")
        logit = entry.get("logit")
        prob = sigmoid(logit) if logit is not None else None
        prob_str = f"{prob:.3f}" if prob is not None else "None"
        ax.set_title(f"{channel} | {timestamp} | label={label} prob={prob_str}", fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.set_xticks([])
    ax.set_yticks([])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".png"), dpi=140)
    plt.close(fig)
    return out_path


def main() -> int:
    args = parse_args()
    dt = str_to_datetime(args.timestamp)

    entry = load_attention_entry(Path(args.attention_checkpoint), args.timestamp)
    values, value_label = attention_values(entry)

    image_data = load_sdo_image(dt, args.channel)
    boxes = load_ar_boxes(args.timestamp)

    if entry["sharp_nums"] != [b["sharp_num"] for b in boxes]:
        print(
            f"WARNING: sharp_num order at extraction time ({entry['sharp_nums']}) differs from "
            f"the order read from the AR bounding-box file now ({[b['sharp_num'] for b in boxes]})."
        )
    if len(values) != len(boxes):
        raise ValueError(f"Attention vector has {len(values)} entries but found {len(boxes)} AR boxes.")

    excluded = EXCLUDED_SHARP_NUMS.get(args.timestamp, set())
    if excluded:
        keep_mask = np.array([b["sharp_num"] not in excluded for b in boxes])
        boxes = [b for b, keep in zip(boxes, keep_mask) if keep]
        values = values[keep_mask]

    flare_labels = None
    if args.flare_catalog:
        flare_catalog_df = load_flare_catalog(Path(args.flare_catalog))
        flare_labels = [flare_label(box["sharp_num"], dt, flare_catalog_df) for box in boxes]

    out_path = (
        Path(args.output) if args.output
        else DEFAULT_OUTPUT_DIR / f"attention_{args.timestamp}_{args.channel}.pdf"
    )
    render_kwargs = dict(
        boxes=boxes, values=values, value_label=value_label, entry=entry,
        timestamp=args.timestamp, colormap=args.colormap,
        highlight_alpha_min=args.highlight_alpha_min,
        highlight_alpha_max=args.highlight_alpha_max,
        flare_labels=flare_labels, show_header=args.show_header,
        show_ar_labels=args.show_ar_labels,
        remove_zero_background=args.remove_zero_background,
        zero_cluster_min_px=args.zero_cluster_min_px,
    )
    render_attention_plot(image_data=image_data, channel=args.channel, out_path=out_path, **render_kwargs)
    print(f"Saved -> {out_path} (+ .png)")

    if args.channel != "hmi_m":
        hmi_image = load_sdo_image(dt, "hmi_m")
        hmi_out_path = DEFAULT_OUTPUT_DIR / f"attention_{args.timestamp}_hmi_m.pdf"
        render_attention_plot(image_data=hmi_image, channel="hmi_m", out_path=hmi_out_path, **render_kwargs)
        print(f"Saved -> {hmi_out_path} (+ .png)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
plot_time_delta.py
------------------
Visualize the difference between two subsequent images of the same AR, i.e. the
quantity that AggregateARDataset feeds to the encoder with training.use_time_delta:
image(t) - image(t - 2h).

For every channel one row is drawn: image(t - dt) | image(t) | difference.
Images are bilinearly resized to --size x --size (like the dataset does) before differencing.
By default raw (unnormalized) values are shown; the difference uses a diverging colormap
that is symmetric around 0.

Usage
-----
    # by timestamp (files are looked up as <aarp-base>/YYYY/MM/YYYYMMDD_HHMM.h5)
    uv run python data_visualization/plot_time_delta.py \
        --aarp-base data/tiny_test_datasets/ar_aggregate --timestamp "2010-06-12 08:00"

    # by explicit files, a given AR and a subset of channels
    uv run python data_visualization/plot_time_delta.py \
        --file-t a_t.h5 --file-prev a_tminus2h.h5 --ar sharp_1449 --channels hmi_bz aia171
"""

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "time_delta_output"
DEFAULT_DELTA_HOURS = 2.0


def timestamp_to_path(aarp_base: Path, ts: pd.Timestamp) -> Path:
    return aarp_base / f"{ts:%Y}" / f"{ts:%m}" / f"{ts:%Y%m%d_%H%M}.h5"


def load_channel(grp: h5py.Group, channel: str, size: int) -> np.ndarray:
    """Read one channel of an AR group, zero-fill NaNs and bilinearly resize to (size, size)."""
    arr = np.nan_to_num(grp[channel][()].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    t = torch.from_numpy(arr)[None, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


def channel_sort_key(channel: str) -> tuple[int, str]:
    return (0 if channel.startswith("hmi") else 1, channel)


def pick_ar(f_t: h5py.File, f_prev: h5py.File, ar: str | None) -> str:
    common = sorted(set(k for k in f_t if k.startswith("sharp_")) & set(k for k in f_prev if k.startswith("sharp_")))
    if ar is not None:
        if ar not in common:
            raise SystemExit(f"AR '{ar}' not present in both files. Common ARs: {common}")
        return ar
    if not common:
        raise SystemExit("No AR is present in both files, so no difference can be computed.")
    if len(common) > 1:
        print(f"ARs present in both files: {common} -> using {common[0]} (select with --ar)")
    return common[0]


def plot_time_delta(file_t: Path, file_prev: Path, ar: str | None, channels: list[str] | None,
                    size: int, percentile: float, output: Path) -> Path:
    with h5py.File(file_t, "r") as f_t, h5py.File(file_prev, "r") as f_prev:
        ar = pick_ar(f_t, f_prev, ar)
        g_t, g_prev = f_t[ar], f_prev[ar]
        available = sorted((c for c in g_t if c in g_prev and isinstance(g_t[c], h5py.Dataset)), key=channel_sort_key)
        if channels:
            missing = [c for c in channels if c not in available]
            if missing:
                raise SystemExit(f"Channels {missing} not in both files. Available: {available}")
            available = channels
        ts_t = str(f_t.attrs.get("timestamp", file_t.stem))
        ts_prev = str(f_prev.attrs.get("timestamp", file_prev.stem))
        data = [(c, load_channel(g_prev, c, size), load_channel(g_t, c, size)) for c in available]

    fig, axes = plt.subplots(len(data), 3, figsize=(10.5, 3.2 * len(data)), squeeze=False)
    for row, (ch, prev, cur) in zip(axes, data):
        diff = cur - prev
        lo, hi = np.percentile(np.concatenate([prev.ravel(), cur.ravel()]), [100 - percentile, percentile])
        dmax = max(float(np.percentile(np.abs(diff), percentile)), 1e-12)
        panels = [(prev, "gray", lo, hi, f"{ch}  t-dt"), (cur, "gray", lo, hi, f"{ch}  t"),
                  (diff, "RdBu_r", -dmax, dmax, f"{ch}  difference (t - (t-dt))")]
        for ax, (img, cmap, vmin, vmax, title) in zip(row, panels):
            im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(f"{ar}:  {ts_prev}  ->  {ts_t}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved {output}")
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file-t", type=Path, help="h5 file at time t")
    p.add_argument("--file-prev", type=Path, help="h5 file at time t - dt")
    p.add_argument("--aarp-base", type=Path, help="root of the by-timestamp AR files (with --timestamp)")
    p.add_argument("--timestamp", help="time t, e.g. '2010-06-12 08:00' (with --aarp-base)")
    p.add_argument("--hours", type=float, default=DEFAULT_DELTA_HOURS, help="dt in hours (default 2, as in the dataset)")
    p.add_argument("--ar", help="AR group key, e.g. sharp_1449 (default: first AR present in both files)")
    p.add_argument("--channels", nargs="+", help="channels to plot (default: all in the files)")
    p.add_argument("--size", type=int, default=224, help="resize resolution before differencing (default 224)")
    p.add_argument("--percentile", type=float, default=99.0, help="percentile for the color range (default 99)")
    p.add_argument("-o", "--output", type=Path, help="output png (default: data_visualization/time_delta_output/)")
    a = p.parse_args()

    if a.file_t and a.file_prev:
        file_t, file_prev = a.file_t, a.file_prev
    elif a.aarp_base and a.timestamp:
        ts = pd.Timestamp(a.timestamp)
        file_t = timestamp_to_path(a.aarp_base, ts)
        file_prev = timestamp_to_path(a.aarp_base, ts - pd.Timedelta(hours=a.hours))
    else:
        p.error("give either --file-t and --file-prev, or --aarp-base and --timestamp")
    for fp in (file_t, file_prev):
        if not fp.exists():
            raise SystemExit(f"File not found: {fp}")

    output = a.output or DEFAULT_OUTPUT_DIR / f"time_delta_{file_t.stem}_minus_{file_prev.stem}.png"
    plot_time_delta(file_t, file_prev, a.ar, a.channels, a.size, a.percentile, output)


if __name__ == "__main__":
    main()

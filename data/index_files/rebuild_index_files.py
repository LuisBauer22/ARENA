#!/usr/bin/env python3
"""Rebuild the training index files (``total.csv``) from the raw image data.

The full index CSVs are too large to ship with the repository. This script
regenerates them from

  * the image data below ``$BZ_DATA_ROOT`` (scanned in parallel), and
  * the flare catalogues that ship in ``data/Flare_dataset``.

Each index directory gets one ``total.csv`` (columns ``timestamp, filepath,
label, lookahead_hours`` [+ ``harp_id, ar_first_seen`` for per-AR data]). The
train/val/test split is done at load time from the date ranges in the config,
so no separate ``train.csv``/``val.csv`` files are needed.

Steps
-----
1. ``scan``: list every image file below
       $BZ_DATA_ROOT/AARPs/                YYYY/MM/<harp>/SHARP_<harp>_<YYYYMMDD>_<HHMM>.h5
       $BZ_DATA_ROOT/AARPs_by_timestamp/   YYYY/MM/<YYYYMMDD>_<HHMM>.h5
       $BZ_DATA_ROOT/Surya_low_res_data_v2/ YYYY/MM/<YYYYMMDD>_<HHMM>.nc
   with one worker process per month directory, and write
   ``image_files_indices/{AARPs,AARPs_by_timestamp,Surya_full_disk_hourly}/index.csv``.
   Skip with ``--skip-scan`` to reuse existing file indices.
2. Label the scanned files with the event catalogues and write the index
   directories listed in ``DATASETS`` below (select a subset with ``--only``).

Labelling rules (lookahead L = 24 h)
------------------------------------
* flare_ar_24h_lookahead:        1 iff an M/X flare of *this* HARP (SWAN-SF + Flare_DB) starts in (t, t+L]
* flare_ar_24h_lookahead_confirmed_only: as above, but negatives are dropped when a
                                 global M/X flare without per-AR attribution falls in (t, t+L]
                                 and SWAN-SF has no flare for this HARP in (t, t+L]; total.csv ends
                                 2017-12-31 (end of SWAN-SF), total_w_post_2017_confirmed_negatives.csv
                                 holds the full period
* aggregate_flare_24h_lookahead: hourly full-disk label from the NOAA XRS M/X catalogue
* *_2h_cadence:                  the same rows restricted to even hours
* aggregate_flare_24h_lookahead_2h_cadence_n{N}_events: N flares kept (year-proportional, seed 42),
                                 rows in the 24 h before a dropped flare are removed
* full_disk_*:                   same labels, filepath pointing to the full-disk NetCDF file

Usage
-----
    export BZ_DATA_ROOT=/path/to/data        # contains AARPs/, AARPs_by_timestamp/, ...
    uv run python data/index_files/rebuild_index_files.py --workers 16
    uv run python data/index_files/rebuild_index_files.py --skip-scan --only aggregate_flare_24h_lookahead_2h_cadence
    # tiny version from the sample data shipped in data/tiny_test_datasets (see docs/tutorials):
    uv run python data/index_files/rebuild_index_files.py --tiny
    uv run python data/index_files/rebuild_index_files.py --out-dir /tmp/index_files --compare-to data/index_files
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from dataloader.paths import DATA_ROOT  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
FLARE_DIR = DATA_DIR / "Flare_dataset"

SWAN_CSV = FLARE_DIR / "per_AR_dataset/all_flare_entries_SWAN_normalized.csv"
FLARE_DB_CSV = FLARE_DIR / "per_AR_dataset/Flare_DB_normalized.csv"
HOURLY_FLARE_LABELS_CSV = FLARE_DIR / "full_disk_dataset/NOAA_XRS_hourly_labels_MX_Flares_24h_2010-2024.csv"
GLOBAL_MX_FLARES_CSV = FLARE_DIR / "full_disk_dataset/NOAA_XRS_MX_flares_start_times_and_class.csv"
UNCOVERED_FLARES_CSV = FLARE_DIR / "full_disk_dataset/NOAA_XRS_MX_flares_not_covered_by_perAR_labels_1h.csv"

LOOKAHEAD_H = 24
LOOKAHEAD = np.timedelta64(LOOKAHEAD_H, "h")
FLARE_CLASSES = {"M", "X"}
SUBSAMPLE_SEED = 42
SUBSAMPLE_SIZES = (695, 108)
CONFIRMED_ONLY_END = pd.Timestamp("2018-01-01")  # end of SWAN-SF per-AR flare coverage

TS_FMT = "%Y-%m-%d %H:%M:%S"

# ── 1. Parallel scan of the image data ────────────────────────────────────────

# name -> (directory below DATA_ROOT, filename regex, has per-HARP sub-directories)
SCANS = {
    "AARPs": ("AARPs", re.compile(r"^SHARP_(\d+)_(\d{8})_(\d{4})\.h5$"), True),
    "AARPs_by_timestamp": ("AARPs_by_timestamp", re.compile(r"^(\d{8})_(\d{4})\.h5$"), False),
    "Surya_full_disk_hourly": ("Surya_low_res_data_v2", re.compile(r"^(\d{8})_(\d{4})\.nc$"), False),
}


def _scan_month(args: tuple[str, str, str, bool]) -> list[tuple]:
    """Return (harp_id | None, 'YYYYMMDD_HHMM', relative path) for every matching file of one month."""
    root, month_rel, pattern, per_harp = args
    regex = re.compile(pattern)
    month_dir = os.path.join(root, month_rel)
    dirs = [(month_rel, month_dir)]
    if per_harp:
        dirs = [(f"{month_rel}/{e.name}", e.path) for e in os.scandir(month_dir) if e.is_dir()]
    rows = []
    for rel, path in dirs:
        harp = None
        if per_harp:
            try:
                harp = int(os.path.basename(path))
            except ValueError:
                continue
        for e in os.scandir(path):
            m = regex.match(e.name)
            if m is None or not e.is_file():
                continue
            g = m.groups()
            if per_harp:
                rows.append((harp, f"{g[1]}_{g[2]}", f"{rel}/{e.name}"))
            else:
                rows.append((None, f"{g[0]}_{g[1]}", f"{rel}/{e.name}"))
    return rows


def scan_images(name: str, root: Path, workers: int) -> pd.DataFrame:
    _, regex, per_harp = SCANS[name]
    if not root.is_dir():
        raise FileNotFoundError(f"{root} does not exist (set BZ_DATA_ROOT, --data-root or --{name}-dir)")
    months = sorted(
        f"{y.name}/{m.name}"
        for y in os.scandir(root) if y.is_dir() and y.name.isdigit()
        for m in os.scandir(y.path) if m.is_dir() and m.name.isdigit()
    )
    t0 = time.time()
    tasks = [(str(root), m, regex.pattern, per_harp) for m in months]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for chunk in pool.map(_scan_month, tasks, chunksize=1) for r in chunk]
    df = pd.DataFrame(rows, columns=["harp_id", "timestamp", "path"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y%m%d_%H%M")
    df = df.sort_values(["timestamp", "harp_id"] if per_harp else ["timestamp"], kind="mergesort")
    if not per_harp:
        df = df.drop(columns="harp_id").drop_duplicates("timestamp", keep="first")
    print(f"[scan] {name}: {len(df):,} files in {len(months)} month dirs of {root} ({time.time() - t0:.0f}s)")
    return df.reset_index(drop=True)


def write_file_index(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    if "harp_id" in out.columns:
        out = out.rename(columns={"harp_id": "ar_number"})[["ar_number", "timestamp", "path"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def read_file_index(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.rename(columns={"ar_number": "harp_id"})


# ── 2. Event catalogues ───────────────────────────────────────────────────────

def _ns(values) -> np.ndarray:
    return np.asarray(values, dtype="datetime64[ns]").astype("int64")


def events_in_window(t: np.ndarray, events: np.ndarray, closed: str) -> np.ndarray:
    """Boolean mask over timestamps ``t``: any event in (t, t+L] ('right') or [t, t+L) ('left')."""
    ev = np.sort(_ns(events))
    t = _ns(t)
    dt = LOOKAHEAD.astype("timedelta64[ns]").astype("int64")
    if closed == "right":
        lo, hi = np.searchsorted(ev, t, "right"), np.searchsorted(ev, t + dt, "right")
    else:
        lo, hi = np.searchsorted(ev, t, "left"), np.searchsorted(ev, t + dt, "left")
    return hi > lo


def load_per_ar_flares(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        df["harp_id"] = pd.to_numeric(df["harp_id"], errors="coerce")
        df["flare_start"] = pd.to_datetime(df["flare_start"], errors="coerce")
        df["flare_class"] = df["flare_class"].astype(str).str.strip().str.upper()
        df = df.dropna(subset=["harp_id", "flare_start", "flare_class"])
        frames.append(df.loc[df["flare_class"].isin(FLARE_CLASSES), ["harp_id", "flare_start", "flare_class"]])
    out = pd.concat(frames, ignore_index=True).drop_duplicates()
    out["harp_id"] = out["harp_id"].astype(int)
    return out



# ── 3. Index builders ─────────────────────────────────────────────────────────

class Ctx:
    """Lazily loaded inputs shared between builders."""

    def __init__(self, out_dir: Path, file_indices: dict[str, pd.DataFrame]):
        self.out_dir = out_dir
        self.files = file_indices
        self.built: dict[str, pd.DataFrame] = {}

    def by_timestamp(self) -> pd.DataFrame:
        return self.files["AARPs_by_timestamp"].rename(columns={"path": "filepath"})


def _finish(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["lookahead_hours"] = float(LOOKAHEAD_H)
    df["label"] = df["label"].astype(int)
    return df[cols].reset_index(drop=True)


TIMESTAMP_COLS = ["timestamp", "filepath", "label", "lookahead_hours"]
PER_AR_COLS = ["harp_id", "timestamp", "filepath", "label", "lookahead_hours", "ar_first_seen"]


def build_flare_ar(ctx: Ctx) -> pd.DataFrame:
    df = ctx.files["AARPs"].rename(columns={"path": "filepath"}).copy()
    flares = load_per_ar_flares([SWAN_CSV, FLARE_DB_CSV])
    label = np.zeros(len(df), dtype=bool)
    by_harp = {h: g.to_numpy() for h, g in flares.groupby("harp_id")["flare_start"]}
    for h, idx in df.groupby("harp_id").indices.items():
        if h in by_harp:
            label[idx] = events_in_window(df["timestamp"].to_numpy()[idx], by_harp[h], "right")
    df["label"] = label
    df["ar_first_seen"] = df.groupby("harp_id")["timestamp"].transform("min")
    return _finish(df, PER_AR_COLS)


def build_flare_ar_confirmed_only(ctx: Ctx) -> pd.DataFrame:
    base = ctx.built["flare_ar_24h_lookahead"]
    swan = load_per_ar_flares([SWAN_CSV])
    uncovered = pd.read_csv(UNCOVERED_FLARES_CSV, parse_dates=["Flare_Start_Time"])["Flare_Start_Time"]
    t = base["timestamp"].to_numpy()
    unsure_hit = events_in_window(t, uncovered.to_numpy(), "right")
    swan_hit = np.zeros(len(base), dtype=bool)
    for h, idx in base.groupby("harp_id").indices.items():
        ev = swan.loc[swan["harp_id"] == h, "flare_start"].to_numpy()
        if len(ev):
            swan_hit[idx] = events_in_window(t[idx], ev, "right")
    drop = (base["label"].to_numpy() == 0) & ~swan_hit & unsure_hit
    kept = base.loc[~drop].reset_index(drop=True)
    # SWAN-SF per-AR flare labels end in 2017, so after that the "confirmed" rule cannot be checked:
    # total.csv stops at CONFIRMED_ONLY_END; the full-period variant is written alongside.
    write_total(kept, ctx.out_dir / "flare_ar_24h_lookahead_confirmed_only" / "total_w_post_2017_confirmed_negatives.csv")
    return kept.loc[kept["timestamp"] < CONFIRMED_ONLY_END].reset_index(drop=True)


def build_aggregate_flare(ctx: Ctx) -> pd.DataFrame:
    labels = pd.read_csv(HOURLY_FLARE_LABELS_CSV, parse_dates=["timestamp"])
    df = ctx.by_timestamp().merge(labels[["timestamp", "label"]], on="timestamp", how="inner")
    return _finish(df, TIMESTAMP_COLS)


def two_hour_cadence(source: str) -> Callable[[Ctx], pd.DataFrame]:
    def build(ctx: Ctx) -> pd.DataFrame:
        df = ctx.built[source]
        return df.loc[df["timestamp"].dt.hour % 2 == 0].reset_index(drop=True)
    return build


def full_disk(source: str) -> Callable[[Ctx], pd.DataFrame]:
    def build(ctx: Ctx) -> pd.DataFrame:
        fd = ctx.files["Surya_full_disk_hourly"].rename(columns={"path": "fd_path"})
        df = ctx.built[source].merge(fd, on="timestamp", how="inner")
        df["filepath"] = df["fd_path"]
        return df[TIMESTAMP_COLS]
    return build


def _year_proportional_sample(events: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    years = events["Flare_Start_Time"].dt.year
    counts = years.value_counts().sort_index()
    raw = counts / counts.sum() * n
    quota = np.floor(raw).astype(int)
    for y in (raw - quota).sort_values(ascending=False, kind="stable").index[: n - quota.sum()]:
        quota[y] += 1
    keep = []
    for y, q in quota.items():
        keep.extend(rng.choice(events.index[years == y], size=q, replace=False))
    return events.loc[sorted(keep)]


def _before_any(ts: pd.Series, starts: pd.Series) -> np.ndarray:
    """ts in [start - 24h, start] for any start."""
    s = np.sort(starts.to_numpy())
    t = ts.to_numpy()
    i = np.searchsorted(s, t, side="left")
    nxt = s[np.minimum(i, len(s) - 1)]
    return (i < len(s)) & (nxt - t <= LOOKAHEAD)


def flare_event_subset(n: int) -> Callable[[Ctx], pd.DataFrame]:
    def build(ctx: Ctx) -> pd.DataFrame:
        events = pd.read_csv(GLOBAL_MX_FLARES_CSV, parse_dates=["Flare_Start_Time"])
        kept = _year_proportional_sample(events, n, SUBSAMPLE_SEED)
        dropped = events.drop(kept.index)
        out = ctx.out_dir / f"aggregate_flare_24h_lookahead_2h_cadence_n{n}_events" / "kept_flares.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        kept.to_csv(out, index=False)  # same content as data/Flare_dataset/full_disk_dataset/subsampled/flares_n{n}.csv
        df = ctx.built["aggregate_flare_24h_lookahead_2h_cadence"]
        remove = _before_any(df["timestamp"], dropped["Flare_Start_Time"]) & ~_before_any(df["timestamp"], kept["Flare_Start_Time"])
        return df.loc[~remove].reset_index(drop=True)
    return build


# Output directory -> builder, in dependency order.
DATASETS: dict[str, Callable[[Ctx], pd.DataFrame]] = {
    "flare_ar_24h_lookahead": build_flare_ar,
    "flare_ar_24h_lookahead_confirmed_only": build_flare_ar_confirmed_only,
    "aggregate_flare_24h_lookahead": build_aggregate_flare,
    "aggregate_flare_24h_lookahead_2h_cadence": two_hour_cadence("aggregate_flare_24h_lookahead"),
    **{f"aggregate_flare_24h_lookahead_2h_cadence_n{n}_events": flare_event_subset(n) for n in SUBSAMPLE_SIZES},
    "full_disk_flare_24h_lookahead": full_disk("aggregate_flare_24h_lookahead"),
    "full_disk_flare_24h_lookahead_2h_cadence": full_disk("aggregate_flare_24h_lookahead_2h_cadence"),
}
DEPENDS_ON = {
    "flare_ar_24h_lookahead_confirmed_only": ["flare_ar_24h_lookahead"],
    "aggregate_flare_24h_lookahead_2h_cadence": ["aggregate_flare_24h_lookahead"],
    **{f"aggregate_flare_24h_lookahead_2h_cadence_n{n}_events": ["aggregate_flare_24h_lookahead_2h_cadence"] for n in SUBSAMPLE_SIZES},
    "full_disk_flare_24h_lookahead": ["aggregate_flare_24h_lookahead"],
    "full_disk_flare_24h_lookahead_2h_cadence": ["aggregate_flare_24h_lookahead_2h_cadence"],
}
NEEDS_FILES = {
    "flare_ar_24h_lookahead": "AARPs",
    **{k: "Surya_full_disk_hourly" for k in DATASETS if k.startswith("full_disk_")},
}


def with_dependencies(names: list[str]) -> list[str]:
    needed: set[str] = set()
    stack = list(names)
    while stack:
        n = stack.pop()
        if n not in needed:
            needed.add(n)
            stack.extend(DEPENDS_ON.get(n, []))
    return [n for n in DATASETS if n in needed]


def write_total(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    for col in ("timestamp", "ar_first_seen"):
        if col in out.columns:
            out[col] = out[col].dt.strftime(TS_FMT)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def compare(name: str, new: pd.DataFrame, ref_csv: Path) -> None:
    if not ref_csv.exists():
        print(f"    compare: no reference {ref_csv}")
        return
    ref = pd.read_csv(ref_csv)
    new = new.copy()
    for col in ("timestamp", "ar_first_seen"):
        if col in new.columns:
            new[col] = new[col].dt.strftime(TS_FMT)
    cols = [c for c in new.columns if c in ref.columns]
    key = ["timestamp"] + (["harp_id"] if "harp_id" in cols else [])
    m = new[cols].merge(ref[cols], on=key, how="outer", suffixes=("", "_ref"), indicator=True)
    only_new, only_ref = int((m["_merge"] == "left_only").sum()), int((m["_merge"] == "right_only").sum())
    both = m[m["_merge"] == "both"]
    diffs = {}
    for c in (c for c in cols if c not in key):
        a, b = both[c], both[c + "_ref"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            diffs[c] = int((a.astype(float) != b.astype(float)).sum())
        else:
            diffs[c] = int((a.astype(str) != b.astype(str)).sum())
    status = "IDENTICAL" if not (only_new or only_ref or any(diffs.values())) else "DIFFERS"
    print(f"    compare to {ref_csv}: {status} | rows new={len(new):,} ref={len(ref):,} "
          f"only_new={only_new:,} only_ref={only_ref:,} differing values={diffs}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT,
                   help="Root of the image data (default: $BZ_DATA_ROOT, currently %(default)s)")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent,
                   help="Where to write image_files_indices/ and the index directories (default: data/index_files)")
    for scan, (subdir, _, _) in SCANS.items():
        p.add_argument(f"--{scan}-dir", type=Path, default=None, dest=f"dir_{scan}",
                       help=f"Directory to scan for {scan} (default: <data-root>/{subdir})")
    p.add_argument("--tiny", action="store_true",
                   help="Build small indices from the sample images in data/tiny_test_datasets/ into "
                        "data/index_files/tiny/ (shortcut for --AARPs-dir, --AARPs_by_timestamp-dir, --out-dir "
                        "and --only flare_ar_24h_lookahead aggregate_flare_24h_lookahead)")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1),
                   help="Worker processes for the file scan (default: %(default)s)")
    p.add_argument("--skip-scan", action="store_true",
                   help="Reuse <out-dir>/image_files_indices/*/index.csv instead of scanning --data-root")
    p.add_argument("--only", nargs="+", choices=list(DATASETS), metavar="NAME",
                   help="Build only these index directories (and what they depend on). Choices: " + ", ".join(DATASETS))
    p.add_argument("--compare-to", type=Path, default=None,
                   help="Directory with existing index directories to compare the rebuilt total.csv files against")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.tiny:
        tiny = REPO_ROOT / "data" / "tiny_test_datasets"
        args.dir_AARPs = args.dir_AARPs or tiny / "flare_per_ar"
        args.dir_AARPs_by_timestamp = args.dir_AARPs_by_timestamp or tiny / "ar_aggregate"
        if args.out_dir == Path(__file__).resolve().parent:
            args.out_dir = Path(__file__).resolve().parent / "tiny"
        args.only = args.only or ["flare_ar_24h_lookahead", "aggregate_flare_24h_lookahead"]
    names = with_dependencies(args.only or list(DATASETS))
    needed_files = {"AARPs_by_timestamp"} | {NEEDS_FILES[n] for n in names if n in NEEDS_FILES}

    file_indices: dict[str, pd.DataFrame] = {}
    for scan in SCANS:
        if scan not in needed_files:
            continue
        index_csv = args.out_dir / "image_files_indices" / scan / "index.csv"
        if args.skip_scan:
            file_indices[scan] = read_file_index(index_csv)
            print(f"[scan] {scan}: reusing {index_csv} ({len(file_indices[scan]):,} files)")
        else:
            root = getattr(args, f"dir_{scan}") or args.data_root / SCANS[scan][0]
            file_indices[scan] = scan_images(scan, root, args.workers)
            write_file_index(file_indices[scan], index_csv)

    ctx = Ctx(args.out_dir, file_indices)
    for name in names:
        t0 = time.time()
        df = DATASETS[name](ctx)
        df = df.sort_values(["timestamp", "harp_id"] if "harp_id" in df.columns else ["timestamp"], kind="mergesort")
        df = df.reset_index(drop=True)
        ctx.built[name] = df
        out_csv = args.out_dir / name / "total.csv"
        write_total(df, out_csv)
        n_pos = int(df["label"].sum())
        print(f"[build] {name}: {len(df):,} rows, {n_pos:,} positive ({100 * n_pos / max(len(df), 1):.2f}%) "
              f"-> {out_csv} ({time.time() - t0:.1f}s)")
        if args.compare_to is not None:
            compare(name, df, args.compare_to / name / "total.csv")


if __name__ == "__main__":
    main()

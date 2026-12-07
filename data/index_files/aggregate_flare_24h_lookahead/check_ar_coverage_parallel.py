#!/usr/bin/env python3
"""
Same as check_ar_coverage.py, but sizes the process pool to the number of
CPUs actually available to this process (respects cgroup/scheduler affinity,
e.g. condor/slurm allocations), rather than a hardcoded worker count.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import pandas as pd
from dataloader.paths import DATA_ROOT

REPO_DATA = Path(__file__).resolve().parent
AARP_ROOT = (DATA_ROOT / "AARPs_by_timestamp")

INPUTS = ["train.csv", "val.csv", "total.csv"]


def available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def check(fp: str):
    p = AARP_ROOT / fp
    if not p.exists():
        return False, -1
    try:
        with h5py.File(p, "r") as f:
            n = int(f.attrs.get("n_sharps", -2))
        return True, n
    except OSError:
        return True, -3  # exists but unreadable/corrupt


def main() -> None:
    n_workers = available_cpus()
    print(f"Using {n_workers} worker processes (available CPUs)")

    for name in INPUTS:
        in_path = REPO_DATA / name
        df = pd.read_csv(in_path)
        print(f"\n=== {name}: {len(df):,} rows ===")

        t0 = time.time()
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(check, df["filepath"], chunksize=50))
        print(f"  checked in {time.time() - t0:.1f}s")

        df["file_exists"] = [r[0] for r in results]
        df["n_sharps"] = [r[1] for r in results]
        df["has_ar"] = df["file_exists"] & (df["n_sharps"] >= 1)

        n_missing = (~df["file_exists"]).sum()
        n_zero_ar = (df["file_exists"] & (df["n_sharps"] == 0)).sum()
        n_has_ar = df["has_ar"].sum()
        n_unreadable = (df["n_sharps"] == -3).sum()

        print(f"  missing file:         {n_missing:,}")
        print(f"  file exists, 0 ARs:   {n_zero_ar:,}")
        print(f"  unreadable/corrupt:   {n_unreadable:,}")
        print(f"  has >=1 AR:           {n_has_ar:,}  ({100 * n_has_ar / len(df):.2f}%)")

        out_path = REPO_DATA / f"{Path(name).stem}_ar_coverage.csv"
        df.to_csv(out_path, index=False)
        print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()

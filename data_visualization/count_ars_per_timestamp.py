"""
count_ars_per_timestamp.py
--------------------------
Add the number of ARs (SHARP groups) per timestamp file to a copy of the AARPs-by-timestamp index.

Only HDF5 metadata is touched (root group keys + the `n_sharps` attribute); no image
arrays are read, so this is far cheaper than the loaders in plot_aarp.py.

Usage
-----
    uv run python data_visualization/count_ars_per_timestamp.py
    uv run python data_visualization/count_ars_per_timestamp.py --workers 64
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import pandas as pd
from dataloader.paths import DATA_ROOT

DEFAULT_ROOT = (DATA_ROOT / "AARPs_by_timestamp")
DEFAULT_INDEX = Path(
    "data/index_files/image_files_indices/AARPs_by_timestamp/index.csv"
)

_ROOT = DEFAULT_ROOT


def _count_ars(rel_path: str) -> tuple[int, int]:
    """Return (n_ars from group count, n_sharps attr or -1). (-2, -2) on read error."""
    try:
        with h5py.File(_ROOT / rel_path, "r") as f:
            n_groups = sum(1 for k in f.keys() if k.startswith("sharp_"))
            n_attr = int(f.attrs["n_sharps"]) if "n_sharps" in f.attrs else -1
        return n_groups, n_attr
    except Exception as e:  # noqa: BLE001
        print(f"ERROR reading {rel_path}: {e}")
        return -2, -2


def _init(root: str) -> None:
    global _ROOT
    _ROOT = Path(root)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--aarp-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--output", type=Path, default=None,
                   help="Default: <index dir>/index_with_n_ars.csv")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--chunksize", type=int, default=64)
    args = p.parse_args()

    out = args.output or args.index.with_name("index_with_n_ars.csv")
    df = pd.read_csv(args.index)
    paths = df["path"].tolist()
    print(f"{len(paths)} files, {args.workers} workers")

    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(str(args.aarp_root),)) as pool:
        res = list(pool.imap(_count_ars, paths, chunksize=args.chunksize))
    print(f"Done in {time.time() - t0:.1f}s")

    df["n_ars"] = [r[0] for r in res]
    n_err = int((df["n_ars"] == -2).sum())
    n_mismatch = sum(1 for r in res if r[0] >= 0 and r[1] >= 0 and r[0] != r[1])
    print(f"read errors: {n_err}, group-count vs n_sharps-attr mismatches: {n_mismatch}")
    df.to_csv(out, index=False)
    print(f"Wrote {out}")
    print(df["n_ars"].describe())


if __name__ == "__main__":
    main()

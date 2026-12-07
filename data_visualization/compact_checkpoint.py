"""
Convert an old-format pixel_histograms checkpoint (metadata .npz + raw float64 `_ch*.bin`
pixel files) into the compact format written by the current pixel_histograms.py:
one .npz with bin_edges, counts, ch_sum, ch_sum_sq, n_pix, n_processed.

The compact file is enough to plot histograms and to get mean / std / range / percentiles.
The .bin files are only deleted with --delete-bin, and only after the new file was written
and its totals were checked against the pixel files.

Usage:
    uv run python data_visualization/compact_checkpoint.py CHECKPOINT.npz [CHECKPOINT2.npz ...] [--delete-bin]
"""

import argparse
import os
from pathlib import Path

import numpy as np

READ_CHUNK = 1_000_000  # float64 elements per read (~8 MB)


def compact(path: Path, delete_bin: bool) -> None:
    d = np.load(path)
    if "counts" in d.files:
        print(f"{path.name}: already compact, skipping")
        return
    bin_edges = d["bin_edges"]
    n_processed = int(d["n_processed"][0])
    C = int(d["n_channels"][0])
    counts = np.zeros((C, bin_edges.shape[1] - 1), dtype=np.int64)
    ch_sum = np.zeros(C)
    ch_sum_sq = np.zeros(C)
    n_pix = np.zeros(C)
    bin_files = []

    for c in range(C):
        pf = path.with_name(f"{path.stem}_ch{c}.bin")
        bin_files.append(pf)
        remaining = int(d[f"ch_{c}_bytes"][0])  # only committed bytes are valid
        expected = remaining // 8
        with open(pf, "rb") as f:
            while remaining > 0:
                raw = f.read(min(READ_CHUNK * 8, remaining))
                if not raw:
                    break
                remaining -= len(raw)
                x = np.frombuffer(raw, dtype=np.float64)
                counts[c] += np.histogram(x, bins=bin_edges[c])[0]
                ch_sum[c] += x.sum()
                ch_sum_sq[c] += (x ** 2).sum()
                n_pix[c] += len(x)
        if n_pix[c] != expected:
            raise RuntimeError(f"{pf.name}: read {n_pix[c]:.0f} values, expected {expected}; not converting")
        print(f"  ch{c}: {int(n_pix[c]):,} pixels, {int(counts[c].sum()):,} inside the bin range", flush=True)

    tmp = path.with_name(path.stem + ".compact_tmp.npz")
    np.savez(tmp, bin_edges=bin_edges, counts=counts, ch_sum=ch_sum, ch_sum_sq=ch_sum_sq,
             n_pix=n_pix, n_processed=np.array([n_processed]))
    check = np.load(tmp)
    assert np.array_equal(check["counts"], counts) and np.array_equal(check["n_pix"], n_pix)
    os.replace(tmp, path)
    print(f"{path.name}: compact checkpoint written ({path.stat().st_size / 1e3:.0f} kB)")

    if delete_bin:
        for pf in bin_files:
            pf.unlink()
        print(f"{path.name}: deleted {len(bin_files)} .bin files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--delete-bin", action="store_true")
    args = p.parse_args()
    for ck in args.checkpoints:
        compact(ck, args.delete_bin)

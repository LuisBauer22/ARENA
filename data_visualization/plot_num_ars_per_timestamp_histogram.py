"""Histogram of the number of ARs (SHARPs) present in each full-disk timestamp.

Reads the per-timestamp AARP index (data/index_files/image_files_indices/
AARPs_by_timestamp/index.csv), opens each H5 file, and reads the root
attribute ``n_sharps`` (number of ``sharp_*`` groups in that file) written
at AARP-collection time.

Outputs:
  - data_visualization/num_ars_per_timestamp.png   (histogram)
  - data_visualization/num_ars_per_timestamp.csv    (timestamp, n_ars)

Run with:
  uv run python data_visualization/plot_num_ars_per_timestamp_histogram.py
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from dataloader.paths import DATA_ROOT

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_CSV = REPO_ROOT / "data" / "index_files" / "image_files_indices" / "AARPs_by_timestamp" / "index.csv"
AARP_BASE = (DATA_ROOT / "AARPs_by_timestamp")
OUT_DIR = Path(__file__).resolve().parent
OUT_CSV = OUT_DIR / "num_ars_per_timestamp.csv"
OUT_PNG = OUT_DIR / "num_ars_per_timestamp.png"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-csv", type=Path, default=INDEX_CSV)
    parser.add_argument("--aarp-base", type=Path, default=AARP_BASE)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--out-png", type=Path, default=OUT_PNG)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N rows (for testing).")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=os.cpu_count(),
        help="Number of worker processes for parallel H5 reads.",
    )
    parser.add_argument("--chunksize", type=int, default=64, help="Rows per task handed to a worker at once.")
    return parser


def _count_one(args: tuple[str, str]) -> tuple[str, int] | None:
    """Worker function: read n_ars for a single (timestamp, relative h5 path)."""
    timestamp, rel_path, aarp_base_str = args
    h5_path = Path(aarp_base_str) / rel_path
    if not h5_path.exists():
        return None
    with h5py.File(h5_path, "r") as f:
        n_ars = f.attrs.get("n_sharps")
        if n_ars is None:
            n_ars = sum(1 for k in f.keys() if k.startswith("sharp_"))
    return timestamp, int(n_ars)


def _count_chunk(chunk: list[tuple[str, str, str]]) -> list[tuple[str, int]]:
    """Process a chunk of rows in one worker call to amortize IPC overhead."""
    results = []
    for row in chunk:
        r = _count_one(row)
        if r is not None:
            results.append(r)
    return results


def count_ars_per_timestamp(
    index_csv: Path, aarp_base: Path, limit: int | None = None, num_workers: int = 1, chunksize: int = 64
) -> pd.DataFrame:
    df = pd.read_csv(index_csv)
    if limit is not None:
        df = df.head(limit)

    tasks = [(row.timestamp, row.path, str(aarp_base)) for row in df.itertuples(index=False)]

    records: list[dict] = []
    if num_workers <= 1:
        for task in tqdm(tasks, desc="Counting ARs per timestamp"):
            r = _count_one(task)
            if r is not None:
                records.append({"timestamp": r[0], "n_ars": r[1]})
        return pd.DataFrame.from_records(records)

    chunks = [tasks[i : i + chunksize] for i in range(0, len(tasks), chunksize)]
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(_count_chunk, chunk) for chunk in chunks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Counting ARs per timestamp (chunks)"):
            for timestamp, n_ars in future.result():
                records.append({"timestamp": timestamp, "n_ars": n_ars})

    return pd.DataFrame.from_records(records)


def plot_histogram(counts: pd.DataFrame, out_png: Path) -> None:
    max_n = int(counts["n_ars"].max())
    bins = range(0, max_n + 2)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(counts["n_ars"], bins=bins, align="left", color="#2a78d6", edgecolor="white")
    ax.set_xlabel("Number of ARs (SHARPs) in timestamp")
    ax.set_ylabel("Number of timestamps")
    ax.set_title(f"ARs per timestamp (n={len(counts):,} timestamps)")
    ax.set_xticks(range(0, max_n + 1))
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Saved histogram to {out_png}")


def main() -> None:
    args = _build_parser().parse_args()
    print(f"Using {args.num_workers} worker process(es)")
    counts = count_ars_per_timestamp(
        args.index_csv, args.aarp_base, limit=args.limit, num_workers=args.num_workers, chunksize=args.chunksize
    )
    counts.to_csv(args.out_csv, index=False)
    print(f"Saved {len(counts):,} timestamp/n_ars rows to {args.out_csv}")
    print(counts["n_ars"].describe())
    plot_histogram(counts, args.out_png)


if __name__ == "__main__":
    main()

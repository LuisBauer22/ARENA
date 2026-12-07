#!/usr/bin/env python3
"""Build total.csv index files for the full_disk pipeline.

Joins the Surya full-disk file catalog (data/index_files/Surya_full_disk_index_files/
{train,test,validation,leaky_validation}.csv — timestamp -> full-disk relative path,
only rows with present==1.0) against two label sources:
  - data/index_files/Bz_prediction/total.csv                  (southward-Bz / CME task)
  - data/index_files/aggregate_flare_24h_lookahead/total.csv  (flare task)

Writes data/index_files/full_disk_Bz_prediction/total.csv and
       data/index_files/full_disk_flare_24h_lookahead/total.csv
with columns: timestamp, filepath, label, lookahead_hours — sorted by timestamp.
filepath is relative to the full-disk aarp_base and points at the real, on-disk
NetCDF4 files (data variables hmi_m/hmi_bx/hmi_by/hmi_bz/aia131/aia171/aia304 at
the top level, 4096x4096 float32 — same layout h5py/ARDataset already expects).

The catalog's own file_path column is stale — it says ``data/YYYY/MM/HHMM.h5``,
but the actual files under aarp_base
($BZ_DATA_ROOT/Surya_full_data_hourly — NOT ..._hourly_timestamps, which
doesn't exist) are ``YYYY/MM/HHMM.nc``. So besides stripping the catalog's
``data/`` prefix, this also swaps the extension to ``.nc`` (verified 200/200
against real files on disk).

Usage:
    uv run python data/index_files/build_full_disk_total_csv.py
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CATALOG_DIR = ROOT / "data/index_files/Surya_full_disk_index_files"
CATALOG_FILES = ["train.csv", "test.csv", "validation.csv", "leaky_validation.csv"]

LABEL_SOURCES = {
    ROOT / "data/index_files/Bz_prediction/total.csv": ROOT / "data/index_files/full_disk_Bz_prediction/total.csv",
    ROOT / "data/index_files/aggregate_flare_24h_lookahead/total.csv": ROOT / "data/index_files/full_disk_flare_24h_lookahead/total.csv",
}


def load_catalog() -> dict[str, str]:
    """timestamp -> full-disk relative filepath (only rows with present == 1.0)."""
    catalog: dict[str, str] = {}
    n_dupes = 0
    for fname in CATALOG_FILES:
        with open(CATALOG_DIR / fname, newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row["present"] != "1.0":
                    continue
                ts = row["timestamp"]
                fp = row["file_path"]
                if fp.startswith("data/"):
                    fp = fp[len("data/"):]
                if fp.endswith(".h5"):
                    fp = fp[: -len(".h5")] + ".nc"
                if ts in catalog and catalog[ts] != fp:
                    n_dupes += 1
                catalog[ts] = fp
    print(f"Loaded catalog: {len(catalog):,} present timestamps ({n_dupes} conflicting duplicates)")
    return catalog


def build_total_csv(label_csv: Path, out_csv: Path, catalog: dict[str, str]) -> None:
    with open(label_csv, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    out_rows = []
    n_missing = 0
    for row in rows:
        ts = row["timestamp"]
        fp = catalog.get(ts)
        if fp is None:
            n_missing += 1
            continue
        out_rows.append({
            "timestamp": ts,
            "filepath": fp,
            "label": row["label"],
            "lookahead_hours": row["lookahead_hours"],
        })

    out_rows.sort(key=lambda r: r["timestamp"])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["timestamp", "filepath", "label", "lookahead_hours"])
        writer.writeheader()
        writer.writerows(out_rows)

    n_pos = sum(1 for r in out_rows if r["label"] == "1")
    print(
        f"{label_csv} -> {out_csv}: {len(out_rows):,}/{len(rows):,} rows matched a full-disk file "
        f"({n_missing} missing), {n_pos:,} positive ({100 * n_pos / max(len(out_rows), 1):.1f}%)"
    )


def main() -> None:
    catalog = load_catalog()
    for label_csv, out_csv in LABEL_SOURCES.items():
        build_total_csv(label_csv, out_csv, catalog)


if __name__ == "__main__":
    main()

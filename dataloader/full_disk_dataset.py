"""Whole-disk dataset: one full-disk image per timestamp, global label.

A full-disk sample is structurally identical to a FlareARDataset sample — one
file, one image, one label — it just has no per-AR (harp_id) concept. So this
subclasses FlareARDataset directly and reuses everything: total.csv loading,
pandas-vectorized item building, augmentation (augment_negatives/
augment_validation), undersampling, and the pos_weight/class_weights
weighted-sampler properties. ARDataset (composed by the parent) already loads
channels from the TOP LEVEL of the file via h5py — exactly how the real
full-disk files are laid out — so no image-loading override is needed either.

The real full-disk files under aarp_base ($BZ_DATA_ROOT/Surya_full_data_hourly)
are NetCDF4 (.nc), not .h5 — but NetCDF4 is an HDF5 container format, so h5py
opens them transparently regardless of extension; each file has data variables
hmi_m/hmi_bx/hmi_by/hmi_bz/aia131/aia171/aia304 (plus a few unused channels) as
top-level (4096, 4096) float32 arrays. total.csv's filepath column already
points at the real .nc files (see data/index_files/build_full_disk_total_csv.py).

Only the index format differs: full-disk total.csv has no harp_id column (see
data/index_files/build_full_disk_total_csv.py), so index loading is overridden
to accept timestamp/filepath/label/lookahead_hours and fill in a placeholder
harp_id (unused beyond FlareARDataset.__getitem__'s meta dict). There is no
legacy pre-split index format for this pipeline, so that fallback is disabled.
split_per_ar is not supported — there's no AR to group by.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .flare_ar_dataset import FlareARDataset


class FullDiskARDataset(FlareARDataset):
    """One full-disk image + one global label per timestamp (see module docstring)."""

    def _load_total_csv(
        self,
        total_csv: Path,
        date_range: tuple[str, str],
        split: list | None,
        split_per_ar: bool,
        mode: str,
    ) -> pd.DataFrame:
        if split_per_ar:
            raise ValueError("split_per_ar is not supported for FullDiskARDataset — there is no per-AR concept.")

        print(
            f"Loading FullDiskARDataset (mode={mode}) from {total_csv} "
            f"with date range {date_range[0]} to {date_range[1]} and split {split}"
        )
        df = pd.read_csv(total_csv)

        required_cols = {"timestamp", "filepath", "label", "lookahead_hours"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns in {total_csv}: {missing}")

        df = df.replace(r"^\s*$", pd.NA, regex=True)
        df = df.dropna(subset=["timestamp", "filepath", "label", "lookahead_hours"])
        df["label"] = pd.to_numeric(df["label"], errors="coerce")
        df["lookahead_hours"] = pd.to_numeric(df["lookahead_hours"], errors="coerce")
        df = df.dropna(subset=["label", "lookahead_hours"])
        df["label"] = df["label"].astype(int)
        df["filepath"] = df["filepath"].astype(str).str.strip()
        # No per-AR concept for full-disk samples — placeholder so
        # FlareARDataset.__getitem__'s meta-dict access works unchanged.
        df["harp_id"] = 0

        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        start_dt = pd.to_datetime(date_range[0])
        end_dt = pd.to_datetime(date_range[1])
        df = df[(df["timestamp"] >= start_dt) & (df["timestamp"] <= end_dt)]

        split_ranges = self._normalize_split_ranges(split)
        if split_ranges:
            df = self._filter_by_split_ranges(df, split_ranges, "timestamp")

        return df

    def _load_legacy_split_csvs(
        self,
        index_dir: Path,
        date_range: tuple[str, str],
        split: list | None,
        split_per_ar: bool,
        mode: str,
    ) -> pd.DataFrame:
        raise FileNotFoundError(
            f"FullDiskARDataset requires {index_dir}/total.csv — there is no legacy "
            "pre-split index format for the full-disk pipeline "
            "(see data/index_files/build_full_disk_total_csv.py)."
        )

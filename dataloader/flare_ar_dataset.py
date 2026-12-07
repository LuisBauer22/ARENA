"""Per-AR flare prediction dataset: binary M/X forecasting.

Observation timeline and labels are read either from a single pre-built
``total.csv`` (preferred — see data/index_files/build_per_ar_total_csv.py) or,
for index directories that don't have one yet, from the legacy pre-split
``train_by_date_direct.csv`` / ``val_by_date_direct.csv`` /
``train_by_first_AR_timestamp.csv`` / ``val_by_first_AR_timestamp.csv`` files
(kept for backwards compatibility with existing configs).

total.csv columns:
    harp_id, timestamp, filepath (relative to aarp_base), label, lookahead_hours,
    ar_first_seen (first-occurrence timestamp of that harp_id — optional, only
    required when split_per_ar=True)

Labelling rule (baked into the index):
    label = 1  iff  any M/X flare occurs for this HARP within (t, t + lookahead_hours]
    label = 0  otherwise
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

from .ar_dataset import (
    ARDataset,
    AUG_NONE, AUG_FLIP_X, AUG_FLIP_Y, AUG_ROT90, AUG_ROT180, AUG_ROT270, AUG_ROT5, AUG_ROT355, AUG_ROT10, AUG_ROT350,
    AUG_BLUR, AUG_NOISE, _AUG_NAMES, AUG_CODE_MAP,
    transform_position_meta,
)
from .normalization import get_noise_level_for_channel
from dataloader.paths import DATA_ROOT

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_CHANNELS = ["hmi_m", "hmi_bx", "hmi_by", "hmi_bz", "aia131", "aia171", "aia304"]


# ---------------------------------------------------------------------------
# Main dataset
# ---------------------------------------------------------------------------


class FlareARDataset(Dataset):
    """AARP image dataset with pre-computed binary M/X flare labels.

    Loads the observation index either from ``{index_dir}/total.csv`` (preferred:
    one row per (harp_id, timestamp), columns harp_id/timestamp/filepath/label/
    lookahead_hours[/ar_first_seen] — same contract as AggregateARDataset's
    total.csv) or, if that file doesn't exist, from the legacy per-mode CSVs
    (``train_by_date_direct.csv`` etc.) for backwards compatibility.

    Train/val selection with total.csv is done entirely via date-range
    filtering (the ``split``/``date_range`` args) — there is no separate
    per-mode file. When ``split_per_ar=True``, the date-range filter is applied
    to each row's *active region* — via the ``ar_first_seen`` column (the AR's
    first-occurrence timestamp) — instead of the row's own timestamp, so a
    given AR's whole observation history stays in a single split.

    Args:
        index_dir:             directory containing total.csv (preferred) or the legacy
                               per-mode CSV files
        aarp_base:             root of the AARP HDF5 tree; filepaths in the CSVs are
                               relative to this directory
        date_range:            (start, end) ISO date strings to restrict which observations
                               are loaded
        split:                 one date range (start, end) or a list of ranges;
                               supports year-agnostic placeholders like "xxxx-02-01";
                               legacy "train" / "val" strings are also accepted
        channels:              HDF5 datasets to load per file (default: all 4)
        transform:             callable applied to each (C, H, W) float32 tensor
        load_images:           if False, only load the index CSVs and return an empty
                               tensor for the image field
        skip_missing:          silently drop rows whose HDF5 file does not exist on disk
        augmentations:         list of augmentation types to apply to positive samples
                               (e.g., ["flip_x", "flip_y", "rot90", "blur", "noise"]);
                               if None, no augmentations are applied (training only,
                               unless augment_validation=True)
        augment_negatives:     if True, also apply augmentations to negative samples
                               (default: only positives are augmented)
        augment_validation:    if True, also apply augmentations to the validation set
                               (default: only the training set is augmented)
        undersample_negatives: if True, randomly keep only as many negative samples as there
                               are positive samples (counting augmented positives when
                               augmentations is not None); if a float, the ratio of
                               negatives to positives to keep
        seed:                  RNG seed for negative undersampling
    """

    def __init__(
        self,
        index_dir: str | Path,
        aarp_base: str | Path = str(DATA_ROOT / "AARPs"),
        date_range: tuple[str, str] = ("2010-01-01", "2024-12-31"),
        split: list | None = None,
        channels: list[str] | None = None,
        transform: Optional[Callable] = None,
        load_images: bool = True,
        skip_missing: bool = False, #checks wether images actually exist on disk,
        mode: str = "train",
        augmentations: list[str] | None = None,
        augment_negatives: bool = False,
        augment_validation: bool = False,
        undersample_negatives: bool | int = False,
        seed: int = 42,
        split_per_ar: bool = False,
        zero_out_hmi_noise: Optional[float] = None,
        channel_normalization: Optional[str] = None,
        sharp_params: list[str] | None = None,
        use_original_patch_dim: bool = False,
        use_position: bool = False,
        use_fourier_embedding: bool = False,
        log_patch_dim: bool = False,
        #to do: transfer to data_cfg/model_cfg as arguments
    ):
        self.aarp_base = Path(aarp_base)
        self.channels = channels or DEFAULT_CHANNELS
        self.transform = transform
        self.load_images = load_images
        self.mode = mode
        self.augment_validation = augment_validation
        self.augmentations = augmentations if (mode == "train" or (mode == "val" and augment_validation)) else None
        self.augment_negatives = augment_negatives
        self.undersample_negatives = undersample_negatives if mode == "train" else False # don't undersample negatives
        self.channel_normalization = channel_normalization
        self.zero_out_hmi_noise = zero_out_hmi_noise
        self.sharp_params = sharp_params
        self.use_original_patch_dim = use_original_patch_dim
        self.use_position = use_position
        self.use_fourier_embedding = use_fourier_embedding
        self.log_patch_dim = log_patch_dim
        self.split_per_ar = split_per_ar

        index_dir = Path(index_dir)
        total_csv = index_dir / "total.csv"

        if total_csv.exists():
            df = self._load_total_csv(total_csv, date_range, split, split_per_ar, mode)
        else:
            df = self._load_legacy_split_csvs(index_dir, date_range, split, split_per_ar, mode)

        needs_ar_dataset = self.load_images or (self.sharp_params is not None)
        if needs_ar_dataset:
            df = df.copy()
            df["abs_h5_path"] = str(self.aarp_base) + "/" + df["filepath"]
            if skip_missing and self.load_images:
                #checks if images actually exist on disk, and if not, drops those rows from the dataset (with a warning)
                exists = df["abs_h5_path"].apply(lambda p: Path(p).exists())
                n_missing = int((~exists).sum())
                if n_missing:
                    print(f"  [FlareARDataset] skipping {n_missing} missing HDF5 files")
                else:
                    print("  [FlareARDataset] all HDF5 files found")
                df = df[exists]

        self.df = df.reset_index(drop=True)

        # ── Build item list (pandas-vectorized: one row per (sample, aug_code)) ──
        aug_codes: list[int] = []
        if self.augmentations:
            print(f"Using augmentations: {self.augmentations}")
            for aug_name in self.augmentations:
                aug_code = AUG_CODE_MAP.get(aug_name)
                if aug_code is None:
                    raise ValueError(f"Unknown augmentation type: {aug_name}")
                aug_codes.append(aug_code)

        self._items_df = self._build_items(
            self.df, aug_codes, self.undersample_negatives, seed,
            mode=mode, augment_negatives=self.augment_negatives,
        )
        self._item_labels = self._items_df["label"].to_numpy(dtype=np.int32)

        if needs_ar_dataset:
            self._ar_dataset = ARDataset(
                self._items_df["abs_h5_path"].tolist(),
                channels=self.channels,
                transform=self.transform,
                return_meta=True,
                zero_out_hmi_noise=self.zero_out_hmi_noise,
                channel_normalization=self.channel_normalization,
                sharp_params=self.sharp_params,
                load_images=self.load_images,
                use_original_patch_dim=self.use_original_patch_dim,
                use_position=self.use_position,
                use_fourier_embedding=self.use_fourier_embedding,
                log_patch_dim=self.log_patch_dim,
            )
            self.channel_list = self._ar_dataset.channel_list  # [] when load_images=False
        else:
            self._ar_dataset = None
            self.channel_list = None

        n_total   = len(self._items_df)
        n_pos_eff = int((self._items_df["label"] == 1).sum())
        split_str = split or "all"
        aug_str = f" +aug[{','.join(self.augmentations)}]" if self.augmentations else ""
        us_str  = " +undersample" if self.undersample_negatives else ""
        print(
            f"FlareARDataset [{split_str} | {date_range[0]}–{date_range[1]}{aug_str}{us_str}]: "
            f"{n_total:,} samples | {n_pos_eff:,} pos ({100*n_pos_eff/max(n_total,1):.1f}%)"
        )

    # ── Index loading ────────────────────────────────────────────────────────

    def _load_total_csv(
        self,
        total_csv: Path,
        date_range: tuple[str, str],
        split: list | None,
        split_per_ar: bool,
        mode: str,
    ) -> pd.DataFrame:
        print(
            f"Loading FlareARDataset (mode={mode}) from {total_csv} "
            f"with date range {date_range[0]} to {date_range[1]} and split {split}"
        )
        df = pd.read_csv(total_csv)

        required_cols = {"harp_id", "timestamp", "filepath", "label", "lookahead_hours"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns in {total_csv}: {missing}")
        if split_per_ar and "ar_first_seen" not in df.columns:
            raise ValueError(
                f"split_per_ar=True requires an 'ar_first_seen' column in {total_csv} "
                "(see data/index_files/build_per_ar_total_csv.py)"
            )

        df = df.replace(r"^\s*$", pd.NA, regex=True)
        df = df.dropna(subset=["harp_id", "timestamp", "filepath", "label", "lookahead_hours"])
        df["harp_id"] = pd.to_numeric(df["harp_id"], errors="coerce")
        df["label"] = pd.to_numeric(df["label"], errors="coerce")
        df["lookahead_hours"] = pd.to_numeric(df["lookahead_hours"], errors="coerce")
        df = df.dropna(subset=["harp_id", "label", "lookahead_hours"])
        df["harp_id"] = df["harp_id"].astype(int)
        df["label"] = df["label"].astype(int)
        df["filepath"] = df["filepath"].astype(str).str.strip()

        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        start_dt = pd.to_datetime(date_range[0])
        end_dt = pd.to_datetime(date_range[1])
        df = df[(df["timestamp"] >= start_dt) & (df["timestamp"] <= end_dt)]

        if split_per_ar:
            df["ar_first_seen"] = pd.to_datetime(df["ar_first_seen"], errors="coerce")
            df = df.dropna(subset=["ar_first_seen"])
            split_col = "ar_first_seen"
            print("  [FlareARDataset] Using split_per_ar indexing (grouping by ar_first_seen)")
        else:
            split_col = "timestamp"

        split_ranges = self._normalize_split_ranges(split)
        if split_ranges:
            df = self._filter_by_split_ranges(df, split_ranges, split_col)

        return df

    def _load_legacy_split_csvs(
        self,
        index_dir: Path,
        date_range: tuple[str, str],
        split: list | None,
        split_per_ar: bool,
        mode: str,
    ) -> pd.DataFrame:
        """Backwards-compatible loader for index_dirs without a total.csv yet."""
        print(
            f"Loading FlareARDataset (mode={mode}) from {index_dir} [legacy index format — "
            f"no total.csv found] with date range {date_range[0]} to {date_range[1]} and split {split}"
        )
        csv_files = sorted(index_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {index_dir}")
        if split_per_ar:
            csv_file_ending = "by_first_AR_timestamp" #this can only be used per ar
            print("Using split_per_ar indexing")
        else:
            csv_file_ending = "by_date_direct"

        if mode == "train":
            csv_file = index_dir / f"train_{csv_file_ending}.csv"
            print("Using training index CSV:")
            print(csv_file)
        elif mode == "val":
            csv_file = index_dir / f"val_{csv_file_ending}.csv"
            print("Using validation index CSV:")
            print(csv_file)
        else:
            raise ValueError(
                f"Unsupported mode {mode!r} for legacy pre-split index format (no total.csv found). "
                "Expected 'train' or 'val' — mode='test' requires a total.csv index."
            )

        df = pd.read_csv(csv_file)

        required_cols = {"harp_id", "timestamp", "filepath", "label", "lookahead_hours"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns in CSV files: {missing}")

        df = df.replace(r"^\s*$", pd.NA, regex=True)
        df = df.dropna(subset=["harp_id", "timestamp", "filepath", "label", "lookahead_hours"])
        df["harp_id"] = pd.to_numeric(df["harp_id"], errors="coerce")
        df["label"] = pd.to_numeric(df["label"], errors="coerce")
        df["lookahead_hours"] = pd.to_numeric(df["lookahead_hours"], errors="coerce")
        df = df.dropna(subset=["harp_id", "label", "lookahead_hours"])
        df["harp_id"] = df["harp_id"].astype(int)
        df["label"] = df["label"].astype(int)
        df["filepath"] = df["filepath"].astype(str).str.strip()

        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        start_dt = pd.to_datetime(date_range[0])
        end_dt   = pd.to_datetime(date_range[1])
        df = df[(df["timestamp"] >= start_dt) & (df["timestamp"] <= end_dt)]

        split_ranges = self._normalize_split_ranges(split)
        if split_ranges:
            df = self._filter_by_split_ranges(df, split_ranges, "timestamp")

        return df

    # ── Item-list construction ───────────────────────────────────────────────

    @staticmethod
    def _build_items(
        df: pd.DataFrame,
        aug_codes: list[int],
        undersample_negatives: bool | int,
        seed: int,
        mode: str,
        augment_negatives: bool,
    ) -> pd.DataFrame:
        """Vectorized (pandas) item-list construction — mirrors AggregateARDataset._build_items.

        Returns a DataFrame with one row per (sample, aug_code) combination, an
        added ``aug_code`` column, and all original columns (incl. abs_h5_path)
        preserved so __getitem__ / ARDataset indexing stay aligned by position.
        """
        pos_idx = df.index[df["label"] == 1].tolist()
        neg_idx = df.index[df["label"] == 0].tolist()
        print(f"  [FlareARDataset] Building items for dataset with {len(df)} samples")
        print(f"  [FlareARDataset] {len(pos_idx)} positive samples (no augmentation yet)")
        print(f"  [FlareARDataset] {len(neg_idx)} negative samples (no augmentation yet)")

        df = df.copy()
        df["aug_code"] = AUG_CODE_MAP["original"]

        if aug_codes:
            aug_dfs: list[pd.DataFrame] = []
            for aug_code in aug_codes:
                src = df if augment_negatives else df[df["label"] == 1]
                aug_df = src.copy()
                aug_df["aug_code"] = aug_code
                aug_dfs.append(aug_df)
            aug_df_all = pd.concat(aug_dfs, ignore_index=True)
            df = pd.concat([df, aug_df_all], ignore_index=True)
            print(f"  [FlareARDataset] {len(aug_codes)}x "
                  f"{'training' if augment_negatives else 'positive'} datapoints after augmentation")

        if undersample_negatives is not None and undersample_negatives is not False:
            positive_df = df[df["label"] == 1]
            negative_df = df[df["label"] == 0]
            ratio = 1.0 if undersample_negatives is True else float(undersample_negatives)
            num_negative_after = int(len(positive_df) * ratio)
            if num_negative_after <= len(negative_df):
                partial_negative_df = negative_df.sample(n=num_negative_after, random_state=seed)
                df = pd.concat([positive_df, partial_negative_df], ignore_index=True)
                print(f"  [FlareARDataset] undersampling negatives (ratio to positives={ratio}) "
                      f"down from {len(negative_df)} to {len(partial_negative_df)} samples")
            else:
                print(f"  [FlareARDataset] Not enough negatives to undersample to ratio {ratio} "
                      f"(only {len(negative_df)} negatives available). Keeping all negatives.")

        n_pos = int((df["label"] == 1).sum())
        n_neg = int((df["label"] == 0).sum())
        print(f"  [FlareARDataset] Negatives: {n_neg} samples")
        print(f"  [FlareARDataset] Positives: {n_pos} samples")

        return df.reset_index(drop=True)

    # ── Split helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_split_ranges(
        split: str | list[str] | list[list[str]] | None,
    ) -> list[tuple[str, str]] | None:
        if split is None:
            return None

        if isinstance(split, str):
            legacy_ranges = {
                "train": [("xxxx-02-01", "xxxx-12-31")],
                "val": [("xxxx-01-05", "xxxx-01-25")],
            }
            if split not in legacy_ranges:
                raise ValueError(
                    f"Unsupported split value {split!r}. Expected None, 'train', 'val', "
                    "a single (start, end) range, or a list of ranges."
                )
            return legacy_ranges[split]

        if len(split) == 2 and all(isinstance(item, str) for item in split):
            return [(str(split[0]), str(split[1]))]

        normalized: list[tuple[str, str]] = []
        for item in split:
            if len(item) != 2:
                raise ValueError(
                    "Each split range must contain exactly two date strings: (start, end)."
                )
            normalized.append((str(item[0]), str(item[1])))
        return normalized

    @staticmethod
    def _filter_by_split_ranges(
        df: pd.DataFrame, split_ranges: list[tuple[str, str]], column: str,
    ) -> pd.DataFrame:
        """Keep rows whose *column* falls in any (wildcard-year) range in split_ranges."""
        col = df[column]
        year_col = col.dt.year
        per_year_masks = []
        for year in year_col.dropna().unique():
            year_mask = year_col == year
            for start_str, end_str in split_ranges:
                start = pd.to_datetime(start_str.replace("xxxx", str(year)))
                end = pd.to_datetime(end_str.replace("xxxx", str(year)))
                per_year_masks.append(year_mask & col.between(start, end))
        split_mask = pd.concat(per_year_masks, axis=1).any(axis=1)
        return df[split_mask]

    # ── Dataset interface ────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._items_df)

    def __getitem__(self, idx: int):
        row = self._items_df.iloc[idx]
        aug_type = int(row["aug_code"])
        label = torch.tensor(int(row["label"]), dtype=torch.float32)
        meta = {
            "harp_id": int(row["harp_id"]),
            "timestamp": str(row["timestamp"]),
            "filepath": str(row["filepath"]),
            "lookahead_hours": float(row["lookahead_hours"]),
            "aug": _AUG_NAMES[aug_type],
        }

        if self._ar_dataset is None:
            return torch.empty(0), label, meta

        # idx indexes both _items_df and _ar_dataset (built from the same, position-aligned list)
        image, image_meta = self._ar_dataset[idx]

        image = _apply_aug(self.channel_list, image, aug_type)

        # Update spatial position in meta for flip/rotate augmentations, then
        # recompute aux_vec so the model sees consistent position features.
        if aug_type not in (AUG_NONE, AUG_BLUR, AUG_NOISE):
            image_meta = transform_position_meta(image_meta, aug_type)
            if "aux_vec" in image_meta:
                sharp_row = (
                    self._ar_dataset._sharp_array[idx]
                    if self._ar_dataset._sharp_array is not None
                    else None
                )
                new_aux = self._ar_dataset._compute_aux_vec(
                    image_meta["x_dim"], image_meta["y_dim"],
                    image_meta["center_x"], image_meta["center_y"],
                    sharp_row,
                )
                if new_aux is not None:
                    image_meta["aux_vec"] = new_aux

        image_meta.update(meta)

        return image, label, image_meta

    # ── Class-balance helpers ────────────────────────────────────────────────

    @property
    def pos_weight(self) -> torch.Tensor:
        """n_neg / n_pos over the effective item list — for BCEWithLogitsLoss."""
        n_pos = int(self._item_labels.sum())
        n_neg = len(self._item_labels) - n_pos
        if n_pos == 0:
            return torch.tensor(1.0)
        return torch.tensor(n_neg / n_pos, dtype=torch.float32)

    @property
    def class_weights(self) -> torch.Tensor:
        """Per-sample inverse-frequency weights for WeightedRandomSampler."""
        n_pos = int(self._item_labels.sum())
        n_neg = len(self._item_labels) - n_pos
        total = len(self._item_labels)
        w_pos = total / (2 * n_pos) if n_pos > 0 else 1.0
        w_neg = total / (2 * n_neg) if n_neg > 0 else 1.0
        weights = np.where(self._item_labels == 1, w_pos, w_neg).astype(np.float32)
        return torch.from_numpy(weights)



# ── Augmentation ────────────────────────────────────────────────────────

def _rotate_bilinear(image: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """Rotate (C, H, W) counter-clockwise by angle_deg; areas outside the original are zero."""
    angle_rad = math.radians(angle_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    # theta maps output normalized coords → input normalized coords (inverse = CW rotation)
    theta = torch.tensor(
        [[ cos_a, sin_a, 0.0],
         [-sin_a, cos_a, 0.0]],
        dtype=torch.float32,
    ).unsqueeze(0)
    grid = F.affine_grid(theta, image.unsqueeze(0).shape, align_corners=False)
    out = F.grid_sample(
        image.unsqueeze(0), grid,
        mode="bilinear", padding_mode="zeros", align_corners=False,
    )
    return out.squeeze(0)


def _apply_aug(channel_list: list[str], image: torch.Tensor, aug_type: int) -> torch.Tensor:
    """Applies augmentation to all channels of the image (C, H, W)."""
    if aug_type == AUG_NONE:
        return image
    if aug_type == AUG_FLIP_X:
        #polarity invert hmi channels when flipping in x direction=>invert pixel values of hmi channels =>no label change with respect to Bz
        #print(f"Channel list: {channel_list}")
        channel_flip_tensor= torch.tensor([-1.0 if ch.startswith("hmi") else 1.0 for ch in channel_list], dtype=torch.float32, device=image.device)
        #print(f"Channel flip tensor: {channel_flip_tensor}")
        image_w_polarity_inverted_hmi = image * channel_flip_tensor.view(-1, 1, 1) #invert hmi channels
        return torch.flip(image_w_polarity_inverted_hmi, dims=[1])  # flip height dimension
    if aug_type == AUG_FLIP_Y:
        return torch.flip(image, dims=[2])  # flip width dimension
    if aug_type == AUG_ROT90:
        return torch.rot90(image, k=-1, dims=(1, 2))  # 90° clockwise
    if aug_type == AUG_ROT180:
        return torch.rot90(image, k=2, dims=(1, 2))  # 180°
    if aug_type == AUG_ROT270:
        return torch.rot90(image, k=1, dims=(1, 2))  # 270° clockwise
    if aug_type == AUG_ROT5:
        return _rotate_bilinear(image, 5.0)
    if aug_type == AUG_ROT355:
        return _rotate_bilinear(image, -5.0)
    if aug_type == AUG_ROT10:
        return _rotate_bilinear(image, 10.0)
    if aug_type == AUG_ROT350:
        return _rotate_bilinear(image, -10.0)
    if aug_type == AUG_NOISE:
        stds = torch.tensor(
            [get_noise_level_for_channel(ch) for ch in channel_list],
            dtype=image.dtype,
            device=image.device,
        ).view(-1, 1, 1)  # (C, 1, 1) — broadcasts over H and W
        return image + torch.randn_like(image) * stds
    if aug_type == AUG_BLUR:
        return TF.gaussian_blur(image, kernel_size=5, sigma=1.0)
    raise ValueError(f"Unknown aug_type {aug_type}")


# Aliases kept for backward compatibility with train.py imports
SWANFlareDataset     = FlareARDataset
AARPFlareTestDataset = FlareARDataset

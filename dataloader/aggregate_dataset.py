"""Whole-disk flare dataset for MIL aggregation.

Each sample is a timestamp with a bag of AR image tensors and a binary label.
H5 files contain multiple AR groups (``sharp_26``, ``sharp_32``, …) each with
the same channel datasets as single-AR files and per-AR SHARP attributes.

Index CSV format (``train.csv`` / ``val.csv`` in index_dir):
    timestamp  : str  — 'YYYY-MM-DD HH:MM:SS'
    filepath   : str  — path relative to aarp_base
    label      : int  — 1 if event in lookahead window, else 0

Custom collate_fn ``collate_disk_batch`` is provided for use with DataLoader:
  - pads variable-length AR bags to the longest bag in the batch
  - returns a mask tensor so the model can ignore padding positions
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional

import h5py
import numpy as np
import random
import pandas as pd#, DataFrame
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

from .normalization import (
    CHANNEL_LOG1P_STDS,
    CHANNEL_LOG1P_MEANS,
    hist_norm_on_channel_image,
    log1p_norm_single_channel,
    clamp_and_rescale_hmi_channel,
    apply_additive_noise_standardization_to_channel_image,
    get_noise_level_for_channel,
)
from .ar_dataset import (
    _resolve_sharp_norm_stats,
  _AUG_NAMES,
  AUG_CODE_MAP,
  #AUG_BZ_FLIP,
  transform_position_meta,
)
from .flare_ar_dataset import _apply_aug
from dataloader.transforms import no_norm_resize_transform

VALID_CHANNELS = ("hmi_m", "hmi_bx", "hmi_by", "hmi_bz", "aia131", "aia171", "aia304")
DEFAULT_CHANNELS = ["hmi_m", "hmi_bx", "hmi_by", "hmi_bz", "aia131", "aia171", "aia304"]


class AggregateARDataset(Dataset):
    """Aggregate AR dataset loaded from pre-built index CSVs.

    Each sample is a timestamp: a bag of AR tensors from a single H5 file
    that groups all active SHARPs, plus a binary label indicating whether a flare/CME occurs in the lookahead window.

    Args:
        data_cfg:           dataset-related config dict (see config/ar_aggregates/*.yaml)
        model_cfg:          model-related config dict (see config/ar_aggregates/*.yaml)
        train_cfg:          training-related config dict (see config/ar_aggregates/*.yaml)->augmentations, undersampling...
        mode:               'train' or 'val' (determines which index CSV to load)
        skip_missing:       if True, skip samples whose H5 files are missing on disk (with a warning); otherwise raise an error
        seed:               random seed for reproducible undersampling of negatives
    """

    def __init__(
        self,
        data_cfg: dict,
        model_cfg: dict,
        train_cfg: dict,
        run_dir: Path,
        mode: str = "train",
        skip_missing: bool = False,
        seed: int = 42,
    ):
        self.mode = mode
        self.seed = seed

        self.aarp_base = Path(data_cfg.get("aarp_base", ""))
        self.channels = data_cfg.get("channels", DEFAULT_CHANNELS)
        for ch in self.channels:
            if ch not in VALID_CHANNELS:
                raise ValueError(f"Unknown channel '{ch}'. Valid: {VALID_CHANNELS}")
        self.image_format = data_cfg.get("image_format", 224)
        self.transform = no_norm_resize_transform(self.image_format) if isinstance(self.image_format, int) else None
        self.undersample_negatives = train_cfg.get("undersample_negatives", False) and mode == "train" #only undersample during training

        self.channel_normalization = data_cfg.get("channel_normalization", None)
        self.zero_out_hmi_noise = data_cfg.get("zero_out_hmi_noise", None)
        self.use_time_delta = bool(train_cfg.get("use_time_delta", False))
        self.use_original_patch_dim = model_cfg.get("use_original_patch_dim", False)
        self.use_position = model_cfg.get("use_position", False)
        self.use_fourier_embedding = model_cfg.get("use_fourier_embedding", False)
        self.log_patch_dim = model_cfg.get("log_patch_dim", False)
        self.sharp_params = model_cfg.get("sharp_params", None)
        self.sharp_params_norm_stats = model_cfg.get("sharp_params_norm_stats", None)
        if self.use_fourier_embedding:
            pos_dim = 4  # x_hpc_norm, y_hpc_norm, x_size_norm, y_size_norm
        else:
            pos_dim = (2 if self.use_original_patch_dim else 0) + (2 if self.use_position else 0)
        self.aux_dim = pos_dim + (len(self.sharp_params) if self.sharp_params else 0)
        if mode == "test":
            test_date_range = data_cfg.get("test_date_range", None)
            if test_date_range is None:
                raise ValueError("mode='test' requires data_cfg['test_date_range'] to be set")
            self.date_range = self._display_range_bounds(test_date_range)
        else:
            self.date_range = tuple(data_cfg.get("date_range", ["2010-01-01", "2024-12-31"]))
        # Weak-supervision setup: training sees the full (global-label) index, but
        # validation can be pointed at a smaller index with per-AR/instance-confirmed
        # labels via data.val_index_dir. Falls back to data.index_dir when unset, so
        # existing configs (single index for train+val) are unaffected.
        if mode == "val" and data_cfg.get("val_index_dir") is not None:
            index_dir = Path(data_cfg["val_index_dir"])
            print(f"Using separate val_index_dir for validation: {index_dir}")
        else:
            index_dir = Path(data_cfg.get("index_dir", ""))
        if "Bz_prediction_bidir" in index_dir.name:
            print("Using Bz_bidir dataset")
            self.task = "Bz_bidir"
        elif "Bz" in index_dir.name:
            print("Using Bz dataset")
            self.task = "Bz"
        elif "CME_eruption" in index_dir.name:
            print("Using CME eruption dataset")
            self.task = "CME"
        elif "flare" in index_dir.name.lower():
            print("Using flare dataset")
            self.task = "flare"
        elif "Dst" in index_dir.name:
            print("Using Dst dataset")
            self.task = "Dst"
        else:
            raise ValueError(f"Unknown dataset type in index_dir: {index_dir}")
        #csv_file = index_dir / f"{mode}.csv"
        csv_file = index_dir / "total.csv"
        if not csv_file.exists():
            raise FileNotFoundError(f"Index CSV not found: {csv_file}")

        print(f"Loading AggregateARDataset (mode={mode}) from {csv_file} "
             # f"with date range {self.date_range[0]} to {self.date_range[1]}"
              )
        if mode == "train":
            date_range= data_cfg.get("train_date_range", [ ["xxxx-01-01", "xxxx-01-15"], ["xxxx-03-15", "xxxx-12-31"] ])
        elif mode == "val":
            date_range= data_cfg.get("val_date_range", ["xxxx-02-01", "xxxx-02-28"])
        elif mode == "test":
            date_range = data_cfg.get("test_date_range")
        else:
            raise ValueError(f"Unknown mode: {mode}")
        df = pd.read_csv(csv_file)

        # timestamp -> filepath over the *unfiltered* index, so that the (t - 2h) file of the
        # first timestamps in a date range can still be found
        self._prev_filepaths: dict[pd.Timestamp, str] = {}
        if self.use_time_delta:
            all_ts = pd.to_datetime(df["timestamp"], errors="coerce")
            self._prev_filepaths = {
                t: str(fp).strip() for t, fp in zip(all_ts, df["filepath"]) if pd.notna(t)
            }
            print(f"Using time delta in addition to current timestamp")

        required_cols = {"timestamp", "filepath", "label"} if self.task != "Bz_bidir" else {"timestamp", "filepath", "label_neg_bz", "label_pos_bz"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns in {csv_file}: {missing_cols}")

        #Filter by date range
        
        df = self.filter_by_date_range(df, date_range)
        if isinstance (run_dir, str):
            run_dir = Path(run_dir)
        

        df = df.replace(r"^\s*$", pd.NA, regex=True)
        if self.task != "Bz_bidir":
            df = df.dropna(subset=["timestamp", "filepath", "label"])
            df["label"] = pd.to_numeric(df["label"], errors="coerce")
            df = df.dropna(subset=["label"])
            df["label"] = df["label"].astype(int)
        else:
            df = df.dropna(subset=["timestamp", "filepath", "label_neg_bz", "label_pos_bz"])
            df["label_neg_bz"] = pd.to_numeric(df["label_neg_bz"], errors="coerce")
            df["label_pos_bz"] = pd.to_numeric(df["label_pos_bz"], errors="coerce")
            df = df.dropna(subset=["label_neg_bz", "label_pos_bz"])
        df["filepath"] = df["filepath"].astype(str).str.strip()

        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        if mode == "test":
            # test_date_range was already applied above via filter_by_date_range — it is a
            # separate, disjoint range from data.date_range (enforced in train.check_cfg),
            # so no further clipping against self.date_range should happen here.
            self.df = df
        else:
            start_dt = pd.to_datetime(self.date_range[0])
            end_dt = pd.to_datetime(self.date_range[1])
            self.df = df[(df["timestamp"] >= start_dt) & (df["timestamp"] <= end_dt)]

        if self.use_time_delta:
            has_prev = (self.df["timestamp"] - self.TIME_DELTA).isin(self._prev_filepaths.keys())
            print(f" [AggregateARDataset] use_time_delta: dropping {int((~has_prev).sum())} of {len(has_prev)} "
                  f"timestamps without a file at t-{self.TIME_DELTA} in the index")
            self.df = self.df[has_prev]

        self.df.to_csv(run_dir / f"{mode}_datetime_filtered.csv", index=False)
        print(f" Saved filtered dataset index_file to {run_dir / f'{mode}_datetime_filtered.csv'}")

        # Detect which of the requested channels are actually in the first file
        self.channel_list = self._detect_channel_list()
        #self.hmi_idxs = [self.channel_list.index(ch) for ch in self.channel_list if ch.startswith("hmi")]
        n_total = len(self.df)
        if self.task != "Bz_bidir":
            n_pos_timestamps = int((self.df["label"] == 1).sum())
            print(
            f"AggregateARDataset [{self.mode} {self.task} | {self.date_range[0]}–{self.date_range[1]}]: "
            f"{n_total:,} samples | {n_pos_timestamps:,} pos ({100*n_pos_timestamps/max(n_total,1):.1f}%) "
            f"| channels: {self.channel_list}"
        )
        else:
            n_north_bz_timestamps = int((self.df["label_pos_bz"] == 1).sum())
            n_south_bz_timestamps = int((self.df["label_neg_bz"] == 1).sum())
            n_double_bz_timestamps = int(((self.df["label_neg_bz"] == 1) & (self.df["label_pos_bz"] == 1)).sum())
            n_none_bz_timestamps = int(((self.df["label_neg_bz"] == 0) & (self.df["label_pos_bz"] == 0)).sum())
            print(
                f"AggregateARDataset [{self.mode} {self.task} | {self.date_range[0]}–{self.date_range[1]}]: "
                f"{n_total:,} samples | {n_north_bz_timestamps:,} north ({100*n_north_bz_timestamps/max(n_total,1):.1f}%) "
                f"| {n_south_bz_timestamps:,} south ({100*n_south_bz_timestamps/max(n_total,1):.1f}%) "
                f"| {n_double_bz_timestamps:,} double ({100*n_double_bz_timestamps/max(n_total,1):.1f}%) "
                f"| {n_none_bz_timestamps:,} none ({100*n_none_bz_timestamps/max(n_total,1):.1f}%) "
                f"| (no augmentations yet) | \n"
                f"| channels: {self.channel_list}"
            )

        if self.channel_normalization is not None:
            print(f"Using channel normalization: {self.channel_normalization}")
        if self.zero_out_hmi_noise is not None:
            print(f"Zeroing HMI noise below {self.zero_out_hmi_noise} before normalization.")

        augmentations = train_cfg.get("augmentations", None)
        augment_negatives = train_cfg.get("augment_negatives", False)
        augment_validation = train_cfg.get("augment_validation", False)

        aug_codes: list[int] = []
        if augmentations is not None and (mode == "train" or (mode == "val" and augment_validation)):
            for aug_name in augmentations:
                code = AUG_CODE_MAP.get(aug_name)
                if code is None:
                    raise ValueError(f"Unknown augmentation type: {aug_name!r}. Valid: {list(AUG_CODE_MAP)}")
                aug_codes.append(code)
            print(f"AggregateARDataset [{mode}]: {len(aug_codes)} augmentations={augmentations}")
            print(f" {len(aug_codes)+1}x training datapoints after augmentation (original + augmented)") if train_cfg.get("augment_negatives", False) else print(f" {len(aug_codes)+1}x positive training datapoints after augmentation (original + augmented )")
        self.augment_negatives = augment_negatives or (self.mode =="val" and augment_validation) #if validation augmentation is enabled, augment negatives for validation as well
        print(f" Also augmenting negatives") if self.augment_negatives else ""
        self.augment_validation = augment_validation
        print(f" Also augmenting validation") if (self.augment_validation and mode == "val") else ""

        stats = self._build_items(self.df, aug_codes, undersample_negatives=self.undersample_negatives, seed=self.seed,
                                    mode=self.mode, task=self.task, augment_negatives=self.augment_negatives)
        
        self._items_df, self.num_pos, self.num_neg, self.num_southw, self.num_northw, self.num_double_bz = stats #TO-DO: also add double (North+South) ??

        #self.positive_ratio = self.num_pos / max(len(self._items_df), 1)
        #self.negative_ratio = self.num_neg / max(len(self._items_df), 1)
        
        n_total = len(self._items_df)
  
        print(
            f"AggregateARDataset [{mode}] item list: {n_total:,} samples "
            f"| {self.num_pos:,} pos ({100*self.num_pos/max(n_total,1):.1f}%) after augmentation"
            f"| {self.num_neg:,} neg ({100*(self.num_neg)/max(n_total,1):.1f}%) after augmentation"
        )
        if self.task == "Bz_bidir" and self.num_southw is not None and self.num_northw is not None and self.num_double_bz is not None:
            print(
                #f"| {self.num_doubles:,} doubles ({100*self.num_doubles/max(n_total,1):.1f}%) "
                f"| {self.num_northw:,} north ({100*self.num_northw/max(n_total,1):.1f}%) "
                f"| {self.num_southw:,} south ({100*self.num_southw/max(n_total,1):.1f}%) "
                f"| {self.num_double_bz:,} double ({100*self.num_double_bz/max(n_total,1):.1f}%)"
            )  
        df = self.df.copy()
        df["abs_h5_path"] = df["filepath"].apply(lambda p: str(self.aarp_base / p))

        if skip_missing:
            exists = df["abs_h5_path"].apply(lambda p: Path(p).exists())
            n_missing = int((~exists).sum())
            if n_missing:
                print(f"  [AggregateARDataset] skipping {n_missing} missing HDF5 files")
            else:
                print("  [AggregateARDataset] all HDF5 files found")
            df = df[exists]

        self.df = df.reset_index(drop=True)


        self._sharp_norm_stats: pd.DataFrame | None = None
        if self.sharp_params and not self.df.empty:
            norm_path = _resolve_sharp_norm_stats(
                Path(self.df.iloc[0]["abs_h5_path"]), self.sharp_params_norm_stats
            )
            if norm_path is not None:
                stats_df = pd.read_csv(norm_path).set_index("parameter")
                self._sharp_norm_stats = stats_df
                print(f"  [AggregateARDataset] Loaded SHARP norm stats from {norm_path}")

    def _detect_channel_list(self) -> list[str]:
        """Check which requested channels are present in the first H5 file."""
        if self.df.empty:
            return list(self.channels)
        first_path = self.aarp_base / self.df.iloc[0]["filepath"]
        if not first_path.exists():
            return list(self.channels)
        with h5py.File(first_path, "r") as f:
            sharp_keys = [k for k in f.keys() if k.startswith("sharp_")]
            if not sharp_keys:
                return list(self.channels)
            grp = f[sharp_keys[0]]
            if not isinstance(grp, h5py.Group):
                return list(self.channels)
            grp_keys = set(grp.keys())
            return [ch for ch in self.channels if ch in grp_keys]
        
    @staticmethod
    def _build_items(df: pd.DataFrame, aug_codes: list[int], undersample_negatives: bool, seed: int,
                      mode: str, task: str, augment_negatives: bool
                     ) -> tuple[pd.DataFrame, int, int, int|None, int|None, int|None]:
        """keep this as staticmethod so it can be called without instantiating the dataset (e.g. for testing)
            if augmentations are passed, add those to the df with appropriate labels and add the aug_code to the items list
            
            train/validation logic is handled outside of this function, 
            so that the same function can be used for both train and validation datasets"""
        

        if task != "Bz_bidir":
            print(f"  [AggregateARDataset] Building items for dataset with {len(df)} samples")
            pos_idx = df.index[df["label"] == 1].tolist()
            neg_idx = df.index[df["label"] == 0].tolist()
            print(f"  [AggregateARDataset] {len(pos_idx)} positive samples (no augmentation yet)")
            print(f"  [AggregateARDataset] {len(neg_idx)} negative samples (no augmentation yet)")
            num_southw = None
            num_northw = None
            num_double_bz = None

        else:
            print(f"  [AggregateARDataset] Building items for Bz_bidir dataset with {len(df)} samples")
            num_northw = df[df["label_pos_bz"] == 1].shape[0]
            num_non_north_bz = df[df["label_pos_bz"] == 0].shape[0]
            print(f"  [AggregateARDataset] northw. Bz label split {num_northw} north vs {num_non_north_bz} non-north (no augmentation yet)")
            num_southw= df[df["label_neg_bz"] == 1].shape[0]
            num_non_south_bz = df[df["label_neg_bz"] == 0].shape[0]
            print(f"  [AggregateARDataset] southw. Bz label split {num_southw} south vs {num_non_south_bz} non-south (no augmentation yet)")
            
            at_least_one_positive_df = df[(df["label_pos_bz"] == 1) | (df["label_neg_bz"] == 1)]
            print(f"  [AggregateARDataset] At least one positive Bz label split {len(at_least_one_positive_df)} south or north  (no augmentation yet)")
            num_south_and_north_bz = df[(df["label_pos_bz"] == 1) & (df["label_neg_bz"] == 1)].shape[0]
            print(f"  [AggregateARDataset] both positive Bz label {num_south_and_north_bz} south and north  (no augmentation yet)")
            double_neg_df = df[(df["label_pos_bz"] == 0) & (df["label_neg_bz"] == 0)]
            print(f"  [AggregateARDataset] double negative Bz label {len(double_neg_df)} south and north  (no augmentation yet)")


            



        #add extra column for aug_code for all entries being zeros
        df = df.copy()
        df["aug_code"] = AUG_CODE_MAP["original"]

        ###Binary labels
        if aug_codes and num_northw is None and num_southw is None:
            # Labels are unchanged by augmentation (scalar labels have no north/south to swap).
            # Build one slice per aug_code and concat once — avoids O(n²) pd.concat in a loop.
            aug_dfs: list[pd.DataFrame] = []
            for aug_code in aug_codes:
                src = df if augment_negatives else df[df["label"] == 1]
                aug_df = src.copy()
                aug_df["aug_code"] = aug_code
                aug_dfs.append(aug_df)
            aug_df = pd.concat(aug_dfs, ignore_index=True)
            df = pd.concat([df, aug_df], ignore_index=True) #original df + augmented df

        #Multi-label classification for Bz_bidir task
        elif aug_codes and num_northw is not None and num_southw is not None:
            # For flip augmentations, swap label_neg_bz ↔ label_pos_bz as a vectorized column swap.
            # Double-negative count (both labels 0) — the negatives available for the undersampling guard.
            num_double_neg = int(((df["label_neg_bz"] == 0) & (df["label_pos_bz"] == 0)).sum())
            aug_dfs = []
            for aug_code in aug_codes:
                src = df if augment_negatives else df[(df["label_neg_bz"] == 1) | (df["label_pos_bz"] == 1)]
                aug_df = src.copy()
                aug_df["aug_code"] = aug_code

                ### DO NOT CHANGE LABELS, JUST Y-FLIP (NOTHING) AND X-FLIP + POLARITY INV (CANCEL EACH OTHER OUT) => NO LABEL CHANGE
                # if AUG_BZ_FLIP.get(aug_code, False):
                #     aug_df[["label_neg_bz", "label_pos_bz"]] = aug_df[["label_pos_bz", "label_neg_bz"]].values #switch values for the two columns
                #     if aug_code == AUG_CODE_MAP["flip_x"]:
                #         print("  [AggregateARDataset] Flipping Bz labels for flip_x augmentation for bidir threshold crossing labels")

                aug_dfs.append(aug_df)
                if undersample_negatives is not None and undersample_negatives is not False and not augment_negatives and mode == "train" and len(aug_df) + len(df) > num_double_neg:
                   raise ValueError("Not enough negatives to undersample to the specified ratio with the augmented positives. Use less augmentations or stop undersampling/augment negatives.")

            aug_df = pd.concat(aug_dfs, ignore_index=True)
            df = pd.concat([df, aug_df], ignore_index=True) #original df + augmented df

        
        #undersampling negatives (in bidir case: positive (at least one positive label) vs negative (both labels negative) samples)
        if undersample_negatives is not None and undersample_negatives is not False: # and mode == "train":
            if task == "Bz_bidir":
                at_least_one_positive_df = df[(df["label_pos_bz"] == 1) | (df["label_neg_bz"] == 1)] #need to be redefined after augmentation=>extra
                double_neg_df = df[(df["label_pos_bz"] == 0) & (df["label_neg_bz"] == 0)] 
                print(f"  [AggregateARDataset] Undersampling double negatives for Bz_bidir task to balance with northward positives (at least one positive label)")
                only_south_not_north_pos_df = df[(df["label_neg_bz"] == 1) & (df["label_pos_bz"] == 0)] #number of north not south should be similar
                print(f" [AggregateARDataset]  We have {num_northw} positive northward Bz entries ")
                print(f" [AggregateARDataset]  We already have {len(only_south_not_north_pos_df)} samples with not northward but southward Bz positive label (")
                needed_negatives= num_northw - len(only_south_not_north_pos_df) #"num_positives" = num of double negatives that we need to get class balance for northw labels
                print(f" [AggregateARDataset]  Therefore we only need {needed_negatives} double negative to balance the northward Bz labels=>undersampling")
                #now only undersample double_neg to (num_north - num_south_not_north) => num_double_neg + num_south_not_north = num_northw =>class balance for northw labels
                #=>same should be true for southw labels
                
                #num_positives is a misnomer here
                
                negative_df = double_neg_df #only this gets downsampled
                positive_df =  at_least_one_positive_df #all positive samples (at least one positive label) are kept
                num_positives_for_undersampling = needed_negatives

            else:
                positive_df = df[df["label"] == 1]  #else 
                #just use southw positive labels for undersampling, assume 
                negative_df = df[df["label"] == 0]# 
                num_positives = len(positive_df)
                num_positives_for_undersampling = num_positives
            if undersample_negatives is True:
                ratio=1.0
            else:
                ratio = float(undersample_negatives)
            num_negative_items_after_downsampling = int(num_positives_for_undersampling * ratio)
            if num_negative_items_after_downsampling <= len(negative_df):
                print(f"[AggregateARDataset]  Undersampling negatives (ratio to positives ={ratio} down from {len(negative_df)} to {num_negative_items_after_downsampling} samples)") if task != "Bz_bidir" else ""
                print(f"[AggregateARDataset]  Undersampling double negatives (ratio to positives ={ratio} down from {len(negative_df)} to {num_negative_items_after_downsampling} samples)") if task == "Bz_bidir" else ""
                partial_negative_df = negative_df.sample(n=num_negative_items_after_downsampling, random_state=seed)
                undersampled_df = pd.concat([positive_df, partial_negative_df], ignore_index=True)
                print(f"  undersampling negatives to {len(partial_negative_df)} samples")
                df = undersampled_df
            else:
                print(f"[AggregateARDataset]  Not enough negatives to undersample to ratio {ratio} (only {len(negative_df)} negatives available). Keeping all negatives.")
                print(f" There are now more positives than negatives")

        negative_df = df[df["label"] == 0] if task != "Bz_bidir" else df[(df["label_neg_bz"] == 0) & (df["label_pos_bz"] == 0)] #bidir "and negatives"
        positive_df = df[df["label"] == 1] if task != "Bz_bidir" else df[(df["label_neg_bz"] == 1) | (df["label_pos_bz"] == 1)] #bidir: "or positives"


        if task == "Bz_bidir":
            num_southw = int((df["label_neg_bz"] == 1).sum())
            num_northw = int((df["label_pos_bz"] == 1).sum())
            num_non_southw = int((df["label_neg_bz"] == 0).sum())
            num_non_northw = int((df["label_pos_bz"] == 0).sum())
            print(f"  [AggregateARDataset] After augmentation and undersampling: {len(df)} samples")
            print(f" Numbers for southward Bz: {num_southw} southward, {num_non_southw} non-southward")
            print(f" Numbers for northward Bz: {num_northw} northward, {num_non_northw} non-northward")
            num_double_bz = int(((df["label_neg_bz"] == 1) & (df["label_pos_bz"] == 1)).sum())

        #print(f"  Negatives: {len(negative_df)} samples")
        #print(f"  Positives: {len(positive_df)} samples")

        return df, len(positive_df), len(negative_df), num_southw, num_northw, num_double_bz

    def __len__(self) -> int:
        return len(self._items_df)

    TIME_DELTA = pd.Timedelta(hours=2)  # use_time_delta: difference is image(t) - image(t - TIME_DELTA)
    _DISK_CENTER = 2048.0
    _R_SUN_PX = 976.0 / 0.6
    _LOG_DIM_MAX = math.log(_R_SUN_PX)

    def _load_ar_image(self, grp: h5py.Group) -> torch.Tensor:
        """Read, noise-clean, normalize and resize one AR group to a (C, H, W) tensor."""
        arrays = []
        grp_keys = set(grp.keys())
        for ch in self.channel_list:
            if ch in grp_keys:
                item = grp[ch]
                if isinstance(item, h5py.Dataset):
                    arr = item[()].astype(np.float32)
                else:
                    ref = next(iter(grp.values()))
                    arr = np.zeros(ref.shape, dtype=np.float32) if isinstance(ref, h5py.Dataset) else np.zeros((1,), dtype=np.float32)
            else:
                ref = next(iter(grp.values()))
                arr = np.zeros(ref.shape, dtype=np.float32) if isinstance(ref, h5py.Dataset) else np.zeros((1,), dtype=np.float32)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            arrays.append(arr)

        image = torch.from_numpy(np.stack(arrays, axis=0))  # (C, H, W)

        if self.zero_out_hmi_noise is not None:
            image = self._apply_zero_out_hmi_noise(image)
        if self.channel_normalization:
            image = self._normalize(image)
        if self.transform is not None:
            image = self.transform(image)
        return image

    def __getitem__(self, idx: int) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, dict]:
        #df_idx, aug_type = self._items_df.iloc[idx]
        row = self._items_df.iloc[idx]
        aug_type = row["aug_code"]
        #row = self.df.iloc[df_idx]
        if self.task == "Bz_bidir":
            labels = torch.tensor(
                [int(row["label_neg_bz"]), int(row["label_pos_bz"])], dtype=torch.float32
            ) #=> 0 is southward/neg Bz, 1 is northward/pos Bz
        else:
            labels = torch.tensor(int(row["label"]), dtype=torch.float32)
        h5_path = self.aarp_base / row["filepath"]
        timestamp = str(row["timestamp"])

        # print(f" Opening h5 path: {h5_path} for timestamp")
        # print(f" Directory = {h5_path.parent}")
        # print(f" Filename = {h5_path.name}")
        # print(f" listing files in directory: {list(h5_path.parent.iterdir())}")
        if not h5_path.exists():
            raise FileNotFoundError(f"HDF5 file not found: {h5_path}")
        delta_tensors: list[torch.Tensor] = []
        delta_valid: list[bool] = []
        prev_f = None
        if self.use_time_delta:
            prev_path = self.aarp_base / self._prev_filepaths[pd.Timestamp(row["timestamp"]) - self.TIME_DELTA]
            if not prev_path.exists():
                raise FileNotFoundError(f"HDF5 file (t-{self.TIME_DELTA}) not found: {prev_path}")
            prev_f = h5py.File(prev_path, "r")
        try:
            return self._read_sample(h5_path, row, aug_type, labels, prev_f, delta_tensors, delta_valid)
        finally:
            if prev_f is not None:
                prev_f.close()

    def _read_sample(self, h5_path, row, aug_type, labels, prev_f, delta_tensors, delta_valid):
        ar_tensors: list[torch.Tensor] = []
        ar_aux_list: list[torch.Tensor] = []
        sharp_nums: list[int] = []
        with h5py.File(h5_path, "r") as f:
            file_ts = str(f.attrs.get("timestamp", str(row["timestamp"])))
            sharp_keys = sorted(k for k in f.keys() if k.startswith("sharp_"))
            num_ars = len(sharp_keys)
            #print(f"Found {num_ars} ARs in {h5_path} for timestamp {file_ts}")
            for key in sharp_keys:
                #print(f"  [AggregateARDataset] Loading AR {key} from {h5_path} for timestamp {file_ts}")
                grp = f[key]
                if not isinstance(grp, h5py.Group):
                    continue
                sharp_num = int(grp.attrs.get("sharp_num", grp.attrs.get("HARPNUM", -1)))

                # ── Load image channels ──────────────────────────────────────
                image = self._load_ar_image(grp)

                # ── Time delta: image(t) - image(t - 2h) for the same AR ─────
                delta_image = None
                if self.use_time_delta:
                    prev_grp = prev_f.get(key) if prev_f is not None else None
                    if isinstance(prev_grp, h5py.Group):
                        delta_image = image - self._load_ar_image(prev_grp)

                # ── Spatial metadata ─────────────────────────────────────────
                cx = (float(grp.attrs.get("x2_pad", 0)) + float(grp.attrs.get("x1_pad", 0))) / 2.0
                cy = (float(grp.attrs.get("y2_pad", 0)) + float(grp.attrs.get("y1_pad", 0))) / 2.0
                x_dim = int(grp.attrs.get("x2_pad", 0)) - int(grp.attrs.get("x1_pad", 0))
                y_dim = int(grp.attrs.get("y2_pad", 0)) - int(grp.attrs.get("y1_pad", 0))

                # ── Augmentation: image + position together ───────────────────
                if aug_type != AUG_CODE_MAP["original"]:
                    image = _apply_aug(self.channel_list, image, aug_type)
                    if delta_image is not None:
                        delta_image = _apply_aug(self.channel_list, delta_image, aug_type)
                    #labels = self._apply_label_aug(labels, aug_type, timestamp) if "Bz" in self.task else labels
                    #move this to build_items to get proper statistics for pos/neg counts after augmentation
                    pos_meta = {"center_x": cx, "center_y": cy, "x_dim": x_dim, "y_dim": y_dim}
                    pos_meta = transform_position_meta(pos_meta, aug_type)
                    cx, cy = pos_meta["center_x"], pos_meta["center_y"]

                    x_dim, y_dim = pos_meta["x_dim"], pos_meta["y_dim"]

                ar_tensors.append(image)
                if self.use_time_delta:
                    delta_valid.append(delta_image is not None)
                    delta_tensors.append(delta_image if delta_image is not None else torch.zeros_like(image))
                sharp_nums.append(sharp_num)

                # ── Build aux vector from (updated) spatial metadata ──────────
                aux_cols: list[float] = []
                if self.use_position:
                    aux_cols.extend([
                        (cx - self._DISK_CENTER) / self._R_SUN_PX,
                        (cy - self._DISK_CENTER) / self._R_SUN_PX,
                    ])
                if self.use_original_patch_dim and self.log_patch_dim:
                    raise ValueError(
                        "Cannot combine use_original_patch_dim and log_patch_dim — they use different scales."
                    )
                if self.use_original_patch_dim:
                    aux_cols.extend([float(x_dim) / self._R_SUN_PX, float(y_dim) / self._R_SUN_PX])
                elif self.log_patch_dim:
                    aux_cols.extend([
                        math.log(float(x_dim) + 1.0) / self._LOG_DIM_MAX,
                        math.log(float(y_dim) + 1.0) / self._LOG_DIM_MAX,
                    ])

                if self.sharp_params:
                    for param in self.sharp_params:
                        raw = grp.attrs.get(param, 0.0)
                        try:
                            v = float(raw)
                        except (ValueError, TypeError):
                            v = 0.0
                        aux_cols.append(0.0 if (v != v) else v)  # NaN → 0

                aux_vec = torch.tensor(aux_cols, dtype=torch.float32)

                # Z-normalize SHARP param slice using pre-loaded stats
                if self.sharp_params and self._sharp_norm_stats is not None:
                    sharp_offset = 4 if self.use_fourier_embedding else (
                        (2 if self.use_original_patch_dim else 0) + (2 if self.use_position else 0)
                    )
                    for j, param in enumerate(self.sharp_params):
                        if param in self._sharp_norm_stats.index:
                            mean = float(self._sharp_norm_stats.loc[param, "mean"])  # type: ignore[union-attr]
                            std = float(self._sharp_norm_stats.loc[param, "std"])  # type: ignore[union-attr]
                            aux_vec[sharp_offset + j] = (aux_vec[sharp_offset + j] - mean) / (std + 1e-8)

                ar_aux_list.append(aux_vec)

        meta = {
            "timestamp": file_ts,
            "n_ars": len(ar_tensors),
            "sharp_nums": sharp_nums,
        }
        if self.use_time_delta:
            meta["delta_valid"] = delta_valid  # False where the AR has no counterpart at t-2h
            meta["delta_tensors"] = delta_tensors
        return ar_tensors, ar_aux_list, labels, meta

    # ── Augmentation ─────────────────────────────────────────────────────────

   

    # @staticmethod
    # def _apply_aug(channel_list: list[str], image: torch.Tensor, aug_type: int) -> torch.Tensor:
    #     """Apply one augmentation to a single AR image tensor (C, H, W)."""
    #     if aug_type == AUG_CODE_MAP["original"]:
    #         return image
    #     if aug_type == AUG_FLIP_X:
    #         return torch.flip(image, dims=[1])
    #     if aug_type == AUG_FLIP_Y:
    #         return torch.flip(image, dims=[2])
    #     if aug_type == AUG_ROT90:
    #         return torch.rot90(image, k=-1, dims=(1, 2))
    #     if aug_type == AUG_ROT180:
    #         return torch.rot90(image, k=2, dims=(1, 2))
    #     if aug_type == AUG_ROT270:
    #         return torch.rot90(image, k=1, dims=(1, 2))
    #     if aug_type == AUG_NOISE:
    #         stds = torch.tensor(
    #             [get_noise_level_for_channel(ch) for ch in channel_list],
    #             dtype=image.dtype,
    #             device=image.device,
    #         ).view(-1, 1, 1)
    #         return image + torch.randn_like(image) * stds
    #     if aug_type == AUG_BLUR:
    #         return TF.gaussian_blur(image, kernel_size=5, sigma=1.0)
    #     raise ValueError(f"Unknown aug_type {aug_type}")

    # ── Normalization ────────────────────────────────────────────────────────

    def _normalize(self, image: torch.Tensor) -> torch.Tensor:
        if self.channel_normalization == "clamp_hmi_log1p_z_norm_EUV":
            return self._normalize_clamp_hmi_log1p_z_norm_aia(image)
        elif self.channel_normalization == "log1p_z_norm":
            return self._normalize_full_log1p_z_norm(image)
        elif self.channel_normalization == "histogram":
            for c in range(image.shape[0]):
                image[c] = hist_norm_on_channel_image(image[c])
            return image
        elif self.channel_normalization == "additive_noise_hmi_log1p_z_norm_EUV":
            return self._normalize_additive_noise_hmi_log1p_z_norm_aia(image)
        else:
            raise ValueError(f"Unsupported normalization method {self.channel_normalization!r}")

    def _normalize_clamp_hmi_log1p_z_norm_aia(self, image: torch.Tensor) -> torch.Tensor:
        for i, ch in enumerate(self.channel_list):
            if ch.startswith("hmi_"):
                image[i] = clamp_and_rescale_hmi_channel(image[i])
            elif ch.startswith("aia"):
                mean = CHANNEL_LOG1P_MEANS.get(ch)
                std = CHANNEL_LOG1P_STDS.get(ch)
                if mean is None or std is None:
                    raise ValueError(f"No mean/std for channel {ch} in normalization.")
                image[i] = log1p_norm_single_channel(image[i], z_norm=True, channel_mean=mean, channel_std=std)
        return image

    def _normalize_full_log1p_z_norm(self, image: torch.Tensor) -> torch.Tensor:
        normalized = []
        for i, ch in enumerate(self.channel_list):
            mean = CHANNEL_LOG1P_MEANS.get(ch)
            std = CHANNEL_LOG1P_STDS.get(ch)
            if mean is None or std is None:
                raise ValueError(f"No mean/std for channel {ch} in normalization.")
            normalized.append(log1p_norm_single_channel(image[i], z_norm=True, channel_mean=mean, channel_std=std))
        return torch.stack(normalized, dim=0)

    def _normalize_additive_noise_hmi_log1p_z_norm_aia(self, image: torch.Tensor) -> torch.Tensor:
        for i, ch in enumerate(self.channel_list):
            if ch.startswith("hmi_"):
                image[i] = apply_additive_noise_standardization_to_channel_image(image[i], ch)  # type: ignore[assignment]
            elif ch.startswith("aia"):
                mean = CHANNEL_LOG1P_MEANS.get(ch)
                std = CHANNEL_LOG1P_STDS.get(ch)
                if mean is None or std is None:
                    raise ValueError(f"No mean/std for channel {ch} in normalization.")
                image[i] = log1p_norm_single_channel(image[i], z_norm=True, channel_mean=mean, channel_std=std)
        return image

    def _apply_zero_out_hmi_noise(self, image: torch.Tensor) -> torch.Tensor:
        if self.zero_out_hmi_noise is None:
            return image
        for i, ch in enumerate(self.channel_list):
            if ch in ("hmi_m", "hmi_bz"):
                threshold = self.zero_out_hmi_noise.get("los", 0)
                image[i] = torch.where(
                    image[i].abs() < threshold,
                    torch.zeros_like(image[i]),
                    image[i],
                )
            elif ch in ("hmi_bx", "hmi_by"):
                threshold = self.zero_out_hmi_noise.get("transverse", 0)
                image[i] = torch.where(
                    image[i].abs() < threshold,
                    torch.zeros_like(image[i]),
                    image[i],
                )
        return image

    def filter_by_date_range(self, df: pd.DataFrame, date_ranges: list[list[str]]) -> pd.DataFrame:
        """Filter the DataFrame by the specified date range(s).

        date_ranges format: list of [start, end] pairs where "xxxx" is a wildcard year,
        e.g. [["xxxx-01-01", "xxxx-04-15"], ["xxxx-06-15", "xxxx-12-31"]]
        """
        num_timestamps_in_csv = len(df)
        print(f" [AggregateARDataset] Filtering {num_timestamps_in_csv} timestamps by date range {date_ranges} for mode={self.mode}")
        split_ranges = self._normalize_split_ranges(date_ranges)
        if not split_ranges:
            print(f" [AggregateARDataset] No date range filter, keeping all {num_timestamps_in_csv} timestamps")
            return df

        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        years = ts.dt.year.dropna().unique()
        per_year_masks = []
        for year in years:
            year_mask = ts.dt.year == year
            for start_str, end_str in split_ranges:
                start = pd.to_datetime(start_str.replace("xxxx", str(year)))
                end   = pd.to_datetime(end_str.replace("xxxx", str(year)))
                per_year_masks.append(year_mask & ts.between(start, end))
        split_mask = pd.concat(per_year_masks, axis=1).any(axis=1)
        df = df[split_mask]

        print(f" [AggregateARDataset] {len(df)} timestamps after filtering by date range {date_ranges} for mode={self.mode}")
        return df.drop_duplicates().reset_index(drop=True)

    @staticmethod
    def _display_range_bounds(date_range: list) -> tuple[str, str]:
        """Return (first_start, last_end) strings for a flat [start, end] pair or a list of pairs.

        Used only for display/printing (mode='test' has no data.date_range to fall back on).
        """
        if len(date_range) == 2 and all(isinstance(x, str) for x in date_range):
            return str(date_range[0]), str(date_range[1])
        return str(date_range[0][0]), str(date_range[-1][-1])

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

    # ── Class-balance helpers ────────────────────────────────────────────────

    # @property
    # def pos_weight(self) -> torch.Tensor:
    #     """n_neg / n_pos over the effective item list — for BCEWithLogitsLoss."""
    #     n_pos = sum(1 for df_idx, _ in self._items_df.to_list if self.df.iloc[df_idx]["label"] == 1)
    #     n_neg = len(self._items_df) - n_pos
    #     if n_pos == 0:
    #         return torch.tensor(1.0)
    #     return torch.tensor(n_neg / n_pos, dtype=torch.float32)


def collate_disk_batch(batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    """DataLoader collate_fn for AggregateARDataset.

    Returns:
        images  : (B, N_max, C, H, W) — padded with zeros
        aux     : (B, N_max, aux_dim) — padded per-AR auxiliary features (aux_dim=0 if unused)
        mask    : (B, N_max) bool — True for real ARs, False for padding
        labels  : (B, label_dim) — binary labels (label_dim=1 for flare/CME, label_dim=2 for Bz_bidir)
        metas   : list[dict]

    With use_time_delta (samples carry "delta_tensors"), N = 2*N_max: the first N_max slots are
    the ARs at t, the last N_max the (t - 2h)->t deltas of the same ARs (see below).
    """
    ar_lists, ar_aux_lists, labels, metas = zip(*batch)
    labels = torch.stack(labels)

    max_n = max(len(ars) for ars in ar_lists)
    B = len(ar_lists)
    use_time_delta = "delta_tensors" in metas[0]
    # time-delta layout: instances [0, max_n) are the ARs at t, [max_n, 2*max_n) the (t - 2h)->t
    # deltas of the same ARs in the same order (mask False where the AR has no t-2h counterpart)
    n_slots = 2 * max_n if use_time_delta else max_n

    sample = ar_lists[0][0]
    C, H, W = sample.shape

    images = torch.zeros(B, n_slots, C, H, W, dtype=torch.float32)
    mask = torch.zeros(B, n_slots, dtype=torch.bool)

    aux_dim = ar_aux_lists[0][0].shape[0] if ar_aux_lists[0] else 0
    aux = torch.zeros(B, n_slots, aux_dim, dtype=torch.float32)

    for b, (ars, ar_aux) in enumerate(zip(ar_lists, ar_aux_lists)):
        n = len(ars)
        images[b, :n] = torch.stack(ars)
        mask[b, :n] = True
        if aux_dim > 0 and n > 0:
            aux[b, :n] = torch.stack(ar_aux)
        if use_time_delta and n > 0:
            meta = metas[b]
            images[b, max_n:max_n + n] = torch.stack(meta.pop("delta_tensors"))
            mask[b, max_n:max_n + n] = torch.tensor(meta["delta_valid"], dtype=torch.bool)
            if aux_dim > 0:
                aux[b, max_n:max_n + n] = aux[b, :n]
    if use_time_delta:
        for meta in metas:
            meta["time_delta"] = True

    return images, aux, mask, labels, list(metas)



 #@staticmethod
# def _apply_label_aug(labels: torch.Tensor, aug_type: int, timestamp: str, print_m: bool = False) -> torch.Tensor:
#     """For flip augmentations in bidir mode, swap north/south Bz labels for the appropriate augmentations.
#     For scalar (binary) labels there is nothing to swap — return unchanged.
#     """
#     if AUG_BZ_FLIP.get(aug_type, False) and labels.dim() == 1 and labels.shape[0] == 2:
#         print(f"  [AggregateARDataset] Flipping Bz label due to augmentation {_AUG_NAMES.get(aug_type, 'Unknown')}: for {timestamp}") if print_m else ""
#         # if labels[0] != labels[1]:
#         #     print(f"   Original labels: {labels.tolist()}") if print_m else ""
#         # else:
#         #     print(f"   No change in this case (both positive/both negative): {labels.tolist()} (no change)") if print_m else ""
#         labels = torch.tensor([labels[1], labels[0]], dtype=torch.float32) #switch south/north Bz labels
#         if labels[0] != labels[1]:
#             print(f"   Flipped labels: {labels.tolist()}") if print_m else ""
#     return labels
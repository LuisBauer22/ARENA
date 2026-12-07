"""Base dataset for loading a single AARP HDF5 cutout.

File format (one file per AR per timestamp):
  $BZ_DATA_ROOT/AARPs/YYYY/MM/{HARP_ID}/SHARP_{HARP}_{YYYYMMDD}_{HHMM}.h5

HDF5 structure:
  datasets : hmi_m, aia131, aia171, aia304  (float32, variable H×W)
  attrs    : sharp_num, timestamp,
             x1, y1, x2, y2          (unpadded cutout coords in full-disk pixels)
             x1_pad, y1_pad, x2_pad, y2_pad (padded coords)
             center_x, center_y
             CDELT1 (arcsec/pixel)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional
import time

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .normalization import (
    CHANNEL_LOG1P_STDS,
    CHANNEL_LOG1P_MEANS, 
    hist_norm_on_channel_image,
    log1p_norm_single_channel,
    clamp_and_rescale_hmi_channel,
    apply_additive_noise_standardization_to_channel_image,
    # get_custom_rescale_mean_for_channel,
    # get_custom_rescale_std_for_channel,
    # get_custom_rescale_factor_for_channel,
     _normalize_custom_rescale_log1p_z_norm
)

# ---------------------------------------------------------------------------
# Augmentation constants — shared by FlareARDataset and AggregateARDataset
# ---------------------------------------------------------------------------

AUG_NONE   = 0
AUG_FLIP_X = 1   # flip height dim (mirror across horizontal axis)
AUG_FLIP_Y = 2   # flip width dim  (mirror across vertical axis)
AUG_ROT90  = 3   # 90° clockwise
AUG_ROT180 = 4   # 180°
AUG_ROT270 = 5   # 270° clockwise (= 90° counter-clockwise)
AUG_BLUR   = 6   # Gaussian blur
AUG_NOISE  = 7   # additive Gaussian noise
AUG_ROT5   = 8   # 5° clockwise
AUG_ROT355 = 9   # 5° counter-clockwise
AUG_ROT10  = 10  # 10° clockwise
AUG_ROT350 = 11  # 10° counter-clockwise


_AUG_NAMES: dict[int, str] = {
    AUG_NONE:   "original",
    AUG_FLIP_X: "flip_x",
    AUG_FLIP_Y: "flip_y",
    AUG_ROT90:  "rot90",
    AUG_ROT180: "rot180",
    AUG_ROT270: "rot270",
    AUG_BLUR:   "blur",
    AUG_NOISE:  "noise",
    AUG_ROT5:  "rot+5",
    AUG_ROT355: "rot-5",
    AUG_ROT10: "rot+10",
    AUG_ROT350: "rot-10",
}
AUG_CODE_MAP: dict[str, int] = {v: k for k, v in _AUG_NAMES.items()}

# AUG_BZ_FLIP: dict[int, bool] = {
#     AUG_NONE:   False,
#     AUG_FLIP_X: True,
#     AUG_FLIP_Y: True,
#     AUG_ROT90:  False,
#     AUG_ROT180: False,
#     AUG_ROT270: False,
#     AUG_BLUR:   False,
#     AUG_NOISE:  False,
#     AUG_ROT5:  False,
#     AUG_ROT355: False,
#     AUG_ROT10: False,
#     AUG_ROT350: False,
# }

_FULL_DISK_SIZE = 4096  # HMI full-disk width/height in pixels


def transform_position_meta(meta: dict, aug_type: int, print_m: bool = False) ->dict :
    """Update center_x, center_y, x_dim, y_dim in *meta* for a flip/rotate aug.

    Operates in full-disk pixel coordinates (global center = 2048, 2048;
    full-disk = 4096 × 4096). Modifies *meta* in-place. blur/noise leave the
    position unchanged, so nothing is done for those aug types.
    """
    if aug_type in (AUG_NONE, AUG_BLUR, AUG_NOISE):
        return meta
    cx: float = meta["center_x"]
    cy: float = meta["center_y"]
    xd: int   = meta["x_dim"]
    yd: int   = meta["y_dim"]
    #N = _FULL_DISK_SIZE
    full_disk_center = _FULL_DISK_SIZE / 2.0
    dx = cx - full_disk_center
    dy = cy - full_disk_center
    if aug_type == AUG_FLIP_X:   
        meta["center_y"] = full_disk_center - dy
        if print_m:
            print(f"Applied flip_x augmentation: center_y changed from {cy:.1f} to {meta['center_y']:.1f}")
    elif aug_type == AUG_FLIP_Y:
        meta["center_y"] = full_disk_center - dy
        if print_m:
            print(f"Applied flip_y augmentation: center_y changed from {cy:.1f} to {meta['center_y']:.1f}")
        # meta["center_x"] = full_disk_center - dx
        # if print_m:
        #     print(f"Applied flip_y augmentation: center_x changed from {cx:.1f} to {meta['center_x']:.1f}")
    elif aug_type == AUG_ROT90:      # torch.rot90 is counter-clockwise in image space
        meta["center_x"] =  full_disk_center - dy
        meta["center_y"] =  full_disk_center + dx
        meta["x_dim"] = yd
        meta["y_dim"] = xd
        if print_m:
            print(f"Applied rot90 augmentation: center_x changed from {cx:.1f} to {meta['center_x']:.1f}, "
                  f"center_y changed from {cy:.1f} to {meta['center_y']:.1f}, "
                  f"x_dim changed from {xd} to {meta['x_dim']}, y_dim changed from {yd} to {meta['y_dim']}"
                    )
    elif aug_type == AUG_ROT180:
        meta["center_x"] = full_disk_center - dx
        meta["center_y"] = full_disk_center - dy
        if print_m:
            print(f"Applied rot180 augmentation: center_x changed from {cx:.1f} to {meta['center_x']:.1f}, "
                  f"center_y changed from {cy:.1f} to {meta['center_y']:.1f}")
    elif aug_type == AUG_ROT270:     # (cx, cy) → (cy, N−cx); dims swap
        meta["center_x"] = full_disk_center + dy
        meta["center_y"] = full_disk_center - dx
        meta["x_dim"] = yd
        meta["y_dim"] = xd
        if print_m:
            print(f"Applied rot270 augmentation: center_x changed from {cx:.1f} to {meta['center_x']:.1f}, "
                  f"center_y changed from {cy:.1f} to {meta['center_y']:.1f}, "
                  f"x_dim changed from {xd} to {meta['x_dim']}, y_dim changed from {yd} to {meta['y_dim']}"
                    )
    return meta


# ---------------------------------------------------------------------------

VALID_CHANNELS = ("hmi_m", "hmi_bx", "hmi_by", "hmi_bz", "aia131", "aia171", "aia304")
DEFAULT_SHARP_PARAMS = (
    "MEANSHR", "MEANGBH", "MEANGBZ", "MEANJZD", "MEANGBT",  # Zhang 2022 significance test
    "TOTUSJH", "MEANPOT", "TOTUSJZ", "TOTPOT", "ABSNJZH",  # Zhang 2022 Borda count
    "SAVNCPP",  # Zhang 2022 linearity (TOTBSQ not present in this data source)
    "USFLUXL", "MEANGBL", "R_VALUE", "AREA",  # Sun 2022 parameters used successfully
)  # top 5 from each method (no duplicates)
#not there: epsy, epsz, TOTBSQ (Zhang 2022), not in original SHARP repo


def reduce_sharp_params_csv(
    input_csv: str | Path,
    output_csv: str | Path | None = None,
    sharp_params: list[str] | tuple[str, ...] | None = None,
) -> Path:
    """Save a reduced SHARP CSV with only ``T_REC`` and selected SHARP params.

    Args:
        input_csv: Path to a full ``sharp_params.csv``.
        output_csv: Optional output path. Defaults to ``<input_stem>_reduced.csv``
            in the same directory.
        sharp_params: Optional parameter list. Defaults to ``DEFAULT_SHARP_PARAMS``.

    Returns:
        Path to the written reduced CSV.
    """
    input_path = Path(input_csv)
    if output_csv is None:
        output_path = input_path.with_name(f"{input_path.stem}_reduced.csv")
    else:
        output_path = Path(output_csv)

    requested = ["T_REC"] + list(sharp_params or DEFAULT_SHARP_PARAMS)
    # Keep first occurrence order in case duplicates are passed.
    requested = list(dict.fromkeys(requested))

    header = pd.read_csv(input_path, nrows=0).columns.tolist()
    if "T_REC" not in header:
        raise ValueError(f"Input CSV does not contain required column 'T_REC': {input_path}")

    available = [col for col in requested if col in header]
    missing = [col for col in requested if col not in header]

    reduced_df = pd.read_csv(input_path, usecols=available, low_memory=False)
    reduced_df.to_csv(output_path, index=False)

    if missing:
        print(
            "[reduce_sharp_params_csv] Missing columns skipped: "
            + ", ".join(missing)
        )
    print(
        f"[reduce_sharp_params_csv] Saved {len(reduced_df)} rows with "
        f"{len(available)} columns to {output_path}"
    )
    return output_path



def _ar_area_arcsec2(f: h5py.File) -> float:
    """Compute AR area in arcsec² from padded bounding box + pixel scale."""
    try:
        cdelt = float(f.attrs["CDELT1"])          # arcsec / pixel (HMI ~0.5)
        return _ar_area_px2(f) * cdelt ** 2
    except (KeyError, TypeError):
        return float("nan")

def _ar_area_px2(f: h5py.File) -> float:
    """Compute AR area in pixels² from padded bounding box."""
    try:
        w = int(f.attrs["x2_pad"]) - int(f.attrs["x1_pad"])
        h = int(f.attrs["y2_pad"]) - int(f.attrs["y1_pad"])
        return float(w * h)
    except (KeyError, TypeError):
        return float("nan")


def _build_sharp_array(h5_paths: list[Path], columns: list[str]) -> np.ndarray:
    """Pre-load SHARP scalar params for every HDF5 path into a (N, M) float32 array.

    For each unique parent directory, loads ``sharp_params.csv``, parses T_REC
    timestamps, and looks up each path by the timestamp encoded in its filename
    (``SHARP_{id}_{YYYYMMDD}_{HHMM}.h5``).  Missing rows are filled with 0.0.
    """

    print(f"Loading SHARP summary parameters for {len(h5_paths)} samples...")
    # Step 1: load one DataFrame per unique directory, indexed by timestamp
    dir_to_df: dict[str, pd.DataFrame] = {}
    for path in h5_paths:
        dir_key = str(path.parent)
        if dir_key in dir_to_df:
            continue
        csv_path = path.parent / "sharp_params.csv"
        if not csv_path.exists():
            print(f"  [ARDataset] sharp_params.csv not found: {csv_path}")
            continue
        available = [c for c in columns if c in pd.read_csv(csv_path, nrows=0).columns]
        if not available:
            continue
        df = pd.read_csv(csv_path, usecols=["T_REC"] + available, low_memory=False)
        df["timestamp"] = pd.to_datetime(
            df["T_REC"], format="%Y.%m.%d_%H:%M:%S_TAI", errors="coerce"
        )
        df = df.dropna(subset=["timestamp"]).drop(columns=["T_REC"])
        dir_to_df[dir_key] = df.set_index("timestamp")

    # Step 2: for each path, parse timestamp from filename and look up values
    arr = np.zeros((len(h5_paths), len(columns)), dtype=np.float32)
    n_missing = 0
    for i, path in enumerate(h5_paths):
        dir_key = str(path.parent)
        if dir_key not in dir_to_df:
            n_missing += 1
            continue
        try:
            parts = path.stem.split("_")
            date_s, time_s = parts[-2], parts[-1]
            ts = pd.Timestamp(
                f"{date_s[:4]}-{date_s[4:6]}-{date_s[6:8]} {time_s[:2]}:{time_s[2:]}"
            )
        except Exception:
            n_missing += 1
            continue
        df = dir_to_df[dir_key]
        if ts not in df.index:
            n_missing += 1
            continue
        row = df.loc[ts]
        if isinstance(row, pd.DataFrame):  # duplicate timestamps — take first
            row = row.iloc[0]
        for j, col in enumerate(columns):
            if col in df.columns:
                v = row[col]
                arr[i, j] = float(v) if pd.notna(v) else 0.0
    if n_missing:
        print(f"  [ARDataset] {n_missing}/{len(h5_paths)} paths had no SHARP params — filled with 0.0")
    return arr


_SHARP_NORM_STATS_FILENAME = "reduced_sharp_param_stats.csv"


def _resolve_sharp_norm_stats(
    sample_path: Path,
    override: Optional[str | Path],
) -> Path | None:
    """Return the path to the SHARP norm-stats CSV, or None if unavailable.

    If *override* is given, use that path (error if it does not exist).
    Otherwise look for ``reduced_sharp_param_stats.csv`` at the data root,
    inferred as the 4th parent of *sample_path*
    (layout: root / year / month / sharp_num / file.h5).
    """
    if override is not None:
        p = Path(override)
        if not p.exists():
            raise FileNotFoundError(f"sharp_params_norm_stats not found: {p}")
        return p

    # auto-detect: root_dir is 4 levels up from the .h5 file
    try:
        data_root = sample_path.parents[3]
    except IndexError:
        print("  [ARDataset] Could not infer data_root from h5 path — SHARP params not normalized")
        return None

    default = data_root / _SHARP_NORM_STATS_FILENAME
    if default.exists():
        return default

    print(f"  [ARDataset] No SHARP norm stats found at {default} — SHARP params not normalized")
    return None


def _normalize_sharp_array(
    arr: np.ndarray,
    columns: list[str],
    stats_path: Path,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Z-normalize each SHARP parameter column using mean/std from a stats CSV.

    The CSV must have columns: parameter, mean, std.
    Parameters not found in the CSV are left unchanged with a warning.
    """
    stats_df = pd.read_csv(stats_path).set_index("parameter")
    missing = [c for c in columns if c not in stats_df.index]
    if missing:
        print(f"  [ARDataset] SHARP norm stats not found for: {missing} — columns left unnormalized")

    arr = arr.copy()
    for j, col in enumerate(columns):
        if col not in stats_df.index:
            continue
        mean = float(stats_df.loc[col, "mean"])
        std = float(stats_df.loc[col, "std"])
        arr[:, j] = (arr[:, j] - mean) / (std + epsilon)

    print(f"  [ARDataset] Applied SHARP param z-normalization from {stats_path}")
    return arr


class ARDataset(Dataset):
    """Load AARP HDF5 files as tensors, one sample per file.

    Args:
        h5_paths:  list of paths to .h5 files
        channels:  which image channels to stack (default: ['hmi_m'])
        transform: callable applied to the (C, H, W) float32 tensor
        return_meta: if True, also return a dict with sharp_num, timestamp,
                     and x_dim/y_dim of the padded cutout (useful for auxiliary features in the model)
    """

    def __init__(
        self,
        h5_paths: list[str | Path],
        channels: list[str] | None = None,
        transform: Optional[Callable] = None,
        return_meta: bool = False,
        zero_out_hmi_noise: Optional[dict[str, float]] = None,
        channel_normalization: Optional[str] = None,
        sharp_params: list[str] | None = None,
        sharp_params_norm_stats: Optional[str | Path] = None,
        load_images: bool = True,
        use_original_patch_dim: bool = False,
        use_position: bool = False,
        use_fourier_embedding: bool = False,
        log_patch_dim: bool = False,
    ):
        self.h5_paths = [Path(p) for p in h5_paths]
        self.channels = channels or ["hmi_m"]
        for ch in self.channels:
            if ch not in VALID_CHANNELS:
                raise ValueError(f"Unknown channel '{ch}'. Valid: {VALID_CHANNELS}")
        self.transform = transform
        self.return_meta = return_meta
        self.zero_out_hmi_noise = zero_out_hmi_noise
        self.channel_normalization = channel_normalization
        self.load_images = load_images
        self.use_original_patch_dim = use_original_patch_dim
        self.use_position = use_position
        self.use_fourier_embedding = use_fourier_embedding
        self.log_patch_dim = log_patch_dim
        if self.load_images:
            self.__init_ch_list__()
        else:
            self.channel_list = []
        self.sharp_params = sharp_params
        if self.sharp_params is not None:
            print(f"Using SHARP summary parameters: {self.sharp_params}")
        self.sharp_params_norm_stats = sharp_params_norm_stats
        if self.load_images:
            print(f"Initialized ARDataset with {len(self.h5_paths)} samples and channels: {self.channel_list}")
        else:
            print(f"Initialized ARDataset (MLP-only: metadata+SHARP params, no image data) with {len(self.h5_paths)} samples")

        if self.zero_out_hmi_noise is not None and self.zero_out_hmi_noise is not False:
            print(f"Zeroing out HMI pixel values with absolute value below {self.zero_out_hmi_noise} before normalization.")
        if self.channel_normalization is not None:
            print(f"Using channel  normalization for Flare AR dataset: {self.channel_normalization}")
        else:
            print("No channel normalization will be applied to Flare AR dataset.")

        # Timing accumulators (per-worker, printed every _t_log_every samples)
        self._t_io = 0.0
        self._t_norm = 0.0
        self._t_transform = 0.0
        self._t_count = 0
        self._t_log_every = 5

        self._sharp_array: np.ndarray | None = None
        if self.sharp_params is not None:
            self._sharp_array = _build_sharp_array(self.h5_paths, self.sharp_params)
            #print(f"  [ARDataset] loaded SHARP params: {self.sharp_params}")
            norm_path = _resolve_sharp_norm_stats(
                self.h5_paths[0], self.sharp_params_norm_stats
            )
            print(f"norm_path for sharp_params is {norm_path}")
            if norm_path is not None:
                self._sharp_array = _normalize_sharp_array(
                    self._sharp_array, self.sharp_params, norm_path
                )


    # Fourier-position constants (same values as in AggregateARDataset)
    _PIXEL_SCALE = 0.6                          # arcsec / pixel (HMI resampled)
    _DISK_CENTER = 2048.0                       # full-disk center in pixels
    _R_SUN_ARCSEC = 976.0                       # solar radius in arcsec
    _R_SUN_PX = _R_SUN_ARCSEC / _PIXEL_SCALE   # solar radius in pixels (~1627 px)
    _LOG_DIM_MAX = math.log(_R_SUN_PX)          # normaliser for log(x_dim) / log(y_dim)

    def _compute_aux_vec(
        self,
        x_dim: int,
        y_dim: int,
        center_x: float,
        center_y: float,
        sharp_row: "np.ndarray | None",
    ) -> "torch.Tensor | None":
        """Build the per-sample auxiliary feature vector from spatial metadata + SHARP params.

        Returns None when no flags are active and no SHARP params are loaded,
        so callers can skip adding the key to the meta dict entirely.
        """
        aux_cols: list[float] = []
        dx_norm = (center_x - self._DISK_CENTER) / self._R_SUN_PX #normalized offset from disk center in x/y (units of solar radius)
        dy_norm = (center_y - self._DISK_CENTER) / self._R_SUN_PX
        if self.use_original_patch_dim and self.log_patch_dim: 
            x_size = math.log(float(x_dim) + 1.0) / self._LOG_DIM_MAX
            y_size = math.log(float(y_dim) + 1.0) / self._LOG_DIM_MAX
            #print(f"Computed log patch size features: log(x_dim)={x_size:.3f}, log(y_dim)={y_size:.3f}")
        elif self.use_original_patch_dim and not self.log_patch_dim: # no log patch size
            x_size = float(x_dim) / self._R_SUN_PX # size normalized to solar radius (size 1 = radius of the sun)
            y_size = float(y_dim) / self._R_SUN_PX
            #print(f"Computed patch size features: x_dim={x_size:.3f} R_sun, y_dim={y_size:.3f} R_sun")
        if self.use_original_patch_dim:
            aux_cols.extend([x_size, y_size])
            #print(f"Added patch size features to aux vector: {aux_cols}")
        if self.use_position:
            aux_cols.extend([dx_norm, dy_norm])
            #print(f"Added positional embedding features to aux vector: {aux_cols}")
        if sharp_row is not None:
            aux_cols.extend(sharp_row.tolist())
        if not aux_cols:
            return None
        return torch.from_numpy(np.asarray(aux_cols, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.h5_paths)

    def __init_ch_list__(self, print_m: bool = False):
        """makes a list of channels in the order they are loaded into the tensor"""
        path = self.h5_paths[0]
        self.channel_list = []
        with h5py.File(path, "r") as f:
            for idx, ch in enumerate(self.channels):
                #assume all files have the same channels, so just check the first one and print a mapping of tensor dimension to channel name
                if ch in f:
                    self.channel_list.append(ch)
                    if print_m:
                        print(f"Channel {ch} is mapped to tensor dimension {idx}")


    def __getitem__(self, idx: int):
        if not self.load_images:
            meta = {}
            if self.return_meta:
                # Read only HDF5 attributes (spatial metadata), skip image datasets
                path = self.h5_paths[idx]
                with h5py.File(path, "r") as f:
                    try:
                        meta["sharp_num"] = int(f.attrs["sharp_num"])  # type: ignore
                    except (KeyError, TypeError):
                        meta["sharp_num"] = -1
                    try:
                        meta["timestamp"] = str(f.attrs["timestamp"])  # type: ignore
                    except (KeyError, TypeError):
                        meta["timestamp"] = ""
                    try:
                        x1_pad = int(f.attrs["x1_pad"])  # type: ignore
                        x2_pad = int(f.attrs["x2_pad"])  # type: ignore
                        y1_pad = int(f.attrs["y1_pad"])  # type: ignore
                        y2_pad = int(f.attrs["y2_pad"])  # type: ignore
                        meta["x_dim"] = x2_pad - x1_pad
                        meta["y_dim"] = y2_pad - y1_pad
                        meta["center_x"] = (float(x2_pad) + float(x1_pad)) / 2.0
                        meta["center_y"] = (float(y2_pad) + float(y1_pad)) / 2.0
                    except (KeyError, TypeError):
                        meta["x_dim"] = 0
                        meta["y_dim"] = 0
                        meta["center_x"] = 0.0
                        meta["center_y"] = 0.0
                if self._sharp_array is not None:
                    meta["sharp_tensor"] = torch.from_numpy(self._sharp_array[idx].copy())
                sharp_row = self._sharp_array[idx] if self._sharp_array is not None else None
                aux_vec = self._compute_aux_vec(meta["x_dim"], meta["y_dim"], meta["center_x"], meta["center_y"], sharp_row)
                if aux_vec is not None:
                    meta["aux_vec"] = aux_vec
                return torch.empty(0), meta
            return torch.empty(0)

        path = self.h5_paths[idx]
        _t0 = time.perf_counter()
        with h5py.File(path, "r") as f:
            arrays = []
            for ch in self.channels:
                if ch in f:
                    arr = f[ch][()].astype(np.float32)
                else:
                    # Channel missing: fill with zeros matching first available channel
                    ref = next(iter(f.values()))
                    arr = np.zeros(ref.shape, dtype=np.float32)
                # Replace NaN / inf with zero
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                arrays.append(arr)

            image = torch.from_numpy(np.stack(arrays, axis=0))  # (C, H, W)
            _t1 = time.perf_counter()  # end of IO

            #apply_zero_out before normalization
            if self.zero_out_hmi_noise is not None and self.zero_out_hmi_noise is not False:
                image = self._apply_zero_out_hmi_noise(image
                #, print_m=True
                )


            if self.channel_normalization:
                if self.channel_normalization == "clamp_hmi_log1p_z_norm_EUV":
                    image = self._normalize_clamp_hmi_log1p_z_norm_aia(image
                    #, print_m=True
                    )
                elif self.channel_normalization == "log1p_z_norm":
                    image = self._normalize_full_log1p_z_norm(image)
                elif self.channel_normalization == "histogram":
                    # Apply histogram normalization independently to each channel
                    for c in range(image.shape[0]):
                        image[c] = hist_norm_on_channel_image(image[c])
                elif self.channel_normalization == "additive_noise_hmi_log1p_z_norm_EUV":
                    image = self._normalize_additive_noise_hmi_log1p_z_norm_aia(image)
                elif self.channel_normalization == "custom_rescale_log1p_z_norm":
                    image = _normalize_custom_rescale_log1p_z_norm(image, self.channel_list)

                else:
                    raise ValueError(f"Unsupported normalization method {self.channel_normalization!r}")
            _t2 = time.perf_counter()  # end of normalization

            meta = {}
            if self.return_meta:
                #print("Available attributes:", list(f.attrs.keys()))
                try:
                    meta["sharp_num"] = int(f.attrs["sharp_num"])  # type: ignore
                except (KeyError, TypeError):
                    meta["sharp_num"] = -1
                try:
                    meta["timestamp"] = str(f.attrs["timestamp"])  # type: ignore
                except (KeyError, TypeError):
                    meta["timestamp"] = ""
                try:
                    x1_pad = int(f.attrs["x1_pad"])  # type: ignore
                    x2_pad = int(f.attrs["x2_pad"])  # type: ignore
                    y1_pad = int(f.attrs["y1_pad"])  # type: ignore
                    y2_pad = int(f.attrs["y2_pad"])  # type: ignore
                    meta["x_dim"] = x2_pad - x1_pad
                    meta["y_dim"] = y2_pad - y1_pad
                    meta["center_x"] = (float(x2_pad) + float(x1_pad)) / 2.0
                    meta["center_y"] = (float(y2_pad) + float(y1_pad)) / 2.0
                except (KeyError, TypeError):
                    meta["x_dim"] = 0
                    meta["y_dim"] = 0
                    meta["center_x"] = 0.0
                    meta["center_y"] = 0.0
                if self._sharp_array is not None:
                    meta["sharp_tensor"] = torch.from_numpy(self._sharp_array[idx].copy())
                sharp_row = self._sharp_array[idx] if self._sharp_array is not None else None
                aux_vec = self._compute_aux_vec(meta["x_dim"], meta["y_dim"], meta["center_x"], meta["center_y"], sharp_row)
                if aux_vec is not None:
                    meta["aux_vec"] = aux_vec

        _t3_start = time.perf_counter()
        if self.transform is not None:
            image = self.transform(image)
            #this transforms the image to fixed size
        _t3 = time.perf_counter()

        self._t_io += _t1 - _t0
        self._t_norm += _t2 - _t1
        self._t_transform += _t3 - _t3_start
        self._t_count += 1
        if self._t_count % self._t_log_every == 0:
            n = self._t_count
            print(
                f"[ARDataset timing | n={n}] "
                f"IO={1000*self._t_io/n:.1f}ms  "
                f"norm={1000*self._t_norm/n:.1f}ms  "
                f"transform={1000*self._t_transform/n:.1f}ms  "
                f"total={1000*(self._t_io+self._t_norm+self._t_transform)/n:.1f}ms  "
                f"(avg per sample)",
                flush=True,
            )

        if self.return_meta:
            return image, meta
        return image



    def _normalize_clamp_hmi_log1p_z_norm_aia(self, image: torch.Tensor, print_m: bool = False) -> torch.Tensor:

        """clamps and linearly rescales HMI channels (std value +-300)
        applies log1p + z-score normalization to all aia channels using pre-computed global means and stds
        """

        ### Note: normalize on GPUs
        
        
        # Clamp and rescale HMI channels
        for i, ch in enumerate(self.channel_list):
            if ch.startswith("hmi_"):
                image[i] = clamp_and_rescale_hmi_channel(image[i], print_m=print_m
                )
            if ch.startswith("aia"):
                if ch not in CHANNEL_LOG1P_MEANS or ch not in CHANNEL_LOG1P_STDS:
                    raise ValueError(f"No mean/std mapping found for channel {ch} in normalization.")
                mean, std = CHANNEL_LOG1P_MEANS.get(ch, None), CHANNEL_LOG1P_STDS.get(ch, None)
                if mean is None or std is None:
                    raise ValueError(f"Mean and std must be provided for channel {ch} in normalization.")
                image[i] = log1p_norm_single_channel(
                    image[i],
                    z_norm=True,
                    channel_mean=mean,
                    channel_std=std,
                    print_m=print_m
                )
        return image

    def _normalize_full_log1p_z_norm(self, image: torch.Tensor) -> torch.Tensor:

        """applies log1p + z-score normalization to all channels using pre-computed global means and stds
        """
        normalized_channels = []
        for i, ch in enumerate(self.channel_list):
            if ch not in CHANNEL_LOG1P_MEANS or ch not in CHANNEL_LOG1P_STDS:
                raise ValueError(f"No mean/std mapping found for channel {ch} in normalization.")
            mean = CHANNEL_LOG1P_MEANS[ch]
            std = CHANNEL_LOG1P_STDS[ch]
            normalized_channel = log1p_norm_single_channel(
                image[i],
                z_norm=True,
                channel_mean=mean,
                channel_std=std,
            )
            normalized_channels.append(normalized_channel)
        
        return torch.stack(normalized_channels, dim=0)

    def _normalize_additive_noise_hmi_log1p_z_norm_aia(self, image: torch.Tensor, print_m: bool = False) -> torch.Tensor:
        """applies additive noise standardization to HMI channels
         and log1p + z-score normalization to AIA channels
          using pre-computed global means and stds
        """
        for i, ch in enumerate(self.channel_list):
            if ch.startswith("hmi_"):
                image[i] = apply_additive_noise_standardization_to_channel_image(image[i], 
                ch, 
                print_m=print_m
                )
            if ch.startswith("aia"):
                if ch not in CHANNEL_LOG1P_MEANS or ch not in CHANNEL_LOG1P_STDS:
                    raise ValueError(f"No mean/std mapping found for channel {ch} in normalization.")
                mean, std = CHANNEL_LOG1P_MEANS.get(ch, None), CHANNEL_LOG1P_STDS.get(ch, None)
                if mean is None or std is None:
                    raise ValueError(f"Mean and std must be provided for channel {ch} in normalization.")
                image[i] = log1p_norm_single_channel(
                    image[i],
                    z_norm=True,
                    channel_mean=mean,
                    channel_std=std,
                    print_m=print_m
                   # print_m=True
                )
        return image
    
    def _apply_zero_out_hmi_noise(self, image: torch.Tensor, print_m: bool = False) -> torch.Tensor:
        """sets all HMI pixel values with abs(B) < self.zero_out_hmi_noise to zero
        uses different thresholds for los and transverse components if self.zero_out_hmi_noise is a dict with keys "los" and "transverse"
        """
        for i, ch in enumerate(self.channel_list):
            if ch in ("hmi_m", "hmi_bz"):
                image[i] = torch.where(
                    image[i].abs() < self.zero_out_hmi_noise.get("los", 0),
                    torch.tensor(0.0, dtype=image.dtype, device=image.device),
                    image[i]
                )
                if print_m:
                    print(f"Applied zero-out noise threshold to {ch} with value {self.zero_out_hmi_noise.get('los', 0)}")
            if ch in ("hmi_bx", "hmi_by"):
                image[i] = torch.where(
                    image[i].abs() < self.zero_out_hmi_noise.get("transverse", 0),
                    torch.tensor(0.0, dtype=image.dtype, device=image.device),
                    image[i]
                )
                if print_m:
                    print(f"Applied zero-out noise threshold to {ch} with value {self.zero_out_hmi_noise.get('transverse', 0)}")
        return image




    
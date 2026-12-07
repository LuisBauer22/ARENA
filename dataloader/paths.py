"""Central place for filesystem locations used across the repository.

Two roots are configurable via environment variables:

``BZ_DATA_ROOT``
    Directory that holds the (large) image data, i.e. the folders
    ``AARPs/``, ``AARPs_by_timestamp/``, ``Surya_low_res_data_v2/``, ...
    Defaults to ``<repo>/data/external``.

``BZ_EXPERIMENTS_ROOT``
    Directory where training runs (checkpoints, logs, predictions) are written.
    Defaults to ``<repo>/experiments``.

Everything that ships with the repository (index files, event catalogues,
configs) is addressed relative to the repository root.

Config files may use the placeholders ``${BZ_DATA_ROOT}``, ``${BZ_EXPERIMENTS_ROOT}``
and ``${REPO_ROOT}`` (or any other environment variable); relative paths are
resolved against the repository root. Use :func:`resolve_path` /
:func:`resolve_config_paths` to turn config values into absolute paths.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = Path(os.environ.get("BZ_DATA_ROOT") or REPO_ROOT / "data" / "external")
EXPERIMENTS_ROOT = Path(os.environ.get("BZ_EXPERIMENTS_ROOT") or REPO_ROOT / "experiments")

# Files that ship with the repository.
INDEX_FILES_DIR = REPO_ROOT / "data" / "index_files"
CONFIG_DIR = REPO_ROOT / "config"

# Image data below DATA_ROOT.
AARP_DIR = DATA_ROOT / "AARPs"  # per-HARP cutouts: YYYY/MM/<harp>/SHARP_<harp>_<YYYYMMDD>_<HHMM>.h5
AARP_BY_TIMESTAMP_DIR = DATA_ROOT / "AARPs_by_timestamp"  # all ARs of one hour: YYYY/MM/<YYYYMMDD>_<HHMM>.h5
FULL_DISK_DIR = DATA_ROOT / "Surya_full_data_hourly"  # full-disk NetCDF: YYYY/MM/<YYYYMMDD>_<HHMM>.nc
FULL_DISK_LOW_RES_DIR = DATA_ROOT / "Surya_low_res_data_v2"

_PLACEHOLDERS = {
    "BZ_DATA_ROOT": DATA_ROOT,
    "BZ_EXPERIMENTS_ROOT": EXPERIMENTS_ROOT,
    "REPO_ROOT": REPO_ROOT,
}


def resolve_path(value: str | os.PathLike | None, base: Path = REPO_ROOT) -> str | None:
    """Expand placeholders / environment variables / ``~`` and make ``value`` absolute.

    Relative paths are resolved against ``base`` (the repository root by default).
    ``None`` is passed through unchanged.
    """
    if value is None:
        return None
    s = str(value)
    for name, root in _PLACEHOLDERS.items():
        s = s.replace("${" + name + "}", str(root)).replace("$" + name, str(root))
    s = os.path.expanduser(os.path.expandvars(s))
    if "$" in s:
        raise ValueError(f"Unresolved environment variable in path {value!r} (got {s!r})")
    if not os.path.isabs(s):
        s = str(base / s)
    return s


# (section, key) pairs of config entries that hold filesystem paths.
CONFIG_PATH_KEYS = (
    ("data", "aarp_base"),
    ("data", "index_dir"),
    ("data", "val_index_dir"),
    ("model", "pretrained"),  # only when it is a string (checkpoint path); booleans pass through
    ("logs", "checkpoint_root_dir"),
)


def resolve_config_paths(cfg: dict) -> dict:
    """Resolve all known path entries of a training config in place (and return it)."""
    for section, key in CONFIG_PATH_KEYS:
        sub = cfg.get(section)
        if isinstance(sub, dict) and isinstance(sub.get(key), (str, os.PathLike)):
            sub[key] = resolve_path(sub[key])
    return cfg


def existing_path(path: str | os.PathLike) -> str:
    """Return ``path`` if it exists, otherwise try it below ``$BZ_MOUNT_PREFIX``.

    Useful on clusters where the same directory is reachable under two mount points
    (e.g. ``/home/...`` and ``/lustre/home/...``): set ``BZ_MOUNT_PREFIX=/lustre``.
    """
    path = str(path).rstrip("/")
    if os.path.exists(path):
        return path
    prefix = os.environ.get("BZ_MOUNT_PREFIX")
    if prefix:
        alt = prefix.rstrip("/") + path
        if os.path.exists(alt):
            return alt
    raise FileNotFoundError(f"Could not find {path}")

"""Definitions shared by the per-AR (single AR flare prediction) cross-validation scripts.

Mirrors evaluation/cross_val_full_disk.py / cross_val_mil.py, but for the per_ar
pipeline (config/flare_per_ar/*.yaml, dataloader/flare_ar_dataset.py).

month_data_dict defines 5 train/val date-range splits (one per 2-month block of
the year), each with a 30-day temporal buffer excluded from training on both
sides of the validation window (ranges are applied to every year, so for jan_feb
the buffer before Jan 1 is December). The jan_feb fold is identical to the
already finished run
  ..._all_channels_Jan_Feb_val
(train Apr 1 - Nov 30). "xxxx" placeholders are substituted with a concrete year
by the dataset.
"""
import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

month_data_dict = {
    "jan_feb": {
        "val_date_range": ["xxxx-01-01", "xxxx-02-28"],
        "train_date_range": [["xxxx-04-01", "xxxx-11-30"]],
        "run_suffix": "Jan_Feb_val",
    },
    "march_april": {
        "val_date_range": ["xxxx-03-01", "xxxx-04-30"],
        "train_date_range": [["xxxx-01-01", "xxxx-01-29"], ["xxxx-05-31", "xxxx-12-31"]],
        "run_suffix": "Mar_Apr_val",
    },
    "may_june": {
        "val_date_range": ["xxxx-05-01", "xxxx-06-30"],
        "train_date_range": [["xxxx-01-01", "xxxx-03-31"], ["xxxx-07-31", "xxxx-12-31"]],
        "run_suffix": "May_Jun_val",
    },
    "july_august": {
        "val_date_range": ["xxxx-07-01", "xxxx-08-31"],
        "train_date_range": [["xxxx-01-01", "xxxx-05-31"], ["xxxx-10-01", "xxxx-12-31"]],
        "run_suffix": "Jul_Aug_val",
    },
    "september_october": {
        "val_date_range": ["xxxx-09-01", "xxxx-10-31"],
        "train_date_range": [["xxxx-01-01", "xxxx-07-31"], ["xxxx-12-01", "xxxx-12-31"]],
        "run_suffix": "Sep_Oct_val",
    },
}

base_config = "config/flare_per_ar/flare_per_ar_confirmed_only_all_channels_cv.yaml"

# the base config's run_name ends in this; it is swapped for the fold's run_suffix
BASE_RUN_SUFFIX = "Jan_Feb_val"


def per_ar_run_name_for_month(base_run_name: str, month_entry: dict) -> str:
    """Per-fold run_name: the base run_name with its trailing 'Jan_Feb_val' replaced by
    the fold's run_suffix (or '<base>_cv_<suffix>' if the base name doesn't end that way)."""
    if base_run_name.endswith(BASE_RUN_SUFFIX):
        return base_run_name[: -len(BASE_RUN_SUFFIX)] + month_entry["run_suffix"]
    return f"{base_run_name}_cv_{month_entry['run_suffix']}"


def build_config_for_month(base_cfg: dict, month_key: str, month_entry: dict) -> dict:
    """Returns a deep copy of base_cfg with the val/train date ranges and run_name for
    the given month fold substituted in."""
    import copy

    cfg = copy.deepcopy(base_cfg)
    cfg["data"]["val_date_range"] = month_entry["val_date_range"]
    cfg["data"]["train_date_range"] = month_entry["train_date_range"]
    cfg["logs"]["run_name"] = per_ar_run_name_for_month(base_cfg["logs"]["run_name"], month_entry)
    return cfg

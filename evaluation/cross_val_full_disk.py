"""Definitions shared by the full-disk cross-validation scripts.

month_data_dict defines 5 train/val date-range splits (one per 2-month block of
the year), each with a 15-day temporal buffer excluded from training on both
sides of the validation window (for jan_feb the buffer before Jan 1 is the end
of December, since ranges are applied to every year). "xxxx" placeholders are substituted with a concrete year by whatever
consumes these ranges downstream (see data/index_files/Bz_prediction/Readme.md).
"""

REPO_DIR = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))

month_data_dict = {
    "jan_feb": {
        "val_date_range": ["xxxx-01-01", "xxxx-02-28"],
        "train_date_range": [["xxxx-03-16", "xxxx-12-16"]],
    },
    "march_april": {
        "val_date_range": ["xxxx-03-01", "xxxx-04-30"],
        "train_date_range": [["xxxx-01-01", "xxxx-02-13"], ["xxxx-05-16", "xxxx-12-31"]],
    },
    "may_june": {
        "val_date_range": ["xxxx-05-01", "xxxx-06-30"],
        "train_date_range": [["xxxx-01-01", "xxxx-04-15"], ["xxxx-07-16", "xxxx-12-31"]],
    },
    "july_august": {
        "val_date_range": ["xxxx-07-01", "xxxx-08-31"],
        "train_date_range": [["xxxx-01-01", "xxxx-06-15"], ["xxxx-09-16", "xxxx-12-31"]],
    },
    "september_october": {
        "val_date_range": ["xxxx-09-01", "xxxx-10-31"],
        "train_date_range": [["xxxx-01-01", "xxxx-08-16"], ["xxxx-11-16", "xxxx-12-31"]],
    },
}

base_config = "config/full_disk_images/flare_full_disk.yaml"


def full_disk_run_name_for_month(month_str: str, base_run_name: str | None = None) -> str:
    """Takes in a month key (e.g. 'jan_feb') and returns the corresponding run_name.

    Without base_run_name this is the name of the original flare cross-val runs;
    with it, the per-fold name is derived from the base config's run_name."""
    if base_run_name is not None:
        return f"{base_run_name}_cv_{month_str}"
    return f"flare_full_disk_low_res_undersampling_pre_2017_train_val_{month_str}_correct_channels_2015_incl"


def build_config_for_month(
    base_cfg: dict, month_key: str, month_entry: dict, use_base_run_name: bool = False,
) -> dict:
    """Returns a deep copy of base_cfg with the val/train date ranges and run_name for
    the given month fold substituted in. If use_base_run_name is set, the fold run_name
    is "<base run_name>_cv_<month_key>" instead of the original flare cross-val name."""
    import copy

    cfg = copy.deepcopy(base_cfg)
    cfg["data"]["val_date_range"] = month_entry["val_date_range"]
    cfg["data"]["train_date_range"] = month_entry["train_date_range"]
    base_run_name = base_cfg["logs"]["run_name"] if use_base_run_name else None
    cfg["logs"]["run_name"] = full_disk_run_name_for_month(month_key, base_run_name)
    return cfg

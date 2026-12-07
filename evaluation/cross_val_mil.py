"""Definitions shared by the MIL (aggregate) cross-validation scripts.

Mirrors evaluation/cross_val_full_disk.py, but for the MIL/aggregate_probability
pipeline (config/ar_aggregates/*.yaml, dataloader/aggregate_dataset.py).

month_data_dict defines 5 train/val date-range splits (one per 2-month block of
the year), each with a 15-day temporal buffer excluded from training on both
sides of the validation window (for jan_feb the buffer before Jan 1 is the end
of December, since ranges are applied to every year). "xxxx" placeholders are substituted with a
concrete year by AggregateARDataset.filter_by_date_range.
"""
import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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

base_config = "config/ar_aggregates/flare_mil.yaml"


def mil_run_name_for_month(base_run_name: str, month_str: str) -> str:
    """Takes in the base config's run_name and a month key (e.g. 'jan_feb') and
    returns the corresponding per-fold run_name."""
    return f"{base_run_name}_cv_{month_str}"


def build_config_for_month(base_cfg: dict, month_key: str, month_entry: dict) -> dict:
    """Returns a deep copy of base_cfg with the val/train date ranges and run_name for
    the given month fold substituted in."""
    import copy

    cfg = copy.deepcopy(base_cfg)
    cfg["data"]["val_date_range"] = month_entry["val_date_range"]
    cfg["data"]["train_date_range"] = month_entry["train_date_range"]
    cfg["logs"]["run_name"] = mil_run_name_for_month(base_cfg["logs"]["run_name"], month_key)
    return cfg

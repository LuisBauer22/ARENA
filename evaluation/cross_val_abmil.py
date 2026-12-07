"""Definitions shared by the abmil cross-validation scripts.

month_data_dict defines 5 train/val date-range splits (one per 2-month block of
the year). "xxxx" placeholders are substituted with a concrete year by whatever
consumes these ranges downstream (see data/index_files/Bz_prediction/Readme.md).
"""

REPO_DIR = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))

month_data_dict = {
    "jan_feb": {
        "val_date_range": ["xxxx-01-01", "xxxx-02-28"],
        "train_date_range": [["xxxx-04-01", "xxxx-11-30"]],
    },
    "march_april": {
        "val_date_range": ["xxxx-03-01", "xxxx-04-30"],
        "train_date_range": [["xxxx-01-01", "xxxx-01-31"], ["xxxx-06-01", "xxxx-12-31"]],
    },
    "may_june": {
        "val_date_range": ["xxxx-05-01", "xxxx-06-30"],
        "train_date_range": [["xxxx-01-01", "xxxx-03-31"], ["xxxx-08-01", "xxxx-12-31"]],
    },
    "july_august": {
        "val_date_range": ["xxxx-07-01", "xxxx-08-31"],
        "train_date_range": [["xxxx-01-01", "xxxx-05-31"], ["xxxx-10-01", "xxxx-12-31"]],
    },
    "september_october": {
        "val_date_range": ["xxxx-09-01", "xxxx-10-31"],
        "train_date_range": [["xxxx-01-01", "xxxx-07-31"], ["xxxx-12-01", "xxxx-12-31"]],
    },
}

base_config = "config/ar_aggregates/flare_mil.yaml"


def full_disk_run_name_for_month(month_str: str) -> str:
    """Takes in a month key (e.g. 'jan_feb') and returns the corresponding run_name."""
    return f"flare_full_disk_low_res_undersampling_pre_2017_train_val_{month_str}_correct_channels_2015_incl"

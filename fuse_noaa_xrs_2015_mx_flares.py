"""
Extract M/X-class flares from the 2015 NOAA XRS raw file (which was missing from
the original NOAA_XRS_MX_flares_start_times_and_class.csv master list), merge them
into the master list, and recompute the 24h-lookahead hourly labels.
"""
import numpy as np
import pandas as pd

FULL_DISK_DIR = "data/Flare_dataset/full_disk_dataset"
RAW_2015 = f"{FULL_DISK_DIR}/NOAA_XRS/sci_xrsf-l2-flrpt_geo_y2015_v1-0-1.csv"
MASTER_MX_CSV = f"{FULL_DISK_DIR}/NOAA_XRS_MX_flares_start_times_and_class.csv"
HOURLY_LABELS_CSV = f"{FULL_DISK_DIR}/NOAA_XRS_hourly_labels_MX_Flares_24h_2010-2024.csv"


def main():
    # 1. Extract M/X flares from the 2015 raw NOAA_XRS file
    raw2015 = pd.read_csv(RAW_2015)
    mx2015 = raw2015[raw2015["flare_class"].str.startswith(("M", "X"), na=False)][
        ["start_time", "flare_class"]
    ]
    mx2015 = mx2015.rename(
        columns={"start_time": "Flare_Start_Time", "flare_class": "Flare_Class"}
    )
    print(f"2015 M/X flares found: {len(mx2015)}")
    print(mx2015["Flare_Class"].str[0].value_counts())

    # 2. Merge into master MX flare list, sorted by time, deduped
    master = pd.read_csv(MASTER_MX_CSV)
    fused = pd.concat([master, mx2015], ignore_index=True)
    fused["Flare_Start_Time"] = pd.to_datetime(fused["Flare_Start_Time"])
    fused = (
        fused.drop_duplicates(subset="Flare_Start_Time")
        .sort_values("Flare_Start_Time")
        .reset_index(drop=True)
    )
    print(f"master before: {len(master)}  after: {len(fused)}")

    fused_out = fused.copy()
    fused_out["Flare_Start_Time"] = fused_out["Flare_Start_Time"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    fused_out.to_csv(MASTER_MX_CSV, index=False)

    # 3. Recompute hourly labels over the full existing timestamp grid using the
    #    corrected flare list: label=1 if any M/X flare starts within [t, t+24h)
    hourly = pd.read_csv(HOURLY_LABELS_CSV)
    hourly["timestamp"] = pd.to_datetime(hourly["timestamp"])

    flare_times = fused["Flare_Start_Time"].sort_values().values
    ts = hourly["timestamp"].values
    window_end = ts + np.timedelta64(24, "h")
    idx_left = np.searchsorted(flare_times, ts, side="left")
    idx_right = np.searchsorted(flare_times, window_end, side="left")
    new_labels = (idx_right > idx_left).astype(int)

    diff_mask = new_labels != hourly["label"].values
    print(f"labels changed: {diff_mask.sum()}")
    print(hourly.loc[diff_mask, "timestamp"].dt.year.value_counts())

    hourly["label"] = new_labels
    hourly.to_csv(HOURLY_LABELS_CSV, index=False)
    print("done")


if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import glob
from datetime import datetime

# Read all NOAA XRS CSV files
xrs_dir = "data/Flare_dataset/full_disk_dataset/NOAA_XRS/"
csv_files = sorted(glob.glob(f"{xrs_dir}sci_xrsf-l2-flrpt_geo_y*.csv"))

print(f"Found {len(csv_files)} NOAA XRS files")
print("Reading and combining files...")

# Read and concatenate all files
dfs = []
for csv_file in csv_files:
    try:
        df = pd.read_csv(csv_file)
        dfs.append(df)
        print(f"  Loaded: {csv_file.split('/')[-1]} ({len(df)} records)")
    except Exception as e:
        print(f"  Error loading {csv_file}: {e}")

df_all = pd.concat(dfs, ignore_index=True)
print(f"\nTotal records: {len(df_all)}")

# Convert time columns to datetime
df_all['time'] = pd.to_datetime(df_all['time'])
df_all['start_time'] = pd.to_datetime(df_all['start_time'])
df_all['end_time'] = pd.to_datetime(df_all['end_time'])

# a) Filter for dates between 12/05/2010 and 31/12/2024
start_date = pd.to_datetime('2010-05-12')
end_date = pd.to_datetime('2024-12-31')
df_filtered = df_all[(df_all['time'] >= start_date) & (df_all['time'] <= end_date)].copy()

print(f"\nOriginal dataset: {len(df_all)} flares")
print(f"Filtered dataset (2010-05-12 to 2024-12-31): {len(df_filtered)} flares")

# Save filtered dataset
output_path_filtered = "data/Flare_dataset/full_disk_dataset/NOAA_XRS_flares_2010-2024.csv"
df_filtered.to_csv(output_path_filtered, index=False)
print(f"\nSaved filtered dataset to: {output_path_filtered}")

# b) Calculate time differences and plot histograms
df_filtered['start_to_end_minutes'] = (df_filtered['end_time'] - df_filtered['start_time']).dt.total_seconds() / 60

# Print statistics
print("\n" + "="*70)
print("NOAA XRS FLARE DURATION STATISTICS (2010-2024)")
print("="*70)
print("\nStart to End (minutes):")
print(df_filtered['start_to_end_minutes'].describe())

# Create histogram
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
ax.hist(df_filtered['start_to_end_minutes'], bins=50, edgecolor='black', alpha=0.7)
ax.set_xlabel('Time (minutes)')
ax.set_ylabel('Count')
ax.set_title('NOAA XRS: Start to End Duration (2010-2024)')
ax.set_yscale('log')

plt.tight_layout()
plt.savefig('data/Flare_dataset/full_disk_dataset/NOAA_XRS_duration_histogram.png', dpi=300)
print(f"\nHistogram saved to: data/Flare_dataset/full_disk_dataset/NOAA_XRS_duration_histogram.png")

# c) Filter for M and X class flares
df_mx = df_filtered[df_filtered['flare_class'].str.contains('^[MX]', regex=True, na=False)].copy()

print(f"\nM and X class flares in filtered dataset: {len(df_mx)}")
print("\nClass distribution in M/X subset:")
print(df_mx['flare_class'].value_counts().sort_index())

# Save M/X class dataset
output_path_mx = "data/Flare_dataset/full_disk_dataset/NOAA_XRS_flares_2010-2024_MX_class.csv"
df_mx.to_csv(output_path_mx, index=False)
print(f"\nSaved M/X class flares to: {output_path_mx}")

# Create subset files from M/X class data
print("\n" + "="*70)
print("CREATING M/X CLASS SUBSET FILES")
print("="*70)

# a) Create file with only Start times and Class
df_start_class = df_mx[['start_time', 'flare_class']].copy()
df_start_class.columns = ['Flare_Start_Time', 'Flare_Class']
df_start_class = df_start_class.sort_values('Flare_Start_Time').reset_index(drop=True)

output_a = "data/Flare_dataset/full_disk_dataset/NOAA_XRS_MX_flares_start_times_and_class.csv"
df_start_class.to_csv(output_a, index=False)
print(f"\na) Saved start times and class: {output_a}")
print(f"   Records: {len(df_start_class)}")

# b) Create hourly timestamps for the entire timeframe
start_dt = df_mx['start_time'].min()
end_dt = df_mx['start_time'].max()

print(f"\n   Timeframe: {start_dt} to {end_dt}")

# Generate hourly timestamps
hourly_timestamps = pd.date_range(start=start_dt, end=end_dt, freq='h')
df_hourly = pd.DataFrame({'Hour_UTC': hourly_timestamps})

output_b = "data/Flare_dataset/full_disk_dataset/NOAA_XRS_hourly_timestamps_2010-2024.csv"
df_hourly.to_csv(output_b, index=False)
print(f"\nb) Saved hourly timestamps: {output_b}")
print(f"   Total hours: {len(df_hourly)}")
print(f"   Date range: {df_hourly['Hour_UTC'].min()} to {df_hourly['Hour_UTC'].max()}")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"1. Date-filtered (2010-05-12 to 2024-12-31): {len(df_filtered)} flares")
print(f"   → {output_path_filtered}")
print(f"2. Duration histogram plotted")
print(f"   → data/Flare_dataset/full_disk_dataset/NOAA_XRS_duration_histogram.png")
print(f"3. M/X class only ({len(df_mx)} flares)")
print(f"   → {output_path_mx}")
print(f"4. M/X subset files created:")
print(f"   a) {output_a} ({len(df_start_class)} records)")
print(f"   b) {output_b} ({len(df_hourly)} hourly slots)")

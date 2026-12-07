# Example data for the inference notebook

Used by [`notebooks/flare_mil_inference.ipynb`](../../notebooks/flare_mil_inference.ipynb). All files are from
the test period (2017) and were not seen in training. The model itself is in
[`checkpoints/7ch_2016_2017_split_best_run_sept_oct_val/`](../../checkpoints/7ch_2016_2017_split_best_run_sept_oct_val/config.yaml).

| Path | Content |
|------|---------|
| `bags/2017/09/20170904_1400.h5` | all 8 active regions on the disk at 2017-09-04 14:00 (label 1: NOAA AR 12673 produces M flares in the next 24 h) |
| `bags/2017/02/20170202_0000.h5` | all 6 active regions at 2017-02-02 00:00 (label 0) |
| `flare_index/total.csv` | index of the two hours, same format as `data/index_files/*/total.csv` |
| `timeseries/20170902_0000_20170908_1200_predictions.pt` | predictions and attention weights of the model for 2–8 September 2017 (every 2 h), written by `evaluation/plot_prob_and_weights_timeseries.py` from the full data |
| `full_disk/<timestamp>.npz` | full-disk HMI magnetogram (`hmi_m`) and AIA 171 Å (`aia171`), averaged 4×4 to 1024×1024 pixels (float16), for display only. AR bounding boxes in the `.h5` files are in 4096-pixel coordinates: divide by `downsample_factor`. |

The bag files have the same layout as `$BZ_DATA_ROOT/AARPs_by_timestamp/` (one group `sharp_<HARP>` per AR,
seven channels, the SHARP header as group attributes). The full-disk images are derived from the
[Surya](https://github.com/NASA-IMPACT/Surya) SDO dataset.

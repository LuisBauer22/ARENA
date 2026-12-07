# Tutorial 2 — Training on the full dataset

> [!WARNING]
> **This tutorial explains the process only: the commands below cannot be run with this repository alone.**
> They need the full SDO dataset (AR cutouts and full-disk images 2010–2024, about 4 TB), which is
> **not publicly available**. It documents how the models and results of the paper were produced, and how
> to run the pipeline if you have the data in the layout described below.
>
> Without the full data you can still
> * run the trained model and plot its attention maps and time series:
>   [inference notebook](../../notebooks/flare_mil_inference.ipynb);
> * run every step of the pipeline (index, training, evaluation, attention, time series) on the bundled
>   sample data: [Tutorial 1](01_sample_data.md).

The same steps as [Tutorial 1](01_sample_data.md), on SDO data from 2010–2024. Training on it needs a GPU.

## 1. Data layout

Put (or link) the image data below one directory and point `BZ_DATA_ROOT` at it:

```
$BZ_DATA_ROOT/
├── AARPs/                    per-AR cutouts:    YYYY/MM/<HARP>/SHARP_<HARP>_<YYYYMMDD>_<HHMM>.h5   (per-AR pipeline)
├── AARPs_by_timestamp/       all ARs per hour:  YYYY/MM/<YYYYMMDD>_<HHMM>.h5                       (MIL pipeline)
├── Surya_low_res_data_v2/    full-disk images:  YYYY/MM/<YYYYMMDD>_<HHMM>.nc                       (full-disk pipeline)
└── Surya_full_data_hourly/   full-resolution full-disk images (only for attention plots)
```

```bash
export BZ_DATA_ROOT=/path/to/data
export BZ_EXPERIMENTS_ROOT=/path/to/experiments
```

`AARPs_by_timestamp/` is built from `AARPs/` with `data_visualization/consolidate_aarps.py`.

## 2. Build the index files

```bash
uv run python data/index_files/rebuild_index_files.py --workers 16
```

This scans the three image folders in parallel (one process per month directory; ~1 min on
the cluster for 861k per-AR files) and writes `data/index_files/<dataset>/total.csv`:

| Index directory | Used by | Rows |
|-----------------|---------|------|
| `flare_ar_24h_lookahead` | per-AR | every AR and hour, label from the AR's own flares (SWAN-SF + Flare_DB) |
| `flare_ar_24h_lookahead_confirmed_only` | per-AR | as above, without negatives of uncertain origin (2010–2017) |
| `aggregate_flare_24h_lookahead` | MIL | every hour, label from the NOAA XRS M/X catalogue |
| `aggregate_flare_24h_lookahead_2h_cadence` | MIL | the same, even hours only |
| `aggregate_flare_24h_lookahead_2h_cadence_n{108,695}_events` | MIL | only 108 / 695 of the flares kept (data-efficiency experiments) |
| `full_disk_flare_24h_lookahead[_2h_cadence]` | full-disk | MIL labels, pointing to the full-disk images |

The exact labelling rules are in the docstring of `rebuild_index_files.py`. Useful options:
`--only <dataset> …` (build a subset), `--skip-scan` (reuse the file lists in
`data/index_files/image_files_indices/`), `--out-dir` + `--compare-to` (rebuild into another
folder and diff against existing indices).

## 3. Train

The three flare pipelines share `training/train.py`; the `pipeline:` key of the config selects one.

| Pipeline | Config | Model |
|----------|--------|-------|
| AR-based MIL | `config/ar_aggregates/flare_mil.yaml` | shared ResNet-18 per AR → ABMIL pooling → head |
| per-AR | `config/flare_per_ar/flare_per_ar.yaml` | ResNet-18 on one AR cutout → head |
| full-disk | `config/full_disk_images/flare_full_disk.yaml` | ResNet-18 on the downsampled full disk → head |

```bash
uv run python training/train.py --config config/ar_aggregates/flare_mil.yaml
```

Other MIL configs in `config/ar_aggregates/`: `flare_mil_pretrained_encoder.yaml` (encoder
initialised from a per-AR checkpoint via `model.pretrained: <path>`), `flare_mil_frozen_encoder.yaml`,
`flare_mil_n108_events.yaml` / `flare_mil_n695_events.yaml` (fewer flare events).

### On an HTCondor cluster

```bash
uv run train_condor --config config/ar_aggregates/flare_mil.yaml --start_submission
```

This creates the run directory, copies the config into it (`train_settings.yaml`), writes a
submission file from the `condor:` section of the config and submits it. Inside the job,
`train_condor` trains, checkpoints, and resubmits itself when the job's time limit is reached
until training is complete. `BZ_DATA_ROOT` and `BZ_EXPERIMENTS_ROOT` are passed on to the job.
Monitor with `condor_q`; the job logs are written to the run directory.

### Cross-validation

`evaluation/run_cross_val_mil.py`, `run_cross_val_per_ar.py` and `run_cross_val_full_disk.py`
write one config per two-month validation block (five folds) and submit a `train_condor` job
for each (`--dry_run` only writes the configs). Afterwards collect the best validation and the
test metrics of all folds into one CSV:

```bash
uv run python evaluation/run_cross_val_mil.py --config config/ar_aggregates/flare_mil.yaml
uv run python evaluation/summarize_cross_val.py --config config/ar_aggregates/flare_mil.yaml
```

## 4. Evaluate and interpret

Each run directory contains the same files as in Tutorial 1 (metrics, test predictions,
`attention/*.pt` for MIL). To re-evaluate:

```bash
RUN=$BZ_EXPERIMENTS_ROOT/mil/fixed_size_images/resnet18/<run_name>
uv run test_evaluation --run_dir $RUN                       # best checkpoint on data.test_date_range
uv run evaluate_val --run_dir $RUN --checkpoint $RUN/checkpoints/<checkpoint>.pt
```

**Attention on the solar disk.** For a MIL run with `attention/val_attention.pt`, draw each
AR's attention weight as a box on the full-disk magnetogram:

```bash
uv run python evaluation/plot_attention.py --run_dir $RUN --timestamp 20110218_0000 --channel hmi_m -o attention.png
```

The output (`attention_fixed_factor_highlight_red.png`) shows one box per AR, shaded by its ABMIL
weight relative to uniform attention (default colormap `highlight_red`: opacity rises with the weight), and annotated with whether that AR produces an M/X flare
in the next 24 h. The full-disk image is read from `$BZ_DATA_ROOT/Surya_full_data_hourly`
(override with `SURYA_SDO_BASE`). For timestamps before 2018 the script stops with an error if an
AR has a per-AR flare that is not confirmed by the global catalogue — choose another timestamp.

`evaluation/plot_prob_and_weights_timeseries.py` runs a model over a time window and plots the flare
probability and every AR's attention weight over time (see Tutorial 1, step 7):

```bash
uv run python evaluation/plot_prob_and_weights_timeseries.py --start 20170902_0000 --end 20170908_1200 --cadence_hours 2
uv run python evaluation/plot_prob_and_weights_timeseries.py --predictions $RUN/attention/test_attention.pt \
    --start 20170902_0000 --end 20170908_1200    # plot the attention file of a training run instead
```

`evaluation/plot_attention_gif.py` renders the 24 h leading up to a flare as an animation, and
`evaluation/plot_attention_histograms.py` compares attention distributions of flaring and
non-flaring hours (see Tutorial 1).

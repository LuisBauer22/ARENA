# Tutorial 1 — The pipeline on the bundled sample data

This tutorial runs the whole workflow (index → inputs → training → evaluation → attention)
on the small sample of SDO data in `data/tiny_test_datasets/`. It needs no external data and
no GPU; every step takes well under a minute on a laptop CPU.

> The sample covers a handful of hours in 2010, 2011 and 2024. The models trained here are
> **not meaningful** — the point is to see what each step does and what it writes.

## 0. Setup

Run all commands from the repository root.

```bash
uv sync    # installs the environment (Python 3.11)
```

Training runs are written to `experiments/` in the repository (set `BZ_EXPERIMENTS_ROOT` to write them
elsewhere; the paths below assume the default).

## 1. Build the index files

Training never scans image folders. It reads an index `total.csv` with one row per image:
its timestamp, its path relative to `data.aarp_base`, and its label. Build the indices for the
sample data with:

```bash
uv run python data/index_files/rebuild_index_files.py --tiny
```

```
[scan] AARPs: 118 files in 4 month dirs of .../data/tiny_test_datasets/flare_per_ar
[scan] AARPs_by_timestamp: 60 files in 6 month dirs of .../data/tiny_test_datasets/ar_aggregate
[build] flare_ar_24h_lookahead: 118 rows, 2 positive (1.69%) -> data/index_files/tiny/flare_ar_24h_lookahead/total.csv
[build] aggregate_flare_24h_lookahead: 60 rows, 32 positive (53.33%) -> data/index_files/tiny/aggregate_flare_24h_lookahead/total.csv
```

Two indices are written to `data/index_files/tiny/`:

| Index | One row per | Label = 1 iff … |
|-------|-------------|-----------------|
| `flare_ar_24h_lookahead` | active region (HARP) and hour | an M/X flare **of this AR** (SWAN-SF / Flare_DB catalogues) starts in the next 24 h |
| `aggregate_flare_24h_lookahead` | hour (all ARs on the disk = one MIL bag) | an M/X flare **anywhere on the Sun** (NOAA GOES XRS) starts in the next 24 h |

```bash
head -3 data/index_files/tiny/aggregate_flare_24h_lookahead/total.csv
```
```
timestamp,filepath,label,lookahead_hours
2010-05-27 03:00:00,2010/05/20100527_0300.h5,0,24.0
2010-06-11 20:00:00,2010/06/20100611_2000.h5,1,24.0
```

Exactly the same script and labelling rules build the full-size indices (Tutorial 2).

## 2. Look at an input

Each MIL sample is one HDF5 file per hour, holding one group per active region
(`sharp_<HARP number>`) with the cutouts in up to seven channels
(`hmi_m`, `hmi_bx`, `hmi_by`, `hmi_bz`, `aia131`, `aia171`, `aia304`):

```bash
uv run python data_visualization/plot_aggregate_aarp.py \
    --h5_file data/tiny_test_datasets/ar_aggregate/2010/06/20100612_1300.h5 \
    -o experiments/input_20100612_1300.png
```

The figure has one row per active region in the bag (here HARPs 49, 51 and 54). Add
`-c aia171 -c hmi_bz` (repeatable, added to `hmi_m`) to show more channels. The per-AR pipeline uses the same cutouts, stored as
one file per AR and hour under `data/tiny_test_datasets/flare_per_ar/YYYY/MM/<HARP>/`.

## 3. Train the AR-based MIL model

```bash
uv run python training/train.py --config config/tutorial/flare_mil_tiny.yaml
```

What happens (see the comments in the config):

1. `AggregateARDataset` loads, for every hour in the index, all AR cutouts of that hour and
   resizes them to 224×224 (`data.image_format`). Train / val / test are selected by date
   (`train_date_range`, `val_date_range`, `test_date_range`).
2. A shared ResNet-18 encodes every AR into a feature vector; disk position and cutout size are
   appended as auxiliary features (`use_position`, `use_original_patch_dim`).
3. Attention-based MIL pooling (`aggregation_method: abmil_attention`) weights the ARs and
   combines them into one vector per hour; an MLP head outputs the flare logit.
4. Training runs for `total_steps: 20` and validates every `steps_till_validation: 10` steps.
   At the end the best checkpoint (by validation TSS) is evaluated on the test range and the
   attention weights of every validation/test bag are saved.

The run directory is `experiments/mil/fixed_size_images/resnet18/tutorial_flare_mil_tiny/`:

| File | Content |
|------|---------|
| `checkpoints/model_best_step_*.pt`, `model_latest_step_*.pt` | model weights |
| `train_metrics.csv`, `val_metrics.csv` | TSS, HSS, TPR, TNR, precision, F1, average precision, loss per validation step |
| `train_batch_metrics.csv` | the same per training batch |
| `test_set_predictions.csv` | `timestamp, prob, label` for every test hour |
| `test_set_results.csv` | test metrics of the best checkpoint |
| `attention/val_attention.pt`, `attention/test_attention.pt` | per hour: HARP numbers, label, logit and the ABMIL weight of every AR |
| `{train,val,test}_datetime_filtered.csv` | the hours that ended up in each split |

> The tiny test range contains no flaring hours, so the test TSS is −1 or 0. That is expected here.

## 4. Inspect the attention weights

```bash
uv run python evaluation/plot_attention_histograms.py \
    --run_dir experiments/mil/fixed_size_images/resnet18/tutorial_flare_mil_tiny
```

This pools the ABMIL weight of every AR over all validation hours and plots their distribution for
flaring vs. non-flaring hours (`attention/attention_histogram.png`). The weights of one hour sum to 1,
so with N ARs on the disk uniform attention is 1/N. In Python:

```python
import torch
att = torch.load("experiments/mil/fixed_size_images/resnet18/tutorial_flare_mil_tiny/attention/test_attention.pt",
                 weights_only=False)
entry = att["20110201_0000"]
entry["sharp_nums"], entry["abmil_weights"], entry["logit"], entry["label"]
```

With full-disk images available, `evaluation/plot_attention.py` draws these weights as boxes on
the solar disk (Tutorial 2); the [inference notebook](../../notebooks/flare_mil_inference.ipynb) shows
the result for two example hours.

## 5. Evaluate a checkpoint again

Re-run the validation set with any checkpoint:

```bash
uv run evaluate_val --config config/tutorial/flare_mil_tiny.yaml \
    --checkpoint experiments/mil/fixed_size_images/resnet18/tutorial_flare_mil_tiny/checkpoints/model_best_step_000010.pt
```

Results go to `experiments/mil/fixed_size_images/resnet18/tutorial_flare_mil_tiny/val_evaluations/`.
The best checkpoint is saved after the validation step with the highest TSS; if `checkpoints/` holds a
different `model_best_step_*.pt`, use that file instead.

`uv run train_condor --config <config>` (without `--start_submission`) trains exactly like
`train.py`, but first copies the config into the run directory as `train_settings.yaml`. That run
directory can then be re-evaluated on the test range with
`uv run test_evaluation --run_dir experiments/mil/fixed_size_images/resnet18/tutorial_flare_mil_tiny`.

## 6. Train the per-AR model (optional)

The per-AR pipeline classifies single AR cutouts. It can be used on its own or to pre-train the
encoder of the MIL model (`model.pretrained: <checkpoint path>` in a MIL config):

```bash
uv run python training/train.py --config config/tutorial/flare_per_ar_tiny.yaml
```

The run is written to `experiments/single_AR_Flare_prediction/fixed_size_images/resnet18/tutorial_flare_per_ar_tiny/`
with the same metric and prediction files (no attention, since there is no aggregation).

## 7. Probability and attention over time, with the trained model

The model trained above is only a smoke test. The trained model in
`checkpoints/7ch_2016_2017_split_best_run_sept_oct_val/` can be run on the 37 consecutive hours of
sample data from 11–13 June 2010:

```bash
uv run python evaluation/plot_prob_and_weights_timeseries.py \
    --aarp_base data/tiny_test_datasets/ar_aggregate --start 20100611_2000 --end 20100613_0800
```

This runs the model on every hour (about 20 s on a CPU), saves the predictions and attention weights
to `experiments/timeseries/20100611_2000_20100613_0800_prob_and_weights_predictions.pt`, and plots the
flare probability (top) and the attention weight of every AR (bottom) to
`experiments/timeseries/20100611_2000_20100613_0800_prob_and_weights.png` (plus a `_raw_weights`
version). Shaded hours have label 1; dashed lines mark the start of the M flares of 12 and 13 June.

> June 2010 lies in the training period of this model (2010–2016), so this shows how the plot works,
> not how well the model generalises. The [notebook](../../notebooks/flare_mil_inference.ipynb) shows
> the same plot for a test-period week (September 2017).

## Next

[Tutorial 2](02_full_data.md) runs the same steps on the full 2010–2024 dataset.

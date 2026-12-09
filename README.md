# ARENA: Active Region attENtion Aggregation for interpretable solar flare prediction

Code for the paper **ARENA: Active Region attENtion Aggregation for interpretable solar flare prediction**
by Luis Bauer, Annalena Kofler, Andrés Asensio Ramos, Aparna Venkataramanasastry, Valentín Martínez Pillet and Bernhard Schölkopf,
accepted at the *Representations for the Physical Sciences* workshop at NeurIPS 2026
([workshop page](https://representations-physical-sciences.github.io/workshop-2026/papers/paper-85.html) · [arXiv:2610.32758](https://arxiv.org/abs/2610.32758)).

ARENA forecasts whether an M- or X-class solar flare starts anywhere on the Sun within the next 24 h. Every active region (AR) on the disk is cut out of SDO/HMI magnetograms and SDO/AIA EUV images (SHARP cutouts) and encoded with a shared ResNet; attention-based Multiple Instance Learning (MIL) combines the variable number of ARs into one whole-Sun forecast. The model is trained with weak supervision, a single flare/no-flare label per hour and no information on which AR flares, and its attention weights localize the active region that drives the prediction. In the paper it reaches a Heidke skill score of 0.45, comparable to other flare prediction approaches.

## Abstract

Predicting solar flares is a challenging space-weather forecasting problem with potentially significant impacts on Earth's upper atmosphere, including disruptions to radio communications.
We propose Active Region attENtion Aggregation (ARENA), a neural network architecture that predicts solar flares from a variable number of active-region cutouts while learning to identify the region most relevant to the prediction.
ARENA is trained using multiple-instance learning under weak supervision, requiring only a flare/no-flare label for the observation and no labels specifying the flare origin.
The learned attention mechanism therefore provides a means of localizing the active region driving the prediction without explicit origin annotations.
ARENA achieves a Heidke skill score of 0.45 which is comparable to other flare prediction approaches.
These results demonstrate that active-region-based aggregation can provide an efficient and interpretable approach to solar flare prediction.

## Results

On the held-out test set, ARENA reaches:

| Metric | Score |
|---|---|
| Heidke skill score (HSS) | 0.45 |
| True skill statistic (TSS) | 0.61 |

**Start here:** [inference and attention-map notebook](notebooks/flare_mil_inference.ipynb) (trained model, example hours, CPU) · [Tutorial 1: the pipeline on the bundled sample data](docs/tutorials/01_sample_data.md) · [Tutorial 2: training on the full dataset](docs/tutorials/02_full_data.md)

> **Data availability.** The full training dataset (SDO cutouts and full-disk images 2010–2024, about 4 TB) is not online yet. For now this repository supports **inference with the trained model** (`checkpoints/`, [notebook](notebooks/flare_mil_inference.ipynb)) and the **tutorials on the bundled sample data**. The complete training pipeline is included and documented ([Tutorial 2](docs/tutorials/02_full_data.md)), but needs the full data to reproduce the paper's results.

---

## Approach

The repository contains three flare pipelines that share data loading, encoders and training code:

- **AR-based MIL (main model)**: all ARs present at a given hour form one *bag*. A shared encoder embeds every AR, attention-based MIL pooling (ABMIL) or a Transformer combines them, and a head predicts the whole-disk flare label.
- **Per-AR baseline**: a single AR cutout is classified for a flare of that AR within 24 h. Its encoder can initialise the MIL encoder.
- **Full-disk baseline**: a ResNet on the downsampled full-disk image, without AR cutouts.

---

## Architecture Overview

```
Per-AR baseline
───────────────
SHARP cutout (C×H×W)
    └─► ARResNetEncoder  (ResNet-18/50 + optional Fourier/SHARP aux MLP)
            └─► ClassificationHead (MLP) → logit

AR-based MIL
────────────
Timestamp with N active regions: {AR_1, ..., AR_N}  (B×N×C×H×W)
    └─► ARResNetEncoder  (shared weights, applied independently)   → (B×N×D)
            └─► [optional: Transformer self-attention layers]      → (B×N×D)
                    └─► ABMIL / mean / max / CLS pooling           → (B×D)
                            └─► ClassificationHead → logit
```

**Auxiliary scalar features** (position on disk, patch size, SHARP summary parameters) are encoded with a Fourier feature MLP and concatenated to the ResNet embedding before aggregation.

---

## Repository Structure

```
├── checkpoints/                 # trained AR-based MIL model (weights + config)
├── config/
│   ├── ar_aggregates/           # AR-based MIL (flare_mil*.yaml)
│   ├── flare_per_ar/            # per-AR baseline
│   ├── full_disk_images/        # full-disk baseline
│   └── tutorial/                # small CPU configs for the sample data
├── data/
│   ├── examples/                # two example hours for the notebook
│   ├── Flare_dataset/           # flare catalogues (NOAA GOES XRS, SWAN-SF, Flare_DB) and hourly labels
│   ├── index_files/             # rebuild_index_files.py builds the index CSVs (total.csv) here
│   └── tiny_test_datasets/      # sample SDO cutouts for the tutorial
├── dataloader/
│   ├── paths.py                 # BZ_DATA_ROOT / BZ_EXPERIMENTS_ROOT, config path resolution
│   ├── ar_dataset.py            # base HDF5 dataset for AR cutouts
│   ├── flare_ar_dataset.py      # per-AR dataset
│   ├── aggregate_dataset.py     # one bag of ARs per timestamp (MIL)
│   ├── full_disk_dataset.py     # full-disk dataset
│   ├── normalization.py         # per-channel normalization
│   └── transforms.py            # resize / augmentations
├── models/
│   ├── AARP_encoder/            # ResNet encoder + Fourier MLP for scalar features
│   ├── MIL_aggregation/         # ABMIL and Transformer aggregation
│   └── heads/                   # classification head
├── training/
│   ├── train.py                 # training entry point for all pipelines
│   ├── train_pipeline_condor.py # HTCondor submission / resubmission (uv run train_condor)
│   ├── mil_model.py             # encoder + aggregation + head
│   ├── per_ar_pipeline.py       # encoder + head
│   ├── trainer.py               # training loop, checkpointing, test evaluation
│   ├── losses.py, metrics.py    # focal / weighted BCE; TSS, HSS, AP, ...
├── evaluation/                  # cross-validation, attention extraction and plots, metrics
├── data_visualization/          # data exploration and QA plots
├── surya/                       # helpers adapted from Surya (see surya/README.md)
├── notebooks/                   # inference + attention-map notebook
└── docs/tutorials/              # step-by-step tutorials
```

---

## Data

### Image Data

Images are stored as HDF5 files, one file per active region per timestamp (per-AR pipeline) or one file per timestamp grouping all active SHARPs (MIL pipeline).

**Available channels:**

| Channel  | Instrument   | Description                        |
|----------|--------------|------------------------------------|
| `hmi_m`  | SDO/HMI      | Line-of-sight magnetogram          |
| `hmi_bx` | SDO/HMI      | Transverse field (x-component)     |
| `hmi_by` | SDO/HMI      | Transverse field (y-component)     |
| `hmi_bz` | SDO/HMI      | Radial field (z-component)         |
| `aia131` | SDO/AIA      | EUV 131 Å (hot plasma / flares)    |
| `aia171` | SDO/AIA      | EUV 171 Å (quiet corona)           |
| `aia304` | SDO/AIA      | EUV 304 Å (chromosphere/transition)|

Each file also stores SHARP summary parameters and spatial metadata (bounding box, center coordinates, pixel scale) as HDF5 attributes.

### Labels

All labels are binary: does an M- or X-class flare start within the next 24 h?

| Pipeline | Flare source | Positive if … |
|----------|--------------|---------------|
| AR-based MIL, full-disk | NOAA GOES XRS flare list (`data/Flare_dataset/full_disk_dataset/`) | a flare starts anywhere on the Sun in (t, t+24 h] |
| per-AR | SWAN-SF and Flare_DB per-AR flare lists (`data/Flare_dataset/per_AR_dataset/`) | a flare of *this* AR (HARP) starts in (t, t+24 h] |

### Index Files

Training is driven by index CSVs in `data/index_files/<dataset>/total.csv` (one row per image, `filepath` relative to `data.aarp_base`):

```
timestamp  filepath  label  lookahead_hours  [harp_id  ar_first_seen]   # last two only for per-AR data
```

The train/val/test split is applied at load time from the date ranges in the config (`date_range`, `split`, optionally per AR via `split_per_ar`), so there are no static `train.csv`/`val.csv` files.

The index files are not part of the repository. Rebuild them from the image data and the flare catalogues in `data/Flare_dataset/`:

```bash
export BZ_DATA_ROOT=/path/to/data      # contains AARPs/, AARPs_by_timestamp/, Surya_low_res_data_v2/
uv run python data/index_files/rebuild_index_files.py --workers 16
```

The image folders are scanned in parallel, one process per month directory (~1 min for the full 2010–2024 dataset). The labelling rules for every dataset are documented at the top of [`rebuild_index_files.py`](data/index_files/rebuild_index_files.py). Use `--only <dataset>` to build a subset, `--skip-scan` to reuse existing file lists, and `--out-dir`/`--compare-to` to check a rebuild against existing files.

For the sample images in `data/tiny_test_datasets/`, `rebuild_index_files.py --tiny` builds small indices in `data/index_files/tiny/` (see [Tutorial 1](docs/tutorials/01_sample_data.md)).

---

## Setup

**Requirements:** Python 3.11, [uv](https://docs.astral.sh/uv/) package manager.

```bash
# Install dependencies
uv sync
# … plus Jupyter, for notebooks/flare_mil_inference.ipynb
uv sync --group notebook

# Verify installation
uv run python -c "import torch; print(torch.__version__)"
```

All scripts should be run with `uv run python …` to use the managed virtual environment.

### Data and output locations

Paths are configured with two environment variables (see [`dataloader/paths.py`](dataloader/paths.py)):

| Variable | Meaning | Default |
|----------|---------|---------|
| `BZ_DATA_ROOT` | Root of the image data (`AARPs/`, `AARPs_by_timestamp/`, `Surya_low_res_data_v2/`, …) | `<repo>/data/external` |
| `BZ_EXPERIMENTS_ROOT` | Where training runs (checkpoints, logs, predictions) are written | `<repo>/experiments` |
| `BZ_MOUNT_PREFIX` | Optional: alternative mount prefix tried when a recorded run directory is not found (e.g. `/lustre`) | unset |

```bash
export BZ_DATA_ROOT=/path/to/data
export BZ_EXPERIMENTS_ROOT=/path/to/experiments
```

Configs refer to them as `${BZ_DATA_ROOT}` / `${BZ_EXPERIMENTS_ROOT}`; other relative paths (e.g. `index_dir: data/index_files/...`) are resolved against the repository root. HTCondor jobs inherit these variables from the submitting shell.

### W&B (optional)

Experiment tracking via Weights & Biases is supported. To enable it, set `wandb.track_batch_metrics_wandb: true` in the config and authenticate:

```bash
uv run wandb login
```

---

## Training

```bash
# AR-based MIL
uv run python training/train.py --config config/ar_aggregates/flare_mil.yaml
# per-AR baseline
uv run python training/train.py --config config/flare_per_ar/flare_per_ar.yaml
# full-disk baseline
uv run python training/train.py --config config/full_disk_images/flare_full_disk.yaml
```

To initialise the MIL encoder from a per-AR run, set `model.pretrained` to its checkpoint (see `config/ar_aggregates/flare_mil_pretrained_encoder.yaml`).

### HTCondor Cluster

The `train_condor` entry point manages submission, checkpointing, and job resubmission on an HTCondor cluster:

```bash
# Submit a new job (creates the run directory and submission file, calls condor_submit)
uv run train_condor --config config/ar_aggregates/flare_mil.yaml --start_submission

# Run in the current shell instead (also what the job itself executes)
uv run train_condor --config config/ar_aggregates/flare_mil.yaml
```

The script automatically:
1. Copies the config into the run directory on first launch (so later config edits do not affect a running job).
2. Detects an existing checkpoint and resumes if found.
3. Resubmits a new HTCondor job when the time limit is reached and training is not yet complete.

Run directories are `$BZ_EXPERIMENTS_ROOT/<pipeline>/<image mode>/<backbone>/<run_name>/`; see [Tutorial 1](docs/tutorials/01_sample_data.md#3-train-the-ar-based-mil-model) for the files they contain.

---

## Configuration Reference

All training is config-driven. Key sections:

```yaml
pipeline: mil      # "mil", "per_ar" or "full_disk"
seed: 42
device: cuda       # "cuda", "cpu", or "auto"

data:
  aarp_base: ${BZ_DATA_ROOT}/AARPs_by_timestamp  # root directory of the image files
  index_dir: data/index_files/aggregate_flare_24h_lookahead_2h_cadence  # directory containing total.csv (relative to repo root)
  channels: ["hmi_m", "aia171"]   # subset of 7 available channels
  image_format: 224               # resize images to 224×224 (null = original size)
  date_range: ["2010-01-01", "2016-12-31"]       # train + val period
  train_date_range: ["xxxx-04-01", "xxxx-11-30"]  # sub-ranges of date_range; "xxxx" = every year
  val_date_range: ["xxxx-01-01", "xxxx-02-28"]    # (Mar and Dec are left out as buffers)
  test_date_range: ["2017-01-01", "2024-12-31"]  # held out, must not overlap date_range
  channel_normalization: clamp_hmi_log1p_z_norm_EUV  # normalization scheme

model:
  arch: resnet18                  # "resnet18" or "resnet50"
  pretrained: false               # ImageNet initialization
  aggregation_method: abmil_attention  # "abmil_attention", "mean", "max", "CLS"
  use_position: true              # append disk-center offset (x, y) to embedding
  use_original_patch_dim: true    # append patch size (w, h) to embedding
  use_fourier_embedding: true     # encode scalars with Fourier features
  fourier_K: 8                    # frequency bands per scalar
  sharp_params: null              # list of SHARP parameters to include, or null
  head_hidden: 256
  head_dropout: 0.3

training:
  total_steps: 100000             # gradient step budget (overrides epochs if set)
  batch_size: 32
  lr: 1.0e-7
  weight_decay: 1.0e-3
  undersample_negatives: 5.0      # ratio of negatives:positives; true = 1:1
  augmentations: ["rot90", "rot180", "rot270"]  # null to disable
  focal_alpha: null               # set together with focal_gamma to use FocalLoss
  focal_gamma: null
  loss_weight_factor: null        # positive class weight for BCEWithLogitsLoss

logs:
  checkpoint_root_dir: ${BZ_EXPERIMENTS_ROOT}
  run_name: my_experiment
  steps_till_validation: 1000     # validate every N gradient steps

wandb:
  save_checkpoints_wandb: false
  track_batch_metrics_wandb: true

condor:
  num_gpus: 1
  num_cpus: 65
  memory_cpus: 393216             # MB
  bid: 25                         # HTCondor bid (MPI-IS cluster)
  time_limit_seconds: 345600      # 4 days; job checkpoints and resubmits
```

---

## Metrics

The following metrics are computed on the validation set after each validation step:

| Metric | Description |
|--------|-------------|
| TSS (True Skill Statistic) | TPR − FPR; 1 = perfect, 0 = random |
| HSS (Heidke Skill Score) | Skill relative to a random forecast |
| ROC-AUC | Area under ROC curve |
| Average Precision | Area under precision-recall curve |

---

## Data Visualization

Scripts in `data_visualization/` are used for data exploration and QA:

| Script | Purpose |
|--------|---------|
| `get_aarps.py` | Download and inspect AARP HDF5 cutouts |
| `visualize_augmentations.py` | Visualize augmentation effects on cutouts |
| `visualize_flare_ar_sanity_check.py` | Sanity-check dataset index vs. image files |
| `pixel_histograms.py` | Channel pixel value distributions |
| `plot_aarp.py` | Plot a single AARP cutout with all channels |
| `plot_aggregate_aarp.py` | Plot all AR cutouts of one MIL bag (one timestamp) |

---

## Channel Normalization Schemes

| Scheme | HMI | AIA |
|--------|-----|-----|
| `clamp_hmi_log1p_z_norm_EUV` | Clamp ±300 G, linear rescale | log1p + z-score (precomputed) |
| `log1p_z_norm` | log1p + z-score | log1p + z-score |
| `histogram` | Histogram equalization | Histogram equalization |
| `additive_noise_hmi_log1p_z_norm_EUV` | Additive-noise standardization | log1p + z-score |
| `custom_rescale_log1p_z_norm` | Custom per-channel rescale + log1p z-norm | Same |

---

## Augmentations

Available augmentation types (applied consistently across all AR channels at the same timestamp):

- `rot90`, `rot180`, `rot270`, `rot+5`, `rot-5`, `rot+10`, `rot-10` — rotation
- `flip_x`, `flip_y` — mirror
- `blur` — Gaussian blur
- `noise` — additive Gaussian noise

Position metadata (disk-center offset, patch dimensions) is updated to reflect spatial augmentations.

---

## Citation

If you use this code, please cite:

```bibtex
@misc{bauer2026arena,
  title         = {{ARENA}: Active Region attENtion Aggregation for interpretable solar flare prediction},
  author        = {Bauer, Luis and Kofler, Annalena and Asensio Ramos, Andr{\'e}s and Venkataramanasastry, Aparna and Mart{\'i}nez Pillet, Valent{\'i}n and Sch{\"o}lkopf, Bernhard},
  year          = {2026},
  eprint        = {2610.32758},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.SR},
  doi           = {10.48550/arXiv.2610.32758},
  note          = {Representations for the Physical Sciences workshop at NeurIPS 2026}
}
```

---

## License and Acknowledgements

This project is licensed under the [Apache License 2.0](LICENSE).

The helper modules `surya/utils/distributed.py`, `surya/utils/log.py` and `surya/utils/misc.py` are adapted from [Surya](https://github.com/NASA-IMPACT/Surya), the heliophysics foundation model by NASA-IMPACT and IBM (Apache License 2.0); see [`surya/README.md`](surya/README.md) and [`NOTICE`](NOTICE). The full-disk pipeline uses SDO data in the Surya data format. If you use this code, please also cite Surya:

```bibtex
@article{roy2025surya,
  title={Surya: Foundation Model for Heliophysics},
  author={Roy, Sujit and Schmude, Johannes and Lal, Rohit and Gaur, Vishal and Freitag, Marcus and Kuehnert, Julian and van Kessel, Theodore and Hegde, Dinesha V and Mu{\~n}oz-Jaramillo, Andr{\'e}s and Jakubik, Johannes and others},
  journal={arXiv preprint arXiv:2508.14112},
  year={2025}
}
```

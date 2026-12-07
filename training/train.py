"""Training entry point for flare prediction (Phase 1 and Phase 2).

Usage:
    # Phase 1 — per-AR
    uv run python training/train.py --config config/flare_per_ar.yaml

    # Phase 2 — MIL, warm-start encoder from Phase 1
    uv run python training/train.py --config config/flare_mil.yaml \\
        --encoder_ckpt checkpoints/per_ar/best.pt
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import (
    #Sequence,
     cast
)
import numpy as np
import os
import pandas as pd
import torch
import yaml
import wandb
from tqdm import tqdm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler
from torch.utils.data import DataLoader, WeightedRandomSampler
from wandb.sdk.wandb_run import Run

from dataloader.flare_ar_dataset import SWANFlareDataset
from dataloader.paths import CONFIG_DIR, REPO_ROOT, resolve_config_paths, resolve_path
from dataloader.aggregate_dataset import AggregateARDataset, collate_disk_batch
from dataloader.full_disk_dataset import FullDiskARDataset
from dataloader.transforms import no_norm_resize_transform
from training.mil_model import MIL_MODEL
from training.aggregate_probability_model import AggregateProbabilityModel, _resolve_legacy_model_cfg
from training.per_ar_pipeline import PerARFlarePipeline
from training.losses import FocalLoss
from training.trainer import Trainer, evaluate_test_set_with_cache

# from surya.utils.log import timing_decorator

# Repo root as seen by *this* checkout — resolving relative config paths against this
# (rather than the CWD) means the same relative data.index_dir works whether train.py
# runs from the main clone or any git worktree, as long as each checkout has its own
# copy of data/index_files.
PROJECT_ROOT = REPO_ROOT


def resolve_relative_path(path: str | os.PathLike | None, base: Path = PROJECT_ROOT) -> str | None:
    """Resolve a config path: expand ${BZ_DATA_ROOT}/${BZ_EXPERIMENTS_ROOT}/env vars and
    make relative paths absolute against `base` (the project root). See dataloader/paths.py."""
    return resolve_path(path, base=base)


def normalize_data_paths(cfg: dict) -> None:
    """Resolve all path entries of the config in place (data.aarp_base, data.index_dir,
    data.val_index_dir, model.pretrained, logs.checkpoint_root_dir)."""
    resolve_config_paths(cfg)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(requested_device: str | None) -> str:
    """Resolve the runtime device and fail fast on broken CUDA setups.

    A requested CUDA device should only be accepted if PyTorch can actually
    initialize CUDA on the current node. Otherwise the job would silently fall
    back to CPU or hang later during model transfer.
    """
    if requested_device is None or requested_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"


    if requested_device=="cpu":
        print("CPU device requested. Training will run on CPU.", flush=True)
        requested_device = "cpu"
    if requested_device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but PyTorch could not initialize CUDA on this node. "
                "Check the node's NVIDIA driver, CUDA module, and Condor GPU placement."
            )
        try:
            index = torch.cuda.current_device()
            torch.cuda.get_device_name(index)
        except Exception as exc:  # pragma: no cover - runtime environment dependent
            raise RuntimeError(
                "CUDA was requested, but CUDA initialization failed on this node. "
                "This usually means the driver/runtime environment is incompatible."
            ) from exc

    return requested_device


def build_per_ar(
    cfg: dict, encoder_ckpt: str | None = None, build_model: bool = True, device: str | torch.device = "cpu"
) -> tuple:
    data_cfg = cfg["data"]
    model_cfg = cfg.get("model", {})
    aarp_base = data_cfg["aarp_base"]
    index_dir = data_cfg["index_dir"]
    channels = data_cfg.get("channels", None)
    date_range = data_cfg.get("date_range", ["2010-01-01", "2018-12-31"])
    image_format = data_cfg.get("image_format", None)
    if isinstance(image_format, int):
        transform = no_norm_resize_transform(image_format)
    elif image_format is None or image_format == "original":
        transform = None  # this will lead to errors when batching
    else:
        raise NotImplementedError(
            "Only integer image_format (resize) is currently supported"
        )

    train_cfg = cfg.get("training", {})
    augmentations = train_cfg.get("augmentations", None)
    augment_negatives = train_cfg.get("augment_negatives", False)
    augment_validation = train_cfg.get("augment_validation", False)
    undersample_negatives = train_cfg.get("undersample_negatives", False)
    seed = cfg.get("seed", 42)
    channel_normalization = data_cfg.get("channel_normalization", None)

    if model_cfg.get("arch") is not None:
        print(f"Using channel normalization in pipeline: {channel_normalization}")
    #num_workers = train_cfg.get("num_workers", 4)
    # ????os.cpu_count() - 1 if torch.cuda.is_available() else 0?

    model_cfg = cfg.get("model", {})
    sharp_params = model_cfg.get("sharp_params", None)
    if sharp_params is not None:
        print(f"Using sharp parameters in model: {sharp_params}")
    use_original_patch_dim = model_cfg.get("use_original_patch_dim", False)
    use_position = model_cfg.get("use_position", False)
    if use_position:
        print("Using positional embedding in model.")
    use_fourier_embedding = model_cfg.get("use_fourier_embedding", False)
    if use_fourier_embedding:
        print("Using Fourier positional encoding in model.")
    log_patch_dim = model_cfg.get("log_patch_dim", False)
    if log_patch_dim:
        print("Using log(x_dim), log(y_dim) as patch size features.")

    arch = model_cfg.get("arch", "resnet18")
    mlp_only = arch is None
    if mlp_only:
        print("MLP-only mode (arch=null): skipping image loading.")

    train_ds = SWANFlareDataset(
        index_dir=index_dir,
        aarp_base=aarp_base,
        date_range=tuple(date_range),
        split=data_cfg.get("train_date_range", None),
        channels=channels,
        transform=transform,  # rescale_pixels
        load_images=not mlp_only,
        zero_out_hmi_noise=data_cfg.get("zero_out_hmi_noise", False),
        channel_normalization=data_cfg.get("channel_normalization", None),
        mode="train",
        augmentations=augmentations,
        augment_negatives=augment_negatives,
        augment_validation=augment_validation,
        undersample_negatives=undersample_negatives,
        seed=seed,
        split_per_ar=data_cfg.get("split_per_ar", False),
        sharp_params=sharp_params,
        use_original_patch_dim=use_original_patch_dim,
        use_position=use_position,
        use_fourier_embedding=use_fourier_embedding,
        log_patch_dim=log_patch_dim,
    )
    val_ds = SWANFlareDataset(
        index_dir=index_dir,
        aarp_base=aarp_base,
        date_range=tuple(date_range),
        split=data_cfg.get("val_date_range", None),
        channels=channels,
        transform=transform,
        load_images=not mlp_only,
        zero_out_hmi_noise=data_cfg.get("zero_out_hmi_noise", False),
        channel_normalization=data_cfg.get("channel_normalization", None),
        mode="val",
        augmentations=augmentations,
        augment_negatives=augment_negatives,
        augment_validation=augment_validation,
        split_per_ar=data_cfg.get("split_per_ar", False),
        sharp_params=sharp_params,
        use_original_patch_dim=use_original_patch_dim,
        use_position=use_position,
        use_fourier_embedding=use_fourier_embedding,
        log_patch_dim=log_patch_dim,
    )
    g = torch.Generator()
    g.manual_seed(seed)

    if cfg.get("training", {}).get("weighted_sampler", False):
        # WeightedRandomSampler expects a sequence of floats (weights).
        # Convert tensor weights to a Python float list if necessary.
        weights = train_ds.class_weights
        if isinstance(weights, torch.Tensor):
            weights = weights.float().tolist()
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True, generator=g)
        print(f" Using weighted sampler with weights={weights}", flush=True)
        # this was the default for runs till 08/05/26 3pm, but now controlled by config flag
        # =>wandb: if training.weighted_sampler is not set/null, and run ist started before 08/05/26 3pm, it will default to True;
        # if run is started after that, it will default to False
        # all old runs without undersampling have this "bug"

    else:
        sampler = None

    num_workers = train_cfg.get("num_workers", 4) if device.startswith("cuda") else 0
    print(f"Using num_workers={num_workers} for DataLoader.", flush=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        sampler=sampler,
        shuffle=(sampler is None),  # mutually exclusive with sampler
        num_workers=num_workers,
        persistent_workers=train_cfg.get("persistent_workers", False),
        worker_init_fn=worker_init_fn,
        pin_memory=True,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,  # noch zu True?????
        num_workers=num_workers,
        persistent_workers=train_cfg.get("persistent_workers", False),
        worker_init_fn=worker_init_fn,
        pin_memory=True,
        generator=g,
    )

    if build_model:
        in_channels = (
            0
            if mlp_only
            else (len(channels) if channels else model_cfg.get("in_channels", 4))
        )
        model = PerARFlarePipeline(
            in_channels=in_channels,
            arch=arch,
            pretrained=model_cfg.get("pretrained", False),
            use_original_patch_dim=model_cfg.get("use_original_patch_dim", False),
            use_position=model_cfg.get("use_position", False),
            use_fourier_embedding=model_cfg.get("use_fourier_embedding", False),
            num_sharp_params=len(sharp_params) if sharp_params else 0,
            aux_layers=model_cfg.get("aux_layers", [32, 32]),
            head_hidden=model_cfg.get("head_hidden", 256),
            head_dropout=model_cfg.get("head_dropout", 0.3),
        )
    else:
        model = None

    return model, train_loader, val_loader


def worker_init_fn(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)



# Wide bound passed as `date_range` to per_ar/full_disk test datasets — the real
# restriction comes from `split=data_cfg["test_date_range"]`, which supports both a
# flat [start, end] pair and a list of (optionally year-wildcarded) ranges.
_WIDE_DATE_BOUND = ("1900-01-01", "2100-12-31")


def build_per_ar_test_loader(cfg: dict, device: str | torch.device) -> DataLoader:
    """Build the held-out test-set DataLoader for the per_ar pipeline."""
    data_cfg = cfg["data"]
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    aarp_base = data_cfg["aarp_base"]
    index_dir = data_cfg["index_dir"]
    channels = data_cfg.get("channels", None)
    image_format = data_cfg.get("image_format", None)
    if isinstance(image_format, int):
        transform = no_norm_resize_transform(image_format)
    elif image_format is None or image_format == "original":
        transform = None
    else:
        raise NotImplementedError("Only integer image_format (resize) is currently supported")

    sharp_params = model_cfg.get("sharp_params", None)
    arch = model_cfg.get("arch", "resnet18")
    mlp_only = arch is None

    test_ds = SWANFlareDataset(
        index_dir=index_dir,
        aarp_base=aarp_base,
        date_range=_WIDE_DATE_BOUND,
        split=data_cfg.get("test_date_range"),
        channels=channels,
        transform=transform,
        load_images=not mlp_only,
        zero_out_hmi_noise=data_cfg.get("zero_out_hmi_noise", False),
        channel_normalization=data_cfg.get("channel_normalization", None),
        mode="test",
        augmentations=None,
        augment_negatives=False,
        augment_validation=False,
        undersample_negatives=False,
        split_per_ar=data_cfg.get("split_per_ar", False),
        sharp_params=sharp_params,
        use_original_patch_dim=model_cfg.get("use_original_patch_dim", False),
        use_position=model_cfg.get("use_position", False),
        use_fourier_embedding=model_cfg.get("use_fourier_embedding", False),
        log_patch_dim=model_cfg.get("log_patch_dim", False),
    )
    batch_size = train_cfg.get("batch_size", 32) if str(device).startswith("cuda") else 1
    num_workers = train_cfg.get("num_workers", 4) if str(device).startswith("cuda") else 0
    return DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    )


def build_full_disk_test_loader(cfg: dict, device: str | torch.device) -> DataLoader:
    """Build the held-out test-set DataLoader for the full_disk pipeline."""
    data_cfg = cfg["data"]
    train_cfg = cfg.get("training", {})
    aarp_base = data_cfg["aarp_base"]
    index_dir = data_cfg["index_dir"]
    channels = data_cfg.get("channels", None)
    image_format = data_cfg.get("image_format", None)
    if isinstance(image_format, int):
        transform = no_norm_resize_transform(image_format)
    elif image_format is None or image_format == "original":
        transform = None
    else:
        raise NotImplementedError("Only integer image_format (resize) is currently supported")

    test_ds = FullDiskARDataset(
        index_dir=index_dir,
        aarp_base=aarp_base,
        date_range=_WIDE_DATE_BOUND,
        split=data_cfg.get("test_date_range"),
        channels=channels,
        transform=transform,
        load_images=True,
        zero_out_hmi_noise=data_cfg.get("zero_out_hmi_noise", False),
        channel_normalization=data_cfg.get("channel_normalization", None),
        mode="test",
        augmentations=None,
        augment_negatives=False,
        augment_validation=False,
    )
    batch_size = train_cfg.get("batch_size", 32) if str(device).startswith("cuda") else 1
    num_workers = train_cfg.get("num_workers", 4) if str(device).startswith("cuda") else 0
    return DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


def build_mil_test_loader(cfg: dict, device: str | torch.device, run_dir: Path) -> DataLoader:
    """Build the held-out test-set DataLoader for the mil pipeline."""
    data_cfg = cfg["data"]
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})

    test_ds = AggregateARDataset(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        mode="test",
        run_dir=run_dir,
    )
    use_mil_collate = data_cfg.get("use_mil_collate", True)
    collate = collate_disk_batch if use_mil_collate else None
    batch_size = train_cfg.get("batch_size", 32) if str(device).startswith("cuda") else 1
    num_workers = train_cfg.get("num_workers", 4) if str(device).startswith("cuda") else 0
    return DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=True,
    )


def build_mil_val_loader(cfg: dict, device: str | torch.device, run_dir: Path) -> DataLoader:
    """Build only the validation-set DataLoader for the mil/aggregate_probability pipeline.

    Unlike `build_mil`, this never touches the (potentially much larger) training index —
    useful for standalone checkpoint evaluation where only `data.val_index_dir` (or
    `data.index_dir` as fallback) and `data.val_date_range` matter.
    """
    data_cfg = cfg["data"]
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})

    val_ds = AggregateARDataset(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        mode="val",
        run_dir=run_dir,
    )
    use_mil_collate = data_cfg.get("use_mil_collate", True)
    collate = collate_disk_batch if use_mil_collate else None
    batch_size = train_cfg.get("batch_size", 32) if str(device).startswith("cuda") else 1
    num_workers = train_cfg.get("num_workers", 4) if str(device).startswith("cuda") else 0
    return DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=True,
    )


def run_test_evaluation(cfg: dict |None , trainer: "Trainer", run_dir: Path, device: str | torch.device):
    """After training finishes: load the best (TSS-based) checkpoint and evaluate the held-out test set.

    No-ops if data.test_date_range is not configured, or no best checkpoint was saved.
    """
    data_cfg = cfg.get("data", {})
    if data_cfg.get("test_date_range", None) is None:
        print("No data.test_date_range configured — skipping test-set evaluation.", flush=True)
        return

    # save_model_checkpoint_local names best-mode checkpoints "model_best_{epoch|step}_NNNNNN.pt";
    # check_previous_checkpoints prunes older ones, so at most one should remain.
    if trainer is not None:
        best_ckpts = sorted(trainer.checkpoint_dir.glob("model_best_*.pt"))
        if not best_ckpts:
            print(f"No best checkpoint found in {trainer.checkpoint_dir} — skipping test-set evaluation.", flush=True)
            return
    best_ckpt_path = best_ckpts[-1]

    print(f"Loading best checkpoint (TSS={trainer.best_tss:.4f}) from {best_ckpt_path} for test-set evaluation.", flush=True)
    trainer.load_checkpoint(best_ckpt_path)

    pipeline = cfg.get("pipeline", "per_ar")
    if pipeline == "per_ar":
        test_loader = build_per_ar_test_loader(cfg, device=device)
    elif pipeline in ("mil", "aggregate_probability"):
        test_loader = build_mil_test_loader(cfg, device=device, run_dir=run_dir)
    elif pipeline == "full_disk":
        test_loader = build_full_disk_test_loader(cfg, device=device)
    else:
        raise ValueError(f"Unknown pipeline '{pipeline}'")

    output_csv = run_dir / "test_set_predictions.csv"
    test_results = trainer.evaluate_test_set_cached(test_loader, output_csv)
    if test_results:
        print(f"Test-set results (best checkpoint, val TSS={trainer.best_tss:.4f}): {test_results}", flush=True)
    trainer.save_test_attention_weights(test_loader)


def build_model_only(cfg: dict) -> torch.nn.Module:
    """Construct the model architecture for `cfg["pipeline"]` without building any datasets.

    Model construction only depends on `model`/`data.channels`/`data.index_dir` (for the
    bidir/standard classification_mode heuristic), never on the actual dataset contents,
    so this is a much faster path than `build_per_ar`/`build_mil`/`build_full_disk` when
    all that's needed is to load a checkpoint's weights (e.g. standalone test evaluation).
    """
    pipeline = cfg.get("pipeline", "per_ar")
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    channels = data_cfg.get("channels", None)

    if pipeline in ("per_ar", "full_disk"):
        sharp_params = model_cfg.get("sharp_params", None)
        arch = model_cfg.get("arch", "resnet18")
        mlp_only = arch is None
        in_channels = 0 if mlp_only else (len(channels) if channels else model_cfg.get("in_channels", 4))
        return PerARFlarePipeline(
            in_channels=in_channels,
            arch=arch,
            pretrained=model_cfg.get("pretrained", False),
            use_original_patch_dim=model_cfg.get("use_original_patch_dim", False),
            use_position=model_cfg.get("use_position", False),
            use_fourier_embedding=model_cfg.get("use_fourier_embedding", False),
            num_sharp_params=len(sharp_params) if sharp_params else 0,
            aux_layers=model_cfg.get("aux_layers", [32, 32]),
            head_hidden=model_cfg.get("head_hidden", 256),
            head_dropout=model_cfg.get("head_dropout", 0.3),
        )
    elif pipeline in ("mil", "aggregate_probability"):
        in_channels = len(channels) if channels else model_cfg.get("in_channels", 1)
        index_dir_name = Path(data_cfg.get("index_dir", "unknown_index_dir")).name
        classification_mode = "bidir" if "bidir" in index_dir_name else "standard_binary_classification"
        if pipeline == "mil":
            return MIL_MODEL(
                in_channels=in_channels, model_cfg=model_cfg, classification_mode=classification_mode,
                use_time_delta=cfg.get("training", {}).get("use_time_delta", False),
            )
        return AggregateProbabilityModel(in_channels=in_channels, model_cfg=model_cfg, classification_mode=classification_mode)
    else:
        raise ValueError(f"Unknown pipeline '{pipeline}'")


def run_standalone_test_evaluation(
    cfg: dict | None = None,
    checkpoint_path: str | Path | None = None,
    run_dir: Path | None = None,
) -> dict[str, float]:
    """Debug/standalone entry point: load a checkpoint and evaluate the held-out test set in isolation.

    Bypasses training entirely — builds only the model (via `build_model_only`, no train/val
    datasets) and the test-set loader, loads the checkpoint weights, then runs one full pass
    over `data.test_date_range`. Meant for `uv run test_evaluation --config ... --checkpoint ...`,
    used to debug crashes that only showed up in `run_test_evaluation` after a full training run.

    If `cfg` is omitted, `run_dir` must be given and its `train_settings.yaml` (the config
    snapshot `train_pipeline_condor.py` copies into every run directory) is loaded automatically.
    """
    if cfg is None:
        if run_dir is None:
            raise ValueError("Either `cfg` or `run_dir` must be provided.")
        config_path = Path(run_dir) / "train_settings.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"No train_settings.yaml found in run_dir={run_dir}")
        print(f"Auto-loading config from {config_path}", flush=True)
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

    if checkpoint_path is None:
        raise ValueError("`checkpoint_path` must be provided.")

    normalize_data_paths(cfg)
    set_seed(cfg.get("seed", 42))
    device = resolve_device(cfg.get("device", "auto"))
    pipeline = cfg.get("pipeline", "per_ar")
    print(f"Standalone test evaluation: pipeline={pipeline} device={device}", flush=True)

    data_cfg = cfg.get("data", {})
    if data_cfg.get("test_date_range", None) is None:
        raise ValueError("data.test_date_range must be set in the config to run test-set evaluation.")

    model_cfg = cfg.get("model", {})
    if model_cfg:
        cfg["model"] = _resolve_legacy_model_cfg(model_cfg, verbose=True)

    if run_dir is None:
        run_dir = get_local_run_dir(cfg, print_m=True)
    run_dir = Path(run_dir)

    model = build_model_only(cfg)

    pipeline_norm = "mil" if pipeline == "aggregate_probability" else pipeline
    if pipeline_norm == "per_ar":
        test_loader = build_per_ar_test_loader(cfg, device=device)
    elif pipeline_norm == "mil":
        test_loader = build_mil_test_loader(cfg, device=device, run_dir=run_dir)
    elif pipeline_norm == "full_disk":
        test_loader = build_full_disk_test_loader(cfg, device=device)
    else:
        raise ValueError(f"Unknown pipeline '{pipeline}'")

    train_cfg = cfg.get("training", {})
    # Optimizer/loss/scheduler are required by Trainer's constructor but are never used
    # (no training step runs here) — plain defaults are fine.
    optimizer = AdamW(model.parameters(), lr=train_cfg.get("lr", 1e-4))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    wandb_cfg = cfg.get("wandb", {})
    wandb_cfg["wandb_run"] = None
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        run_dir=run_dir,
        train_cfg=train_cfg,
        log_cfg=cfg.get("logs", {}),
        wandb_cfg=wandb_cfg,
        condor_cfg=cfg.get("condor", None),
        device=device,
        use_harp_id_key=(pipeline_norm == "per_ar"),
    )

    print(f"Loading checkpoint from {checkpoint_path} for standalone test-set evaluation.", flush=True)
    trainer.load_checkpoint(checkpoint_path)
    data_cfg = cfg.get("data", {})
    test_date_range = data_cfg.get("test_date_range", None)
    test_dataset_start = test_date_range[0] if isinstance(test_date_range, (list, tuple)) else ""
    test_dataset_end = test_date_range[1] if isinstance(test_date_range, (list, tuple)) else ""
    print(f"Test-set date range: {test_dataset_start} to {test_dataset_end}", flush=True)

    # Fixed filename (not suffixed with the date range) so this shares a cache with
    # run_test_evaluation's post-training evaluation, and across repeated standalone runs
    # with different test_date_range settings — see evaluate_test_set_cached.
    output_csv = run_dir / "test_set_predictions.csv"
    results = trainer.evaluate_test_set_cached(test_loader, output_csv)
    if results:
        print(f"Standalone test-set results (checkpoint={checkpoint_path}): {results}", flush=True)
    trainer.save_test_attention_weights(test_loader)
    return results


def parse_test_evaluation_args():
    parser = argparse.ArgumentParser(
        description="Run test-set evaluation in isolation, given a config (or run_dir) and a checkpoint."
    )
    # parser.add_argument(
    #     "--config", default=None,
    #     help="Path to the training config YAML (needs data.test_date_range). "
    #          "Not needed if --run_dir is given — its train_settings.yaml is used instead.",
    # )
    parser.add_argument(
        "--run_dir", required=True,
        help="Run directory containing train_settings.yaml. Used to auto-load the config "
             "when --config is omitted, and as the output directory for results.",
    )
    parser.add_argument(
        "--start_submission",
        action="store_true",
        help="Instead of running test-set evaluation here, submit a single HTCondor job "
             "that does (using the `condor` section of <run_dir>/train_settings.yaml). "
             "Logs go to <run_dir>/test_eval$(Cluster).{out,err,log}.",
    )
    parser.add_argument(
        "--cluster_id",
        type=str,
        default=None,
        help="HTCondor cluster ID, passed automatically via $(Cluster) in the submission file.",
    )
    #parser.add_argument("--checkpoint", default =None, help="Path to a model checkpoint (.pt) to load.")
    args = parser.parse_args()
    # if args.config is None and args.run_dir is None:
    #     parser.error("Either --config or --run_dir must be provided.")
    return args

def get_best_checkpoint(run_dir: Path) -> Path | None:
    """Return the path to the best checkpoint in run_dir, or None if none exists."""
    checkpoint_dir = run_dir / "checkpoints"
    if not checkpoint_dir.exists():
        print(f"No checkpoints directory found in {run_dir}.", flush=True)
        return None
    best_ckpts = sorted(checkpoint_dir.glob("model_best_*.pt"))
    if not best_ckpts:
        print(f"No best checkpoint found in {checkpoint_dir}.", flush=True)
        return None
    else:
        print(f"Found best checkpoint: {best_ckpts[-1]}", flush=True)
    return best_ckpts[-1]


def test_evaluation():
    """CLI entry point:

    `uv run test_evaluation --run_dir <run_dir>` (auto-loads `<run_dir>/train_settings.yaml`
    as the config and picks the best checkpoint from `<run_dir>/checkpoints`).

    Pass `--start_submission` to instead submit a single HTCondor job that runs this same
    evaluation on a compute node, using the `condor` section of `train_settings.yaml`
    (see `train_pipeline_condor.submit_test_evaluation_job`). Unlike `train_condor`, this
    never resubmits itself — test-set evaluation is a one-shot forward pass.
    """
    args = parse_test_evaluation_args()
    run_dir = Path(args.run_dir)
    cfg_path = run_dir / "train_settings.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    print(f"Loading config from {cfg_path}", flush=True)

    if args.start_submission:
        # Imported lazily: train_pipeline_condor imports from this module at load time,
        # so importing it back at module scope here would be circular.
        from training.train_pipeline_condor import submit_test_evaluation_job
        submit_test_evaluation_job(run_dir, cfg)
        return

    if args.cluster_id:
        print(f"HTCondor ClusterId: {args.cluster_id}", flush=True)

    best_ckpt_path = get_best_checkpoint(run_dir)
    run_standalone_test_evaluation(cfg, best_ckpt_path, run_dir=run_dir)


def run_standalone_val_evaluation(
    cfg: dict | None = None,
    checkpoint_path: str | Path | None = None,
    run_dir: Path | None = None,
    index_dir: str | Path | None = None,
) -> dict[str, float]:
    """Debug/standalone entry point: load a checkpoint and evaluate it on the validation set.

    Only supports the mil/aggregate_probability pipelines (the ones built on
    `AggregateARDataset`/`data.val_index_dir`). Bypasses training entirely — builds only
    the model and the val-set loader (via `build_mil_val_loader`, never the training set),
    loads the checkpoint weights, then runs one full pass over `data.val_date_range`.

    If `index_dir` is given, it overrides `data.val_index_dir` in `cfg` — e.g. to evaluate
    a model trained on weak/global labels against a smaller index with per-AR-confirmed
    instance labels, without touching the saved train_settings.yaml.

    If `cfg` is omitted, `run_dir` must be given and its `train_settings.yaml` (the config
    snapshot `train_pipeline_condor.py` copies into every run directory) is loaded automatically.
    """
    if cfg is None:
        if run_dir is None:
            raise ValueError("Either `cfg` or `run_dir` must be provided.")
        config_path = Path(run_dir) / "train_settings.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"No train_settings.yaml found in run_dir={run_dir}")
        print(f"Auto-loading config from {config_path}", flush=True)
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

    if checkpoint_path is None:
        raise ValueError("`checkpoint_path` must be provided.")

    pipeline = cfg.get("pipeline", "per_ar")
    if pipeline not in ("mil", "aggregate_probability"):
        raise NotImplementedError(
            f"run_standalone_val_evaluation only supports pipeline in ('mil', 'aggregate_probability'), "
            f"got '{pipeline}'."
        )

    data_cfg = cfg.setdefault("data", {})
    if index_dir is not None:
        print(f"Overriding data.val_index_dir with passed index_dir={index_dir}", flush=True)
        data_cfg["val_index_dir"] = str(index_dir)

    normalize_data_paths(cfg)
    set_seed(cfg.get("seed", 42))
    device = resolve_device(cfg.get("device", "auto"))
    print(f"Standalone val evaluation: pipeline={pipeline} device={device}", flush=True)

    model_cfg = cfg.get("model", {})
    if model_cfg:
        cfg["model"] = _resolve_legacy_model_cfg(model_cfg, verbose=True)

    if run_dir is None:
        run_dir = get_local_run_dir(cfg, print_m=True)
    run_dir = Path(run_dir)

    model = build_model_only(cfg)
    val_loader = build_mil_val_loader(cfg, device=device, run_dir=run_dir)

    train_cfg = cfg.get("training", {})
    # Optimizer/loss/scheduler are required by Trainer's constructor but are never used
    # (no training step runs here) — plain defaults are fine.
    optimizer = AdamW(model.parameters(), lr=train_cfg.get("lr", 1e-4))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    wandb_cfg = cfg.get("wandb", {})
    wandb_cfg["wandb_run"] = None
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        run_dir=run_dir,
        train_cfg=train_cfg,
        log_cfg=cfg.get("logs", {}),
        wandb_cfg=wandb_cfg,
        condor_cfg=cfg.get("condor", None),
        device=device,
    )

    print(f"Loading checkpoint from {checkpoint_path} for standalone val evaluation.", flush=True)
    trainer.load_checkpoint(checkpoint_path)

    val_index_dir_name = Path(data_cfg.get("val_index_dir") or data_cfg["index_dir"]).name
    ckpt_stem = Path(checkpoint_path).stem
    output_csv = run_dir / "val_evaluations" / f"{val_index_dir_name}__{ckpt_stem}_predictions.csv"
    print(f"Val date range: {data_cfg.get('val_date_range')}", flush=True)
    print(f"Val index dir: {data_cfg.get('val_index_dir') or data_cfg['index_dir']}", flush=True)
    results = trainer.evaluate_test_set_cached(val_loader, output_csv)
    if results:
        print(f"Standalone val-set results (checkpoint={checkpoint_path}): {results}", flush=True)
    return results


def parse_val_evaluation_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint on the validation set, optionally against a different index_dir."
    )
    parser.add_argument(
        "--run_dir", default=None,
        help="Run directory containing train_settings.yaml. Used to auto-load the config "
             "when --config is omitted, and as the base output directory for results.",
    )
    parser.add_argument("--config", default=None, help="Path to a training config YAML. Overrides --run_dir's train_settings.yaml if both given.")
    parser.add_argument("--checkpoint", required=True, help="Path to a model checkpoint (.pt) to load.")
    parser.add_argument(
        "--index_dir", default=None,
        help="Index directory to evaluate on (must contain total.csv). Overrides data.val_index_dir "
             "(and data.index_dir as fallback) from the config if given.",
    )
    return parser.parse_args()


def evaluate_val_cli():
    """CLI entry point:

    `uv run evaluate_val --run_dir <run_dir> --checkpoint <ckpt.pt> [--index_dir <index_dir>]`, or
    `uv run evaluate_val --config <cfg.yaml> --checkpoint <ckpt.pt> [--index_dir <index_dir>]`.
    """
    args = parse_val_evaluation_args()
    if args.config is None and args.run_dir is None:
        raise ValueError("Either --config or --run_dir must be provided.")

    cfg = None
    run_dir = Path(args.run_dir) if args.run_dir is not None else None
    if args.config is not None:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        print(f"Loading config from {args.config}", flush=True)

    run_standalone_val_evaluation(
        cfg=cfg, checkpoint_path=args.checkpoint, run_dir=run_dir, index_dir=args.index_dir,
    )


def build_mil(cfg: dict, #encoder_ckpt: str | None,
device: str | torch.device, run_dir: Path, build_model: bool = True) -> tuple:
    """ Builds the mil aggregate datasets and model. Returns (model, train_loader, val_loader, train_ds_stats, val_ds_stats).
    """
    data_cfg = cfg["data"]
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    channels = data_cfg.get("channels", None)
    augmentations = train_cfg.get("augmentations", None)

    seed = cfg.get("seed", 42)

    g = torch.Generator()
    g.manual_seed(seed)


    sharp_params = model_cfg.get("sharp_params", None)
    if sharp_params is not None:
        print(f"Using SHARP parameters in MIL model: {sharp_params}")
    train_ds = AggregateARDataset(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        mode="train",
        run_dir = run_dir
        #undersample_negatives=train_cfg.get("undersample_negatives", False),
    )
    val_ds = AggregateARDataset(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        mode = "val",
        run_dir = run_dir
    )
    train_ds_stats = {""
    "num_pos": train_ds.num_pos, "num_neg": train_ds.num_neg, 
    "num_southw": train_ds.num_southw, "num_northw": train_ds.num_northw, 
    "num_total": len(train_ds)}

    use_mil_collate = data_cfg.get("use_mil_collate", True)
    collate = collate_disk_batch if use_mil_collate else None
    print(f"MIL collate_fn: {'collate_disk_batch' if use_mil_collate else 'default (no padding)'}")

    batch_size = train_cfg.get("batch_size", 32) if device.startswith("cuda") else 1
    num_workers = train_cfg.get("num_workers", 4) if device.startswith("cuda") else 0
    print(f"Using batch_size={batch_size} for DataLoader.", flush=True)

    sampler = None
    if cfg.get("training", {}).get("weighted_sampler", False):
        # WeightedRandomSampler needs one weight per sample (length == len(dataset)).
        num_pos, num_neg = train_ds.num_pos, train_ds.num_neg
        num_total = len(train_ds)
        w_pos = num_total / max(num_pos, 1)
        w_neg = num_total / max(num_neg, 1)
        items_df = train_ds._items_df
        if train_ds.task == "Bz_bidir":
            # positive = at least one of the two labels is 1
            is_pos = (items_df["label_neg_bz"] == 1) | (items_df["label_pos_bz"] == 1)
        else:
            is_pos = items_df["label"] == 1
        sample_weights = [w_pos if p else w_neg for p in is_pos]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), generator=g)
        print(f" Using weighted sampler: w_pos={w_pos:.3f} w_neg={w_neg:.3f} "
              f"({num_pos} pos / {num_neg} neg)", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),  # mutually exclusive with sampler
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=True,
    )
    val_ds_stats = {"num_pos": val_ds.num_pos, "num_neg": val_ds.num_neg, 
                 "num_southw": val_ds.num_southw, "num_northw": val_ds.num_northw}
    index_dir_path_str= data_cfg.get("index_dir", "unknown_index_dir")
    index_dir_path = Path(index_dir_path_str)
    index_dir_name = index_dir_path.name
    in_channels = len(channels) if channels else model_cfg.get("in_channels", 1)
    classification_mode = "bidir" if "bidir" in index_dir_name else "standard_binary_classification"
    if build_model:
        model = MIL_MODEL(
            in_channels=in_channels,
            model_cfg=model_cfg,
            classification_mode=classification_mode,
            use_time_delta=train_cfg.get("use_time_delta", False),
            #print_m=True,  # print debug info in the model's forward pass for the first few steps
        )
    else:
        model = None
    return model, train_loader, val_loader, train_ds_stats, val_ds_stats


def build_aggregate_probability(cfg: dict, device: str | torch.device, run_dir: Path) -> tuple:
    """Phase 2c: same data pipeline as MIL, but the encoder+MLP is applied to every
    AR independently and the bag-level logit is the max over per-AR logits
    (equivalent to max-pooling the per-AR probabilities), instead of MIL attention/
    mean/max pooling over instance embeddings before the head.
    """
    _, train_loader, val_loader, train_ds_stats, val_ds_stats = build_mil(
        cfg, device=device, run_dir=run_dir, build_model=False
    )
    model_cfg = cfg.get("model", {})
    data_cfg = cfg["data"]
    channels = data_cfg.get("channels", None)
    in_channels = len(channels) if channels else model_cfg.get("in_channels", 1)
    index_dir_name = Path(data_cfg.get("index_dir", "unknown_index_dir")).name
    model = AggregateProbabilityModel(
        in_channels=in_channels,
        model_cfg=model_cfg,
        classification_mode="bidir" if "bidir" in index_dir_name else "standard_binary_classification",
    )
    return model, train_loader, val_loader, train_ds_stats, val_ds_stats


def build_full_disk(cfg: dict, device: str | torch.device, run_dir: Path) -> tuple:
    """Phase 3: whole-disk pipeline — one downsampled full-disk image per timestamp,
    reusing the aggregate pipeline's global labels but the per_ar single-image model
    AND dataset (FullDiskARDataset(FlareARDataset)), since a full-disk sample is
    already a single image + a single label — no MIL aggregation, no per-AR concept.
    """
    data_cfg = cfg["data"]
    model_cfg = cfg.get("model", {})
    aarp_base = data_cfg["aarp_base"]
    index_dir = data_cfg["index_dir"]
    channels = data_cfg.get("channels", None)
    date_range = data_cfg.get("date_range", ["2010-01-01", "2024-12-31"])
    image_format = data_cfg.get("image_format", None)
    if isinstance(image_format, int):
        transform = no_norm_resize_transform(image_format)
    elif image_format is None or image_format == "original":
        transform = None
    else:
        raise NotImplementedError("Only integer image_format (resize) is currently supported")

    train_cfg = cfg.get("training", {})
    augmentations = train_cfg.get("augmentations", None)
    augment_negatives = train_cfg.get("augment_negatives", False)
    augment_validation = train_cfg.get("augment_validation", False)
    undersample_negatives = train_cfg.get("undersample_negatives", False)
    seed = cfg.get("seed", 42)
    g = torch.Generator()
    g.manual_seed(seed)

    train_ds = FullDiskARDataset(
        index_dir=index_dir,
        aarp_base=aarp_base,
        date_range=tuple(date_range),
        split=data_cfg.get("train_date_range", None),
        channels=channels,
        transform=transform,
        load_images=True,
        zero_out_hmi_noise=data_cfg.get("zero_out_hmi_noise", False),
        channel_normalization=data_cfg.get("channel_normalization", None),
        mode="train",
        augmentations=augmentations,
        augment_negatives=augment_negatives,
        augment_validation=augment_validation,
        undersample_negatives=undersample_negatives,
        seed=seed,
    )
    val_ds = FullDiskARDataset(
        index_dir=index_dir,
        aarp_base=aarp_base,
        date_range=tuple(date_range),
        split=data_cfg.get("val_date_range", None),
        channels=channels,
        transform=transform,
        load_images=True,
        zero_out_hmi_noise=data_cfg.get("zero_out_hmi_noise", False),
        channel_normalization=data_cfg.get("channel_normalization", None),
        mode="val",
        augmentations=augmentations,
        augment_negatives=augment_negatives,
        augment_validation=augment_validation,
    )

    n_pos_train = int(train_ds._item_labels.sum())
    train_ds_stats = {
        "num_pos": n_pos_train, "num_neg": len(train_ds) - n_pos_train,
        "num_southw": None, "num_northw": None, "num_total": len(train_ds),
    }
    n_pos_val = int(val_ds._item_labels.sum())
    val_ds_stats = {
        "num_pos": n_pos_val, "num_neg": len(val_ds) - n_pos_val,
        "num_southw": None, "num_northw": None,
    }

    batch_size = train_cfg.get("batch_size", 32) if device.startswith("cuda") else 1
    num_workers = train_cfg.get("num_workers", 4) if device.startswith("cuda") else 0
    print(f"Using num_workers={num_workers} for DataLoader.", flush=True)

    if train_cfg.get("weighted_sampler", False):
        weights = train_ds.class_weights
        if isinstance(weights, torch.Tensor):
            weights = weights.float().tolist()
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True, generator=g)
        print(f" Using weighted sampler with weights={weights}", flush=True)

        #should add up to num_samples, but WeightedRandomSampler does not require that; it can sample with replacement
        weights_sum = sum(weights)
        print(f" Weighted sampler sum of weights: {weights_sum}, num_samples={len(train_ds)}", flush=True)
    else:
        sampler = None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=True,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        generator=g,
    )

    in_channels = len(channels) if channels else model_cfg.get("in_channels", 1)
    model = PerARFlarePipeline(
        in_channels=in_channels,
        arch=model_cfg.get("arch", "resnet18"),
        pretrained=model_cfg.get("pretrained", False),
        head_hidden=model_cfg.get("head_hidden", 256),
        head_dropout=model_cfg.get("head_dropout", 0.3),
    )
    return model, train_loader, val_loader, train_ds_stats, val_ds_stats


def configure_wandb_run(cfg: dict, wandb_run: Run| None, run_dir: Path)-> tuple[Run| None, bool]:
    # Resolve W&B run: caller-supplied > already active > init if config demands it > None.
    wandb_cfg = cfg.get("wandb", {})
    use_wandb = wandb_cfg.get("save_checkpoints_wandb", False) or wandb_cfg.get(
        "track_batch_metrics_wandb", False
    )
    was_already_initialized = wandb_run is not None or wandb.run is not None
    if wandb_run is not None:
        run = wandb_run
        run.config.update(cfg, allow_val_change=True)
        print("Using W&B run provided by caller.", flush=True)
    elif wandb.run is not None:
        run = wandb.run
        run.config.update(cfg, allow_val_change=True)
        print("Using existing W&B run.", flush=True)
    elif use_wandb:
        run = init_wandb(cfg, run_dir=run_dir, reinit=False)
    else:
        run = None
        print("W&B disabled by config.", flush=True)
    return run, was_already_initialized



def init_wandb(cfg: dict, run_dir: Path, reinit: bool = False):
    """Initialize W&B, falling back to offline mode if auth fails.

    Args:
        config: Configuration dictionary to log
        reinit: If True, initialize a new run even if one exists. If False and a run exists, return the existing run.
    """
    # If wandb is already initialized and reinit=False, return the current run
    if wandb.run is not None and not reinit:
        # Update config for the existing run
        wandb.config.update(cfg, allow_val_change=True)
        return wandb.run

    try:
        wandb.login()
        project = (
            "Single_AR_Flare_prediction" if cfg.get("pipeline") == "per_ar" else None
        )
        group = (
            "fixed_size_images"
            if cfg.get("data", {}).get("image_format", None) is not None
            else "original_size_images"
        )
        config = {key: value for key, value in cfg.items()}
        run = wandb.init(
            project=project,
            notes="first simple test for the flare prediction task",
            mode="online",
            group=group,
            config=config,
            reinit=reinit,
            name=cfg.get("logs", {}).get("run_name", None),
            resume="never",
            dir=run_dir,
        )
        print("W&B initialized in online mode", flush=True)
    except Exception as e:
        print(
            f"W&B login failed: {e}\n"
            f"To fix: run 'uv run wandb login --relogin' and paste your API key from https://wandb.ai/authorize\n"
            f"Continuing with offline mode for now.",
            flush=True,
        )
        run = wandb.init(
            project="Single_AR_Flare_prediction",
            notes="first simple test for the flare prediction task",
            mode="offline",
            config={key: value for key, value in cfg.items()},
            reinit=reinit,
            dir=run_dir,
        )
    return run


def start_training_pipeline(
    cfg: dict,
    run_dir: Path,
    wandb_run: Run| None = None,
    #encoder_ckpt: str | None = None,
):
    normalize_data_paths(cfg)
    set_seed(cfg.get("seed", 42))

    # jeder worker sucht das gleiche Bild heraus?

    device = resolve_device(cfg.get("device", "auto"))
    if device.startswith("cuda"):
        print(
            f"CUDA device count={torch.cuda.device_count()} \n "
            f"current_device={torch.cuda.current_device()} \n "
            f"name={torch.cuda.get_device_name(torch.cuda.current_device())}",
            flush=True,
        )
    else:
        print("CUDA is unavailable; training will run on CPU.", flush=True)

    pipeline = cfg.get("pipeline", "per_ar")
    print(f"Using pipeline={pipeline} \n device={device}", flush=True)

    print("Building datasets and loaders...", flush=True)
    import time as _time
    _t_build = _time.perf_counter()

    train_cfg = cfg["training"]
    log_cfg = cfg.get("logs", {})
    wandb_cfg = cfg.get("wandb", {})
    data_cfg = cfg.get("data", {})
    total_steps = train_cfg.get("total_steps", None)
    check_cfg(cfg)

    # Normalize model config: translate legacy key names to current ones (before building datasets)
    model_cfg = cfg.get("model", {})
    if model_cfg:
        print("Normalizing model config (translating legacy keys)...", flush=True)
        model_cfg = _resolve_legacy_model_cfg(model_cfg, verbose=True)
        cfg["model"] = model_cfg

    # If both train and val date ranges are null, skip training entirely and run test evaluation only.
    train_date_range = data_cfg.get("train_date_range", None)
    val_date_range = data_cfg.get("val_date_range", None)
    if train_date_range is None and val_date_range is None:
        print(f"data.train_date_range and data.val_date_range are both null — skipping training, running test evaluation only.", flush=True)
        import time as _time
        _t_build = _time.perf_counter()
        model = None
        if pipeline == "per_ar":
            model = build_per_ar(cfg, device=device)[0]
        elif pipeline == "mil":
            model = build_mil(cfg, device=device, run_dir=run_dir, build_model=True)[0]
        elif pipeline == "aggregate_probability":
            model = build_aggregate_probability(cfg, device=device, run_dir=run_dir)[0]
        elif pipeline == "full_disk":
            model = build_full_disk(cfg, device=device, run_dir=run_dir)[0]
        else:
            raise ValueError(f"Unknown pipeline '{pipeline}'")
        print(f"Model build took {_time.perf_counter()-_t_build:.1f}s", flush=True)

        # Run test-only evaluation (model already loaded from checkpoint via pretrained)
        data_cfg = cfg.get("data", {})
        if data_cfg.get("test_date_range", None) is None:
            print("No data.test_date_range configured — skipping test-set evaluation.", flush=True)
            return True

        pipeline = cfg.get("pipeline", "per_ar")
        if pipeline == "per_ar":
            test_loader = build_per_ar_test_loader(cfg, device=device)
        elif pipeline in ("mil", "aggregate_probability"):
            test_loader = build_mil_test_loader(cfg, device=device, run_dir=run_dir)
        elif pipeline == "full_disk":
            test_loader = build_full_disk_test_loader(cfg, device=device)
        else:
            raise ValueError(f"Unknown pipeline '{pipeline}'")

        # Create a minimal trainer-like object just to run test evaluation
        use_harp_id_key = pipeline == "per_ar"

        class MinimalTrainer:
            def __init__(self, model, device):
                self.model = model.to(device)
                self.device = torch.device(device)
                self.best_tss = -float("inf")
            def _forward_batch(self, batch):
                # Delegate to a separate eval function (adapted from Trainer._forward_batch)
                if len(batch) == 3:
                    images, labels, meta = batch
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    aux_tensor = None
                    if isinstance(meta, dict):
                        if "aux_vec" in meta:
                            av = meta["aux_vec"]
                            if not isinstance(av, torch.Tensor):
                                av = torch.stack(av)
                            aux_tensor = av.float().to(self.device)
                    logits = self.model(images, aux_tensor)
                elif len(batch) == 5:
                    images, aux, mask, labels, _meta = batch
                    images = images.to(self.device)
                    aux = aux.to(self.device)
                    mask = mask.to(self.device)
                    labels = labels.to(self.device)
                    aux_arg = aux if aux.shape[-1] > 0 else None
                    logits = self.model(images, mask, aux_features=aux_arg)
                else:
                    raise ValueError(f"Unexpected batch length: {len(batch)}")
                return logits, labels
            def _extract_timestamps(self, meta, batch_size):
                if "timestamp" in meta:
                    ts = meta["timestamp"]
                    if isinstance(ts, torch.Tensor):
                        return ts.cpu().tolist()
                    return ts
                return [f"sample_{i}" for i in range(batch_size)]
            def _extract_harp_ids(self, meta, batch_size):
                if not use_harp_id_key or "harp_id" not in meta:
                    return None
                hid = meta["harp_id"]
                if isinstance(hid, torch.Tensor):
                    return [str(h.item()) for h in hid]
                return [str(h) for h in hid]
            @torch.no_grad()
            def predict_test_set(self, test_loader: DataLoader) -> pd.DataFrame:
                self.model.eval()
                records: list[dict] = []
                for batch in tqdm(test_loader, desc="test ", leave=False):
                    logits, labels = self._forward_batch(batch)
                    probs = torch.sigmoid(logits).detach().cpu()
                    labels_cpu = labels.detach().cpu()
                    meta = batch[-1]
                    timestamps = self._extract_timestamps(meta, labels_cpu.shape[0])
                    harp_ids = self._extract_harp_ids(meta, labels_cpu.shape[0])
                    if probs.dim() == 2 and probs.shape[1] == 2:
                        for i, ts in enumerate(timestamps):
                            record = {
                                "timestamp": ts,
                                "prob_southw": float(probs[i, 0]),
                                "prob_northw": float(probs[i, 1]),
                                "label_southw": float(labels_cpu[i, 0]),
                                "label_northw": float(labels_cpu[i, 1]),
                            }
                            if harp_ids is not None:
                                record["harp_id"] = harp_ids[i]
                            records.append(record)
                    else:
                        for i, ts in enumerate(timestamps):
                            record = {
                                "timestamp": ts,
                                "prob": float(probs[i]),
                                "label": float(labels_cpu[i]),
                            }
                            if harp_ids is not None:
                                record["harp_id"] = harp_ids[i]
                            records.append(record)
                return pd.DataFrame.from_records(records)

            def evaluate_test_set_cached(self, test_loader: DataLoader, output_csv: Path):
                return evaluate_test_set_with_cache(
                    self.predict_test_set, test_loader, output_csv, use_harp_id=use_harp_id_key,
                )

        trainer = MinimalTrainer(model, device)
        output_csv = run_dir / "test_set_predictions.csv"
        trainer.evaluate_test_set_cached(test_loader, output_csv)
        return True

    train_ds_stats = None
    val_ds_stats = None
    if pipeline == "per_ar":
        model, train_loader, val_loader = build_per_ar(cfg, #encoder_ckpt,
        device=device)
    elif pipeline == "mil":
        model, train_loader, val_loader, train_ds_stats, val_ds_stats = build_mil(cfg, #encoder_ckpt,
        device=device, run_dir = run_dir)
    elif pipeline == "aggregate_probability":
        model, train_loader, val_loader, train_ds_stats, val_ds_stats = build_aggregate_probability(cfg, device=device, run_dir=run_dir)
    elif pipeline == "full_disk":
        model, train_loader, val_loader, train_ds_stats, val_ds_stats = build_full_disk(cfg, device=device, run_dir=run_dir)
    else:
        raise ValueError(f"Unknown pipeline '{pipeline}'")

    print(f"Dataset build took {_time.perf_counter()-_t_build:.1f}s", flush=True)




    optimizer = AdamW(
        model.parameters(),
        lr=train_cfg.get("lr", 1e-4),
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler = get_scheduler(train_cfg, log_cfg, train_loader, optimizer)
    loss_fn = get_loss(train_cfg, device, #mode=model.classification_mode, 
                       train_ds_stats=train_ds_stats, val_ds_stats=val_ds_stats)
    wandb_cfg = cfg.get("wandb", {})
    wandb_run, was_already_initialized = configure_wandb_run(cfg, wandb_run, run_dir)
    wandb_cfg["wandb_run"] = wandb_run  # pass the resolved run to the trainer via config

    num_workers = train_cfg.get("num_workers", 4) if device.startswith("cuda") else 0
    budget_str = f"total_steps={total_steps}" if total_steps is not None else f"epochs={train_cfg['epochs']}"
    batch_size = train_cfg.get("batch_size", 32) if device.startswith("cuda") else 1
    print(
        f"Starting trainer: {budget_str} batch_size={batch_size} "
        f"num_workers={num_workers} run_dir= {run_dir}",
        flush=True,
    )
    if cfg.get("condor", {}).get("time_limit_seconds", None) is not None:
        print(f"Condor time limit: {cfg['condor']['time_limit_seconds']} seconds", flush=True)
    else:
        print("No Condor time limit configured.", flush=True)

    trainer = Trainer(
        model=model,
        optimizer = optimizer,
        loss_fn=loss_fn,
        run_dir=run_dir,
        train_cfg=train_cfg,
        log_cfg=log_cfg,
        wandb_cfg=wandb_cfg,
        condor_cfg=cfg.get("condor", None),
        device=device,
        scheduler=scheduler,
        print_batch_loss = False,
        print_batch_label_distribution = True,
        use_harp_id_key=(pipeline == "per_ar"),
    )
    trainer.fit(
        train_loader,
        val_loader,
        #print_m=True,  # print training progress and metrics to console
    )

    print("Training complete.", flush=True)
    print(f" saved all files into {run_dir}", flush=True)

    # Only finish wandb if we initialized it (not if it was already initialized by caller)
    if not was_already_initialized:
        wandb.finish()

    # if test_only, model should not be saved, and run is complete
    if cfg.get("test_only", False):
        return True

    # if runtime_limits.local_limits_exceeded(pm.epoch):
    #     print("Local runtime limits reached. Ending program.")
    #     break

    training_complete = trainer._early_stop or (
        trainer.training_step >= total_steps
        if total_steps is not None
        else trainer.epoch == train_cfg["epochs"]
    )
    if training_complete:
        print(f"Training stage complete. Saving final model (epoch {trainer.epoch}).")
        if trainer.save_checkpoints_local:
            trainer.save_model_checkpoint_local(ckpt_mode="latest")
            print(f"Saved last checkpoint to {trainer.checkpoint_dir}", flush=True)
        run_test_evaluation(cfg, trainer, run_dir, device)
        return True
    else:
        return False


def resume_training_pipeline(
    cfg: dict,
    encoder_ckpt: str | None,
    run_dir: str | None = None,
    wandb_run=None,
):
    """Load a checkpoint and resume training from where it left off."""
    if encoder_ckpt is None:
        raise ValueError("encoder_ckpt must be provided to resume training.")

    normalize_data_paths(cfg)
    set_seed(cfg.get("seed", 42))
    device = resolve_device(cfg.get("device", "auto"))
    if device.startswith("cuda"):
        print(
            f"CUDA device count={torch.cuda.device_count()} "
            f"current_device={torch.cuda.current_device()} "
            f"name={torch.cuda.get_device_name(torch.cuda.current_device())}",
            flush=True,
        )
    else:
        print("CUDA is unavailable; training will run on CPU.", flush=True)

    pipeline = cfg.get("pipeline", "per_ar")
    print(f"Resuming pipeline={pipeline} device={device}", flush=True)

    if run_dir is None:
        run_dir = get_local_run_dir(cfg, print_m=True)

    check_cfg(cfg)

    print("Rebuilding datasets and model...", flush=True)
    import time as _time
    _t_build = _time.perf_counter()

    index_dir = cfg["data"]["index_dir"]

    train_ds_stats = None
    val_ds_stats = None
    if pipeline == "per_ar":
        model, train_loader, val_loader = build_per_ar(cfg, device=device)
    elif pipeline == "mil":
        model, train_loader, val_loader, train_ds_stats, val_ds_stats = build_mil(cfg, device=device, run_dir=run_dir)
    elif pipeline == "aggregate_probability":
        model, train_loader, val_loader, train_ds_stats, val_ds_stats = build_aggregate_probability(cfg, device=device, run_dir=run_dir)
    elif pipeline == "full_disk":
        model, train_loader, val_loader, train_ds_stats, val_ds_stats = build_full_disk(cfg, device=device, run_dir=run_dir)
    else:
        raise ValueError(f"Unknown pipeline '{pipeline}'")

    print(f"Dataset build took {_time.perf_counter()-_t_build:.1f}s", flush=True)

    train_cfg = cfg["training"]
    log_cfg = cfg.get("logs", {})
    wandb_cfg = cfg.get("wandb", {})
    total_steps = train_cfg.get("total_steps", None)
    steps_till_validation = log_cfg.get("steps_till_validation", None)

    optimizer = AdamW(
        model.parameters(),
        lr=train_cfg.get("lr", 1e-4),
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler_name = train_cfg.get("scheduler", "cosine_annealing")
    if scheduler_name == "cosine_annealing":
        if total_steps is not None and steps_till_validation is not None:
            t_max = max(1, total_steps // steps_till_validation)
        elif total_steps is not None:
            t_max = max(1, total_steps // len(train_loader) + 1)
        else:
            t_max = train_cfg["epochs"]
        scheduler = CosineAnnealingLR(optimizer, T_max=t_max)
        print(f"Using CosineAnnealingLR scheduler with T_max={t_max}", flush=True)
    else:
        scheduler = None

    loss_fn = get_loss(train_cfg, device, train_ds_stats, val_ds_stats)

    use_wandb = wandb_cfg.get("save_checkpoints_wandb", False) or wandb_cfg.get(
        "track_batch_metrics_wandb", False
    )
    was_already_initialized = wandb_run is not None or wandb.run is not None
    if wandb_run is not None:
        run = wandb_run
        run.config.update(cfg, allow_val_change=True)
        print("Using W&B run provided by caller.", flush=True)
    elif wandb.run is not None:
        run = wandb.run
        run.config.update(cfg, allow_val_change=True)
        print("Using existing W&B run.", flush=True)
    elif use_wandb:
        # Fallback: caller didn't supply a wandb_run — try to resume the saved run.
        saved_id = wandb_cfg.get("id")
        if saved_id:
            try:
                wandb.login()
                run = wandb.init(
                    id=saved_id,
                    resume="must",
                    dir=run_dir,
                    config=cfg,
                    mode="online",
                    project="Single_AR_Flare_prediction" if cfg.get("pipeline") == "per_ar" else None,
                )
                print(f"W&B resumed existing run {saved_id} (fallback path).", flush=True)
            except Exception as e:
                print(f"W&B resume failed ({e}), starting offline run with same id.", flush=True)
                run = wandb.init(id=saved_id, resume="must", mode="offline", dir=run_dir, config=cfg)
        else:
            print("WARNING: resume_training_pipeline could not find a saved W&B run id — starting a fresh run.", flush=True)
            run = init_wandb(cfg, run_dir=run_dir, reinit=False)
    else:
        run = None
        print("W&B disabled by config.", flush=True)
    wandb_cfg["wandb_run"] = run  # pass the resolved run to the trainer via config

    trainer = Trainer(
        model=model,
        optimizer = optimizer,
        loss_fn=loss_fn,
        run_dir=run_dir,
        train_cfg=train_cfg,
        log_cfg=log_cfg,
        wandb_cfg=wandb_cfg,
        condor_cfg=cfg.get("condor", None),
        device=device,
        scheduler=scheduler,
        print_batch_loss = False,
        use_harp_id_key=(pipeline == "per_ar"),
    )

    trainer.load_checkpoint(encoder_ckpt)

    budget_str = f"total_steps={total_steps}" if total_steps is not None else f"epochs={train_cfg['epochs']}"
    print(
        f"Resuming trainer from epoch={trainer.epoch}, step={trainer.training_step}: "
        f"{budget_str}",
        flush=True,
    )

    trainer.fit(
        train_loader,
        val_loader,
        #epochs=train_cfg["epochs"] if train_cfg.get("epochs") is not None else 0,
        #total_steps=total_steps,
        #steps_till_validation=steps_till_validation,
    )

    print("Training session complete.", flush=True)

    if not was_already_initialized:
        wandb.finish()

    if cfg.get("test_only", False):
        return True

    if trainer._time_limit_exceeded:
        return False
    training_complete = trainer._early_stop or (
        trainer.training_step >= total_steps
        if total_steps is not None
        else trainer.epoch == train_cfg["epochs"]
    )
    if training_complete:
        if trainer.save_checkpoints_local:
            trainer.save_model_checkpoint_local(ckpt_mode="latest")
            print(f"Saved last checkpoint to {trainer.checkpoint_dir}", flush=True)
        run_test_evaluation(cfg, trainer, run_dir, device)
        return True
    return False

    


def get_local_run_dir(cfg: dict, print_m: bool = False, create: bool = True) -> Path:
    """Build a local checkpoint directory path based on the base directory and run name."""
    cfg_logs = cfg.get("logs", {})
    # print(f"Config 'logs' section: {cfg_logs}", flush=True)
    base_dir = resolve_path(cfg.get("logs", {}).get("checkpoint_root_dir") or "${BZ_EXPERIMENTS_ROOT}")
    pipeline = cfg.get("pipeline", "per_ar")
    if pipeline == "per_ar":
        pipeline = "single_AR_Flare_prediction"
    elif pipeline == "full_disk":
        pipeline = "full_disk_flare_prediction"
    image_mode = (
        "fixed_size_images"
        if cfg.get("data", {}).get("image_format", None) is not None
        else "original_size_images"
    )
    backbone = cfg.get("model", {}).get("arch", "resnet18")
    run_name = cfg_logs.get("run_name", "default_run")

    if backbone is None:
        backbone = "mlp_only"
        image_mode = "scalars_only"
    run_dir = os.path.join(base_dir, pipeline, image_mode, backbone, run_name)
    if print_m:
        print(f"Local run directory: {run_dir}", flush=True)
    if create:
        os.makedirs(run_dir, exist_ok=True)
    return Path(run_dir)


def get_scheduler(train_cfg: dict, log_cfg: dict, train_loader: DataLoader, optimizer: AdamW)-> _LRScheduler | None:
    scheduler: _LRScheduler | None
    scheduler_name = train_cfg.get("scheduler", "cosine_annealing")
    total_steps = train_cfg.get("total_steps", None)
    steps_till_validation = log_cfg.get("steps_till_validation", None)
    if scheduler_name == "cosine_annealing":
        # T_max = number of scheduler steps = number of validation cycles
        if total_steps is not None and steps_till_validation is not None:
            t_max = max(1, total_steps // steps_till_validation)
        elif total_steps is not None:
            # validate once per full pass; rough estimate of number of passes
            t_max = max(1, total_steps // len(train_loader) + 1)
        else:
            t_max = train_cfg["epochs"]
        scheduler = cast(_LRScheduler, CosineAnnealingLR(optimizer, T_max=t_max))
    else:
        scheduler = None

    return scheduler 

def get_loss(train_cfg: dict, device: str, train_ds_stats: dict, val_ds_stats: dict,
              #mode: str = "standard_binary_classification"
              ) -> torch.nn.Module:

    """Get the loss function for binary classification tasks."""
    alpha = train_cfg.get("focal_alpha", None)
    gamma = train_cfg.get("focal_gamma", None)
    loss_weight_factor = train_cfg.get("loss_weight_factor", None)

    if alpha is not None and gamma is not None:
        loss_fn = FocalLoss(
            alpha=alpha,
            gamma=gamma,
        )
        print(f"Using Focal Loss with alpha={alpha} and gamma={gamma}", flush=True)

    
    elif loss_weight_factor is True:
        # Compute pos_weight from dataset stats (works for both single-label and bidir).
        if train_ds_stats is None:
            raise ValueError(
                "loss_weight_factor=True requires dataset statistics, but train_ds_stats is None "
                "(the current pipeline does not provide them). Supply a numeric loss_weight_factor instead."
            )
        if train_ds_stats["num_southw"] is not None and train_ds_stats["num_northw"] is not None:
            # Bidir: separate weights for south-Bz and north-Bz classes
            num_non_southw = train_ds_stats["num_total"] - train_ds_stats["num_southw"]
            num_non_northw = train_ds_stats["num_total"] - train_ds_stats["num_northw"]
            if train_ds_stats["num_southw"] == 0 or train_ds_stats["num_northw"] == 0:
                raise ValueError(
                    f"Cannot compute pos_weight for bidirectional classification with zero counts: "
                    f"num_southw={train_ds_stats['num_southw']}, "
                    f"num_northw={train_ds_stats['num_northw']}"
                )
            pos_weight = torch.tensor(
                [ num_non_southw / train_ds_stats["num_southw"],
                  num_non_northw / train_ds_stats["num_northw"] ],
                dtype=torch.float32, device=device,
            )
            print(f"Using computed pos_weight southw={pos_weight[0]:.4f} northw={pos_weight[1]:.4f} "
                  f"for BCEWithLogitsLoss (train stats: {train_ds_stats})", flush=True)
        else:
            # Single-label: scalar weight = num_neg / num_pos
            num_pos = max(train_ds_stats["num_pos"], 1)
            pos_weight = torch.tensor(
                train_ds_stats["num_neg"] / num_pos,
                dtype=torch.float32, device=device,
            )
            print(f"Using computed pos_weight={pos_weight.item():.4f} for BCEWithLogitsLoss "
                  f"(num_neg={train_ds_stats['num_neg']}, num_pos={train_ds_stats['num_pos']})", flush=True)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    elif loss_weight_factor is not None and loss_weight_factor is not False and isinstance(loss_weight_factor, float):
        # Numeric hard-coded weight supplied directly in config
        pos_weight = torch.tensor(loss_weight_factor, dtype=torch.float32, device=device)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        print(f"Using BCEWithLogitsLoss with hard-coded pos_weight={loss_weight_factor}", flush=True)

    else:
        # use std loss if not specified
        loss_fn = torch.nn.BCEWithLogitsLoss()
        print("Using standard BCEWithLogitsLoss", flush=True)

    return loss_fn

def _normalize_date_ranges(date_range: list | None) -> list[tuple[str, str]]:
    """Normalize a flat [start, end] pair or a list of such pairs into a list of (start, end) tuples."""
    if date_range is None:
        return []
    if len(date_range) == 2 and all(isinstance(x, str) for x in date_range):
        return [(str(date_range[0]), str(date_range[1]))]
    return [(str(item[0]), str(item[1])) for item in date_range]


def _expand_date_ranges_to_intervals(
    date_range: list | None, years: range = range(2000, 2036)
) -> list[tuple["pd.Timestamp", "pd.Timestamp"]]:
    """Expand (possibly year-wildcarded, e.g. 'xxxx-01-01') ranges into concrete datetime intervals."""
    intervals = []
    for start_s, end_s in _normalize_date_ranges(date_range):
        if "xxxx" in start_s or "xxxx" in end_s:
            for year in years:
                start = pd.to_datetime(start_s.replace("xxxx", str(year)))
                end = pd.to_datetime(end_s.replace("xxxx", str(year)))
                intervals.append((start, end))
        else:
            intervals.append((pd.to_datetime(start_s), pd.to_datetime(end_s)))
    return intervals


def _date_ranges_overlap(a: list | None, b: list | None) -> bool:
    intervals_a = _expand_date_ranges_to_intervals(a)
    intervals_b = _expand_date_ranges_to_intervals(b)
    for start_a, end_a in intervals_a:
        for start_b, end_b in intervals_b:
            if start_a <= end_b and start_b <= end_a:
                return True
    return False


def check_cfg(cfg: dict):

    """ Checks for incompatible config options and raises ValueError if found. """
    train_cfg = cfg["training"]
    data_cfg = cfg.get("data", {})
    loss_weight_factor = train_cfg.get("loss_weight_factor", None)
    print(f"loss_weight_factor={loss_weight_factor}", flush=True)
    undersample_negatives = train_cfg.get("undersample_negatives", False)
    augmentations = train_cfg.get("augmentations", [])
    weighted_sampler = train_cfg.get("weighted_sampler", False)
    if loss_weight_factor not in (None, False) and undersample_negatives:
        raise ValueError(
            "Should not use both undersampling_negatives and loss_weight_factor at the same time. "
            "Choose one or the other."
        )
    if (loss_weight_factor not in (None, False) and undersample_negatives) and weighted_sampler:
        raise ValueError(
            "Should not use both undersample_negatives/loss_weight_factor and loss_weight_factor at the same time. "
            "Choose one or the other."
        )

    date_range = data_cfg.get("date_range", None)
    test_date_range = data_cfg.get("test_date_range", None)
    train_date_range = data_cfg.get("train_date_range", None)
    val_date_range = data_cfg.get("val_date_range", None)

    if date_range is not None and test_date_range is not None and _date_ranges_overlap(date_range, test_date_range):
        raise ValueError(
            f"data.date_range {date_range} and data.test_date_range {test_date_range} overlap. "
            "The held-out test set must be disjoint from the train/val date range."
        )
    if train_date_range is not None and val_date_range is not None and _date_ranges_overlap(train_date_range, val_date_range):
        raise ValueError(
            f"data.train_date_range {train_date_range} and data.val_date_range {val_date_range} overlap."
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(CONFIG_DIR / "flare_per_ar" / "flare_per_ar.yaml"),
        # required=True
    )
    # parser.add_argument(
    #     "--encoder_ckpt",
    #     default=None,
    #     help="Phase 1 checkpoint to warm-start MIL encoder",
    # )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(f"Loading config from {args.config}", flush=True)
    run_dir = get_local_run_dir(
        cfg, print_m=True
    )  # automaticallly gets run_dir based on config settings
    complete = start_training_pipeline(cfg, Path(run_dir)#, args.encoder_ckpt
    )

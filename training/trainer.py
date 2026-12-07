"""Generic training loop for per-AR and MIL flare prediction pipelines."""

from __future__ import annotations

#import time
from pathlib import Path
from typing import Callable, Optional, overload#, TypeVar
import math

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb
import time
import pandas as pd
from .metrics import FlareMetrics, metrics_from_predictions_df
#from surya.utils.log import timing_decorator




def parse_mixed_timestamps(series) -> pd.Series:
    """Parse a Series of timestamp strings that may mix formats into pandas Timestamps.

    Index CSVs (`AggregateARDataset`/`FlareARDataset`'s `total.csv`) store timestamps as
    ISO-ish strings ("2020-01-01 02:00:00"), but the per-sample timestamps written into
    `test_set_predictions.csv` come straight from the H5 file's `timestamp` attr, which for
    at least some datasets is the compact "20200101_0200" format instead — plain
    `pd.to_datetime` silently produces all-NaT for those and breaks any comparison against
    the index CSV's timestamps. This tries the flexible parse first, then retries whatever's
    still unparsed with the compact format.
    """
    series = pd.Series(series).astype(str)
    parsed = pd.to_datetime(series, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    missing = parsed.isna()
    if missing.any():
        retry = pd.to_datetime(series[missing], format="%Y%m%d_%H%M", errors="coerce")
        parsed = parsed.copy()
        parsed[missing] = retry
        missing = parsed.isna()
    if missing.any():
        # Last resort for anything in neither known format — slow but exhaustive.
        retry = pd.to_datetime(series[missing], errors="coerce")
        parsed = parsed.copy()
        parsed[missing] = retry
    return parsed


def _row_keys(df: pd.DataFrame, use_harp_id: bool) -> pd.Series:
    """Per-row identity key for test-set caching/dedup, aligned to *df*'s index.

    Normally just the parsed timestamp. For the per-AR pipeline (`use_harp_id=True`,
    and a "harp_id" column present) the key is `(harp_id, timestamp)` instead — plain
    timestamps collide there because several ARs can be active at the same timestamp,
    which would otherwise let one AR's cached row silently stand in for another's.
    Returns `None` (not `NaN`/`NaT`) at unparseable/missing rows, so `.notna()` works
    uniformly across both key shapes.
    """
    if "timestamp" not in df.columns:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    ts = parse_mixed_timestamps(df["timestamp"])
    if use_harp_id and "harp_id" in df.columns:
        harp = df["harp_id"].astype(str)
        return pd.Series(
            [None if pd.isna(t) else (h, t) for h, t in zip(harp, ts)],
            index=df.index, dtype=object,
        )
    return ts


def _dataset_required_keys(dataset, use_harp_id: bool) -> set:
    """The set of identity keys `dataset` will yield, per its currently configured date range.

    Reads from `dataset._items_df`/`dataset.df` (whichever is present) rather than iterating
    the dataset, so this is cheap — no image loading. Both `AggregateARDataset` and the
    per-AR/full-disk datasets expose a "timestamp" column on at least one of these attributes.
    """
    for attr in ("_items_df", "df"):
        items_df = getattr(dataset, attr, None)
        if items_df is not None and "timestamp" in items_df.columns:
            keys = _row_keys(items_df, use_harp_id)
            return set(keys[keys.notna()])
    raise AttributeError(
        f"Cannot determine required timestamps for dataset of type {type(dataset)}: "
        "no '_items_df'/'df' attribute with a 'timestamp' column."
    )


def _restrict_dataset_to_keys(dataset, keys: set, use_harp_id: bool) -> int:
    """Filter `dataset._items_df`/`dataset.df` in place to only rows whose key is in `keys`.

    `__len__`/`__getitem__` on these datasets index off `_items_df` (falling back to `df`
    if that's the only one present), so this restricts what a DataLoader wrapping `dataset`
    will actually iterate over. Returns the number of rows kept.
    """
    n_kept = 0
    for attr in ("_items_df", "df"):
        sub_df = getattr(dataset, attr, None)
        if sub_df is None or "timestamp" not in sub_df.columns:
            continue
        mask = _row_keys(sub_df, use_harp_id).isin(keys)
        setattr(dataset, attr, sub_df[mask].reset_index(drop=True))
        n_kept = int(mask.sum())
    return n_kept


def evaluate_test_set_with_cache(
    predict_fn: Callable[[DataLoader], pd.DataFrame],
    test_loader: DataLoader,
    output_csv: str | Path,
    use_harp_id: bool = False,
) -> dict[str, float]:
    """Shared caching layer behind `Trainer.evaluate_test_set_cached`.

    `predict_fn` is called with `test_loader` only for the rows missing from `output_csv`
    (the loader's dataset is restricted in place before the call) — never for ones already
    cached. The full required set is always used to recompute aggregate metrics, whether
    that means reusing a cached subset, everything cached, or a freshly merged file.

    `use_harp_id` switches the row identity key from plain `timestamp` to
    `(harp_id, timestamp)` — pass `True` for the per-AR pipeline, where several ARs can
    share a timestamp; leave `False` for full-disk/MIL, where timestamp alone is unique
    (and full-disk's `harp_id` is just an unused placeholder).
    """
    test_ds = test_loader.dataset
    required_keys = _dataset_required_keys(test_ds, use_harp_id)
    output_csv = Path(output_csv)

    existing_df = pd.DataFrame()
    if output_csv.exists():
        existing_df = pd.read_csv(output_csv)
    existing_row_keys = _row_keys(existing_df, use_harp_id)
    existing_keys = set(existing_row_keys[existing_row_keys.notna()])
    n_existing_valid = int(existing_row_keys.notna().sum())

    missing_keys = required_keys - existing_keys
    if missing_keys:
        n_restricted = _restrict_dataset_to_keys(test_ds, missing_keys, use_harp_id)
        print(
            f"[test-cache] {len(required_keys)} timestamps required, "
            f"{len(required_keys) - len(missing_keys)} already cached in {output_csv}, "
            f"computing the remaining {n_restricted}.", flush=True,
        )
        new_df = predict_fn(test_loader)
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        if not combined_df.empty:
            row_keys = _row_keys(combined_df, use_harp_id)
            valid_mask = row_keys.notna()
            sort_ts = parse_mixed_timestamps(combined_df["timestamp"])
            # Only dedup rows with a valid key — pandas' drop_duplicates treats every NaN
            # as equal to every other NaN, so deduping across unparseable timestamps would
            # collapse them all into a single row (this is exactly what corrupted a real
            # predictions file once already).
            deduped_valid_df = (
                combined_df[valid_mask].assign(_key=row_keys[valid_mask], _sort_ts=sort_ts[valid_mask])
                .sort_values("_sort_ts")
                .drop_duplicates(subset="_key", keep="last")
                .drop(columns=["_key", "_sort_ts"])
            )
            unparseable_df = combined_df[~valid_mask]
            if not unparseable_df.empty:
                print(
                    f"Warning: {len(unparseable_df)} rows have a timestamp that could not be "
                    "parsed — keeping them all as-is rather than risk deduplicating them away.",
                    flush=True,
                )
            combined_df = pd.concat([deduped_valid_df, unparseable_df], ignore_index=True)

        # Refuse to ever write back fewer valid rows than were already cached — a shrinking
        # merge means something upstream (e.g. a parsing failure) is about to destroy data.
        n_combined_valid = int(_row_keys(combined_df, use_harp_id).notna().sum()) if not combined_df.empty else 0
        if n_combined_valid < n_existing_valid:
            raise RuntimeError(
                f"Refusing to write {output_csv}: the merged result has only {n_combined_valid} "
                f"rows with a parseable timestamp, fewer than the {n_existing_valid} already "
                "cached there. Not overwriting — this would destroy data."
            )

        output_csv.parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_csv(output_csv, index=False)
        print(f"Saved {len(combined_df)} cached test-set predictions to {output_csv}", flush=True)
    else:
        print(
            f"[test-cache] All {len(required_keys)} required test timestamps already evaluated "
            f"in {output_csv} — reusing cached predictions.", flush=True,
        )
        combined_df = existing_df

    if combined_df.empty:
        print("Warning: test set is empty — skipping test-set results.", flush=True)
        return {}

    combined_keys = _row_keys(combined_df, use_harp_id)
    final_df = combined_df[combined_keys.isin(required_keys)].reset_index(drop=True)
    if final_df.empty:
        print("Warning: no cached predictions match the required timestamps — skipping test-set results.", flush=True)
        return {}

    results = metrics_from_predictions_df(final_df)
    print(f"Test set results ({len(final_df)} timestamps): {results}", flush=True)
    results_csv = output_csv.parent / "test_set_results.csv"
    pd.DataFrame([results]).to_csv(results_csv, index=False)
    print(f"Saved results dict to {results_csv}", flush=True)
    return results


class Trainer:
    """Train and validate a flare prediction model.

    The model is expected to accept (images, *args) and return logits (B,).
    The loss_fn receives (logits, labels).

    Args:
        model:       nn.Module — pipeline (encoder + optional MIL + head)
        optimizer:   torch Optimizer
        loss_fn:     callable(logits, labels) → scalar loss
        device:      torch device string or object
        scheduler:   optional LR scheduler (stepped once per epoch)
        run_dir:     directory to save all the checkpoints & history
        log_every:   print loss every N batches (tdqm)
        log_cfg:      dict of logging config (checkpoint epochs, etc.)
        train_cfg:    dict of training config (epochs, early stopping, etc.)
        wandb_cfg:     dict of wandb config (run, track_batch_metrics_wandb, etc.)
        condor_cfg:     dict of condor config (time_limit_seconds, etc.)

    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        loss_fn: Callable,
        run_dir: str | Path,
        train_cfg: dict,
        log_cfg: dict,
        wandb_cfg: dict,
        condor_cfg: dict| None = None,
        device: str | torch.device = "cuda",
        scheduler: Optional[_LRScheduler] = None,
        log_every: int = 50,
        print_batch_loss: bool = False,
        print_batch_label_distribution: bool = False,
        use_harp_id_key: bool = False,
    ):
        self._job_start_time = time.time()
        self._time_limit_exceeded = False

        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = torch.device(device)
        # True only for the per-AR pipeline: several ARs can share a timestamp, so
        # test-set predictions/caching there are keyed on (harp_id, timestamp) rather
        # than timestamp alone. Full-disk/MIL leave this False (see evaluate_test_set_with_cache).
        self.use_harp_id_key = use_harp_id_key
        self.scheduler = scheduler
        self.sweep_name = log_cfg.get("sweep_name", None)
        self.run_dir = Path(run_dir)
        if self.sweep_name is not None:
            self.run_dir = self.run_dir / self.sweep_name
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        #self.latest_ckpt_path = self.checkpoint_dir / "model_latest.pt"
        self.log_every = log_every
        self.wandb_run = wandb_cfg.get("wandb_run")
        self.best_tss = -float("inf")
        self.best_hss = -float("inf")
        self.best_f1_score = -float("inf")

        self.print_batch_loss = print_batch_loss
        self.checkpoint_epochs = log_cfg.get("checkpoint_epochs",[])
        self.checkpoint_steps = log_cfg.get("checkpoint_steps", None)
        self.log_wandb_checkpoint = log_cfg.get("log_wandb_checkpoint", False)
        self.training_step = 0  # total gradient steps across all epochs/passes
        self.epoch = 0          # epoch number (epoch mode) or full passes through training data (step mode)
        self.log_wandb_batch_metrics = wandb_cfg.get("track_batch_metrics_wandb", False)
        self.track_batch_metrics_local = log_cfg.get("track_batch_metrics_local", False)
        self.print_every_n_steps = log_cfg.get("print_every_n_steps", None) if str(device).startswith("cuda") else 1
        self.load_training_history(log_cfg)

        self.gradient_clipping = train_cfg.get("gradient_clipping", None)
        if self.gradient_clipping is not None:
            print(f"Gradient clipping is enabled with max_norm={self.gradient_clipping}")
        else:
            print("Gradient clipping is disabled")
        self.print_batch_label_distribution = print_batch_label_distribution
        self.early_stopping_patience = train_cfg.get("early_stopping_patience", None)
        self._early_stop = False
        self.save_checkpoints_local = log_cfg.get("save_checkpoints_local", False)
        self.save_attn_weights = log_cfg.get("save_attn_weights", True)
        if self.early_stopping_patience is not None:
            self.no_improvement_counter = 0
            self.best_val_loss = float("inf")

        self.epochs = train_cfg.get("epochs", None)
        self.total_steps = train_cfg.get("total_steps", None)
        self.steps_till_validation = log_cfg.get("steps_till_validation", None)
        # Counts every call to _run_validation; initialized from history length so resumes continue the count.
        self.val_pass_count = len(self.history)

        self.previous_label = None  # track the label of the most recently saved checkpoint for cleanup of "latest" checkpoints
        self.time_limit_seconds = condor_cfg.get("time_limit_seconds", None) if condor_cfg is not None else None
        self.track_batch_metrics_wandb = wandb_cfg.get("track_batch_metrics_wandb", False)
        self.save_checkpoints_wandb = wandb_cfg.get("save_checkpoints_wandb", False)
        if self.wandb_run is not None:
            self.wandb_run.define_metric("train_step")
            self.wandb_run.define_metric("*", step_metric="train_step")


    def _save_and_log_artifact(self, ckpt_path: Path, artifact_name: str):
        """Save checkpoint path to W&B as an artifact if a run is active."""
        if self.wandb_run is None:
            return
        artifact = wandb.Artifact(name=artifact_name, type="model")
        artifact.add_file(str(ckpt_path))
        self.wandb_run.log_artifact(artifact)
    
    def load_training_history(self, log_cfg: dict):
        """Load existing training history from CSV files in run_dir, if present."""
        # Batch-wise history
        self.train_batch_history = []
        if log_cfg.get("track_batch_metrics_local"):
            csv_path = self.run_dir / "train_batch_metrics.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                for _, row in df.iterrows():
                    # CSV columns: step, learning_rate, train_<metric> — strip the prefix
                    train_metrics = {
                        k.removeprefix("train_"): v
                        for k, v in row.items()
                        if k not in ("step", "learning_rate")
                    }
                    self.train_batch_history.append({
                        "step": row["step"],
                        "train": train_metrics,
                        "learning_rate": row["learning_rate"],
                    })
                print(f"Loaded {len(self.train_batch_history)} batch metrics from {csv_path}")

        # Epoch-wise history
        train_metrics_path = self.run_dir / "train_metrics.csv"
        if train_metrics_path.exists():
            df = pd.read_csv(train_metrics_path)
            train_epoch_history = df.to_dict(orient='records')
            print(f"Loaded {len(train_epoch_history)} epoch metrics from {train_metrics_path}")
        else:
            train_epoch_history = []

        val_metrics_path = self.run_dir / "val_metrics.csv"
        if val_metrics_path.exists():
            df = pd.read_csv(val_metrics_path)
            val_epoch_history = df.to_dict(orient='records')
            print(f"Loaded {len(val_epoch_history)} validation metrics from {val_metrics_path}")
        else:
            val_epoch_history = []

        total_history = []
        for train_record, val_record in zip(train_epoch_history, val_epoch_history):
            epoch = train_record["epoch"]
            step = train_record["step"]
            assert val_record["epoch"] == epoch and val_record["step"] == step, (
                f"Mismatch in epoch/step between train and val records: {train_record} vs {val_record}"
            )
            # CSV columns carry train_/val_ prefixes — strip them so the in-memory
            # structure always uses bare metric names (loss, tss, …) under train/val keys.
            train_metrics = {
                k.removeprefix("train_"): v
                for k, v in train_record.items()
                if k not in ("epoch", "step", "learning_rate")
            }
            val_metrics = {
                k.removeprefix("val_"): v
                for k, v in val_record.items()
                if k not in ("epoch", "step")
            }
            total_history.append({
                "epoch": epoch,
                "step": step,
                "train": train_metrics,
                "val": val_metrics,
                "learning_rate": train_record.get("learning_rate"),
            })

        self.history = total_history
        if self.history:
            print(f"Loaded {len(self.history)} total training history records (epoch wise) from {self.run_dir}")
        else:
            print(f"No existing training history found in {self.run_dir}. Starting fresh.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @overload
    def _to_device(self, x: torch.Tensor) -> torch.Tensor: ...
    
    @overload
    def _to_device(self, x: list) -> list: ...
    
    @overload
    def _to_device(self, x: tuple) -> tuple: ...
    
    @overload
    def _to_device(self, x: None) -> None: ...

    def _to_device(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(self.device)
        if isinstance(x, (list, tuple)):
            return type(x)(self._to_device(i) for i in x)
        return x

    def _compute_per_class_losses(self, logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, float, float]:
        """For bidir mode (logits/labels shape [B, 2]), compute separate losses for each class.
        Returns (loss_neg, loss_pos, loss_combined).
        For non-bidir mode, returns (NaN, NaN, combined_loss).
        """
        if logits.dim() == 2 and logits.shape[1] == 2:
            # pos_weight on the loss_fn may have shape [2] — can't broadcast against a [B] slice.
            # Extract per-class scalar weights and call F.binary_cross_entropy_with_logits directly.
            pw = getattr(self.loss_fn, "pos_weight", None)
            pw_neg = pw[0] if (pw is not None and pw.shape[0] >= 1) else None
            pw_pos = pw[1] if (pw is not None and pw.shape[0] >= 2) else None
            loss_neg = torch.nn.functional.binary_cross_entropy_with_logits(
                logits[:, 0], labels[:, 0], pos_weight=pw_neg
            ).item()
            loss_pos = torch.nn.functional.binary_cross_entropy_with_logits(
                logits[:, 1], labels[:, 1], pos_weight=pw_pos
            ).item()
            loss_combined = self.loss_fn(logits, labels).item()
            return loss_neg, loss_pos, loss_combined
        else:
            loss = self.loss_fn(logits, labels).item()
            return float('nan'), float('nan'), loss

    #@timing_decorator
    def _forward_batch(self, batch, num_step: Optional[int] = None, print_m: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Unpack batch, move to device, call model, return (logits, labels)."""
        #print_m throws error?
        # Per-AR batch: (images, labels, meta)
        # MIL batch:    (images, mask, labels, meta) — see collate_disk_batch
        if len(batch) == 3: 
            images, labels, meta = batch
            images = self._to_device(images)
            labels = self._to_device(labels)

            aux_tensor = None
            if isinstance(meta, dict):
                if "aux_vec" in meta:
                    # Pre-computed by ARDataset: spatial features (filtered by flags) + SHARP params.
                    # DataLoader collation stacks (aux_dim,) tensors into (B, aux_dim).
                    av = meta["aux_vec"]
                    if not isinstance(av, torch.Tensor):
                        av = torch.stack(av)
                    aux_tensor = av.float().to(self.device)
                else:
                    # Legacy fallback: assemble from individual meta fields.
                    aux_cols = []
                    if "x_dim" in meta and "y_dim" in meta:
                        aux_cols.append(torch.as_tensor(meta["x_dim"], dtype=torch.float32))
                        aux_cols.append(torch.as_tensor(meta["y_dim"], dtype=torch.float32))
                    if "center_x" in meta and "center_y" in meta:
                        aux_cols.append(torch.as_tensor(meta["center_x"], dtype=torch.float32))
                        aux_cols.append(torch.as_tensor(meta["center_y"], dtype=torch.float32))
                    if "sharp_tensor" in meta:
                        sharp = meta["sharp_tensor"]  # (B, N_sharp) after DataLoader collation
                        if not isinstance(sharp, torch.Tensor):
                            sharp = torch.stack(sharp)
                        aux_cols.append(sharp.float())
                    if aux_cols:
                        # scalar cols are (B,); sharp block is (B, N) — unsqueeze scalars before cat
                        aux_tensor = torch.cat(
                            [c.unsqueeze(1) if c.dim() == 1 else c for c in aux_cols], dim=1
                        ).to(self.device)

            logits = self.model(images, aux_tensor, 
                                #print_m=print_m
                                )  # print debug info for first few steps
        elif len(batch) == 5:
            images, aux, mask, labels, _meta = batch
            if print_m:
                print("Batch has 5 elements, MIL format (images, aux, mask, labels, meta):")
                print(f"aux shape: {aux.shape}, mask shape: {mask.shape} [B, N_max] bool")
                print(f"labels shape: {labels.shape}, values: {labels} [B,]")
            if self.print_batch_label_distribution:
                print(f"\nBatch (size={len(labels)}, num_pos_labels={int(labels.sum())})")
            images = self._to_device(images)
            aux    = self._to_device(aux)
            mask   = self._to_device(mask)
            labels = self._to_device(labels)
            aux_arg = aux if aux.shape[-1] > 0 else None
            logits = self.model(images, mask, aux_features=aux_arg, print_m=print_m)
        else:
            raise ValueError(f"Unexpected batch length: {len(batch)}")
        return logits, labels

    # ------------------------------------------------------------------
    # Train / validate one epoch
    # ------------------------------------------------------------------

    #@timing_decorator
    def train_epoch(self, loader: DataLoader, print_m: bool = False) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_loss_neg = 0.0
        total_loss_pos = 0.0
        epoch_metrics = FlareMetrics()
        batch_metrics = FlareMetrics()
        num_pos_labels_seen = 0
        num_neg_labels_seen = 0
        _t_load_total = 0.0
        _t_compute_total = 0.0
        _t_batch_start = time.perf_counter()
        for step, batch in enumerate(tqdm(loader, desc="train", leave=False)):
            _t_load_total += time.perf_counter() - _t_batch_start  # dataloader wait

            # per-AR: (images, labels, meta); MIL: (images, aux, mask, labels, meta)
            images, labels, meta = batch if len(batch) == 3 else (batch[0], batch[3], batch[4])
            #harp_ids = meta["harp_id"]
            num_pos_labels_seen += int(labels.sum().item())
            num_neg_labels_seen += int((labels == 0).sum().item())

            if self.print_batch_label_distribution:
                print(f"\nBatch {step:>4d}  (size={len(labels)}, num_pos_labels={int(labels.sum())})")

            _t_compute_start = time.perf_counter()
            logits, labels = self._forward_batch(batch, num_step=step)

            loss = self.loss_fn(logits, labels)
            loss_neg, loss_pos, _ = self._compute_per_class_losses(logits, labels)
            if self.print_batch_loss:
                print(f" batch loss for batch {step+1}={loss.item():.4f} \n", end="")

            self.optimizer.zero_grad()
            loss.backward()
            # compute gradient norm manually (torch.nn.utils.get_total_norm was removed)
            total_norm_sq = 0.0
            for p in self.model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm_sq += float(param_norm.item()) ** 2
            grad_norm_before = total_norm_sq ** 0.5
            if grad_norm_before >1000.0:
                #[B, C, H, W]
                print(f"Warning: large gradient norm {grad_norm_before:.2f} at step {step+1}")
            if self.gradient_clipping:
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.gradient_clipping)

            self.optimizer.step()
            _t_compute_total += time.perf_counter() - _t_compute_start

            total_loss += loss.item()
            if not math.isnan(loss_neg):
                total_loss_neg += loss_neg
            if not math.isnan(loss_pos):
                total_loss_pos += loss_pos
            epoch_metrics.accumulate(logits, labels)
            if self.training_step ==0:
                print(f" First training batch completed. Loss={loss.item():.4f}, grad_norm={grad_norm_before:.4f}")
            self.training_step += 1

            if (step + 1) % self.log_every == 0:
                n = step + 1
                tqdm.write(
                    f"  step {n}: loss={loss.item():.4f} | "
                    f"load={1000*_t_load_total/n:.1f}ms  "
                    f"compute={1000*_t_compute_total/n:.1f}ms  "
                    f"(avg/batch)"
                )
                if self.print_batch_label_distribution:
                    print(f" Current label distribution for seen labels: pos {num_pos_labels_seen} neg {num_neg_labels_seen}")
            _t_batch_start = time.perf_counter()  # reset for next batch fetch
            if (self.log_wandb_batch_metrics and self.wandb_run is not None) or self.track_batch_metrics_local:
                batch_metrics.reset()
                batch_metrics.accumulate(logits, labels)
                batch_metrics_dict = batch_metrics.compute()
                if self.wandb_run is not None and self.log_wandb_batch_metrics:
                    log_dict = {f"train_batch_{k}": v for k, v in batch_metrics_dict.items()}
                    log_dict["learning_rate"] = self.optimizer.param_groups[0]['lr']
                    log_dict["train_loss"] = loss.item()
                    if not math.isnan(loss_neg):
                        log_dict["train_loss_neg"] = loss_neg
                        log_dict["train_loss_pos"] = loss_pos
                    log_dict["original_grad_norm"] = grad_norm_before
                    log_dict["train_step"] = self.training_step
                    self.wandb_run.log(log_dict)
                if self.track_batch_metrics_local:
                    train_dict = {**batch_metrics_dict, "loss": loss.item()}
                    if not math.isnan(loss_neg):
                        train_dict["loss_neg"] = loss_neg
                        train_dict["loss_pos"] = loss_pos
                    self.train_batch_history.append({
                        "step": step,
                        "train": train_dict,
                        "learning_rate": self.optimizer.param_groups[0]['lr'],
                    })
            #pre_batch_load_time = time.time()

        if self.track_batch_metrics_local:
            self.save_history_to_csv(mode="batch_wise")
            #track batch metrics locally

        n_steps = len(loader)
        if n_steps > 0:
            print(
                f"[Trainer timing epoch {self.epoch}] "
                f"load={1000*_t_load_total/n_steps:.1f}ms  "
                f"compute={1000*_t_compute_total/n_steps:.1f}ms  "
                f"(avg/batch over {n_steps} batches)",
                flush=True,
            )

        results = epoch_metrics.compute()
        results["loss"] = total_loss / len(loader)
        n_steps = len(loader)
        if not math.isnan(total_loss_neg) and n_steps > 0:
            results["loss_neg"] = total_loss_neg / n_steps
            results["loss_pos"] = total_loss_pos / n_steps

        return results

    #@timing_decorator
    @torch.no_grad()
    def val_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_loss_neg = 0.0
        total_loss_pos = 0.0
        epoch_metrics = FlareMetrics()

        for batch in tqdm(loader, desc="val  ", leave=False):
            logits, labels = self._forward_batch(batch)
            loss = self.loss_fn(logits, labels)
            loss_neg, loss_pos, _ = self._compute_per_class_losses(logits, labels)
            total_loss += loss.item()
            if not math.isnan(loss_neg):
                total_loss_neg += loss_neg
            if not math.isnan(loss_pos):
                total_loss_pos += loss_pos
            epoch_metrics.accumulate(logits, labels)

        if not epoch_metrics._logits:
            print("Warning: validation set is empty — returning NaN metrics.", flush=True)
            nan = float("nan")
            return {k: nan for k in ["tss", "hss", "tpr", "tnr", "precision", "f1", "accuracy", "avg_precision", "loss"]}

        results = epoch_metrics.compute()
        results["loss"] = total_loss / len(loader)
        n_steps = len(loader)
        if not math.isnan(total_loss_neg) and n_steps > 0:
            results["loss_neg"] = total_loss_neg / n_steps
            results["loss_pos"] = total_loss_pos / n_steps
        return results

    @staticmethod
    def _extract_timestamps(meta, batch_size: int) -> list[str]:
        """Pull per-sample timestamps out of a batch's meta, regardless of collation shape.

        Per-AR batches collate meta into a dict of batched values; MIL batches (via
        collate_disk_batch) leave meta as a list of per-sample dicts.
        """
        if isinstance(meta, list):
            return [str(m.get("timestamp", "")) for m in meta]
        if isinstance(meta, dict) and "timestamp" in meta:
            ts = meta["timestamp"]
            if isinstance(ts, torch.Tensor):
                return [str(t.item()) for t in ts]
            return [str(t) for t in ts]
        return [""] * batch_size

    @staticmethod
    def _extract_harp_ids(meta, batch_size: int) -> Optional[list[str]]:
        """Pull per-sample harp_id out of a batch's meta, if present; else None.

        Only the per-AR pipeline's meta carries a meaningful "harp_id" (see
        `FlareARDataset.__getitem__`) — full-disk fills a placeholder that callers
        should not treat as a real identity key.
        """
        if isinstance(meta, list):
            if meta and "harp_id" in meta[0]:
                return [str(m.get("harp_id", "")) for m in meta]
            return None
        if isinstance(meta, dict) and "harp_id" in meta:
            hid = meta["harp_id"]
            if isinstance(hid, torch.Tensor):
                return [str(h.item()) for h in hid]
            return [str(h) for h in hid]
        return None

    @torch.no_grad()
    def predict_test_set(self, test_loader: DataLoader) -> pd.DataFrame:
        """Run the model once over `test_loader`, returning one row per sample.

        Columns are ``timestamp``/``prob``/``label``, or (bidir mode)
        ``timestamp``/``prob_southw``/``prob_northw``/``label_southw``/``label_northw``.
        When `self.use_harp_id_key` is set (per-AR pipeline) and meta carries a
        "harp_id", an extra ``harp_id`` column is included, since timestamp alone does
        not uniquely identify a sample there (several ARs can share a timestamp).
        Pure prediction — no metrics, no saving. Used directly by `evaluate_test_set`,
        and as the "recompute the missing timestamps" step of `evaluate_test_set_cached`.
        """
        self.model.eval()
        records: list[dict] = []
        n_batches = len(test_loader)

        for batch_idx, batch in enumerate(tqdm(test_loader, desc="test ", leave=False)):
            logits, labels = self._forward_batch(batch)

            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == n_batches:
                print(f"[test] batch {batch_idx + 1}/{n_batches} processed", flush=True)

            probs = torch.sigmoid(logits).detach().cpu()
            labels_cpu = labels.detach().cpu()
            meta = batch[-1]
            timestamps = self._extract_timestamps(meta, labels_cpu.shape[0])
            harp_ids = self._extract_harp_ids(meta, labels_cpu.shape[0]) if self.use_harp_id_key else None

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

    def evaluate_test_set(self, test_loader: DataLoader, output_csv: Path) -> dict[str, float]:
        """Run the model over the full held-out test set.

        Saves one row per sample (timestamp, predicted probability, label) to
        *output_csv* and returns the aggregate metrics (same keys as val_epoch).
        """
        records_df = self.predict_test_set(test_loader)

        if records_df.empty:
            print("Warning: test set is empty — skipping test-set results.", flush=True)
            return {}

        results = metrics_from_predictions_df(records_df)

        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        records_df.to_csv(output_csv, index=False)
        print(f"Saved {len(records_df)} test-set predictions to {output_csv}", flush=True)
        print(f"Test set results: {results}", flush=True)
        print(f"Saving results dict  to {output_csv.parent / 'results.csv'}", flush=True)
        pd.DataFrame([results]).to_csv(output_csv.parent / "results.csv", index=False)

        return results

    def evaluate_test_set_cached(self, test_loader: DataLoader, output_csv: Path) -> dict[str, float]:
        """Like `evaluate_test_set`, but reuses any predictions already saved at *output_csv*.

        Compares the timestamps required by `test_loader.dataset` (given the currently
        configured `data.test_date_range`) against the timestamps already present in
        *output_csv*:
          - if every required timestamp is already there (exact match, or the requirement
            is a subset of what's cached), no forward pass runs at all — the aggregate
            metrics are simply recomputed from the relevant cached rows.
          - otherwise only the missing timestamps are predicted (the dataset is restricted
            in place before the forward pass), merged into *output_csv*, and metrics are
            recomputed over the full required set.
        """
        return evaluate_test_set_with_cache(
            self.predict_test_set, test_loader, output_csv, use_harp_id=self.use_harp_id_key,
        )

    # ------------------------------------------------------------------
    # Attention-weight extraction (mirrors evaluation/extract_attention.py)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _save_attention_weights(self, loader: DataLoader, name: str) -> None:
        """Forward the *whole* dataset behind `loader` through the model's attention-producing
        path and save one entry per timestamp to ``<run_dir>/attention/{name}_attention.pt``.

        Uses a fresh batch_size=1 DataLoader over ``loader.dataset`` (rather than
        `loader` itself, whose batch size may be >1) so bag order (sharp_nums)
        unambiguously matches the saved attention tensors — same rationale as
        evaluation/extract_attention.py, whose selection logic this intentionally
        skips: every timestamp is saved, unfiltered.
        """
        aggregation_method = getattr(self.model, "aggregation_method", None)
        if aggregation_method not in ("abmil_attention", "CLS"):
            print(
                f"[attn] aggregation_method={aggregation_method!r} produces no per-AR "
                f"attention signal — skipping {name}-attention save.", flush=True,
            )
            return
        if not hasattr(self.model, "forward_with_attention"):
            print(f"[attn] model has no forward_with_attention — skipping {name}-attention save.", flush=True)
            return

        from dataloader.aggregate_dataset import collate_disk_batch

        attn_loader = DataLoader(
            loader.dataset, batch_size=1, shuffle=False, num_workers=0,
            collate_fn=collate_disk_batch,
        )

        was_training = self.model.training
        self.model.eval()
        results: dict[str, dict] = {}
        n = len(attn_loader)
        print(f"[attn] Extracting attention for {n} {name} timestamps", flush=True)
        for i, batch in enumerate(attn_loader):
            images, aux, mask, labels, metas = batch
            meta = metas[0]
            timestamp = meta["timestamp"]
            sharp_nums = meta["sharp_nums"]
            n_ars = meta["n_ars"]

            images = images.to(self.device)
            mask = mask.to(self.device)
            aux_arg = aux.to(self.device) if aux.shape[-1] > 0 else None

            logits, info = self.model.forward_with_attention(images, mask, aux_features=aux_arg)

            abmil_weights = None
            abmil_weights_delta = None
            self_attn_cls_qk = None
            if info.get("abmil_weights") is not None:
                abmil_weights = info["abmil_weights"][0, :n_ars].cpu().numpy()
                if meta.get("time_delta"):
                    # batch_size=1 → delta slots start at n_ars (== N_max); zero where no t-2h AR
                    abmil_weights_delta = info["abmil_weights"][0, n_ars:2 * n_ars].cpu().numpy()
            if info.get("self_attn_qk") is not None:
                per_layer = []
                for qk in info["self_attn_qk"]:
                    cls_row = qk[0, :, 0, 1:1 + n_ars]  # (H, N)
                    per_layer.append(cls_row.cpu().numpy())
                self_attn_cls_qk = np.stack(per_layer, axis=0)  # (num_layers, H, N)

            results[timestamp] = {
                "sharp_nums": list(sharp_nums),
                "label": labels[0].cpu().numpy().tolist(),
                "logit": logits[0].detach().cpu().numpy().tolist(),
                "aggregation_method": aggregation_method,
                "abmil_weights": abmil_weights,
                "abmil_weights_delta": abmil_weights_delta,
                "self_attn_cls_qk": self_attn_cls_qk,
            }

            if (i + 1) % 5 == 0 or (i + 1) == n:
                print(f"[attn]  {i + 1}/{n} timestamps processed", flush=True)

        out_dir = self.run_dir / "attention"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{name}_attention.pt"
        torch.save(results, out_path)
        print(f"[attn] Saved attention for {len(results)} timestamps to {out_path}", flush=True)
        if was_training:
            self.model.train()

    def save_test_attention_weights(self, test_loader: DataLoader) -> None:
        """Save attention weights for the held-out test set, mirroring the validation-set save.

        No-ops (with a log line) if `save_attn_weights` is disabled in log_cfg.
        """
        if not self.save_attn_weights:
            print("[attn] save_attn_weights is disabled — skipping test-attention save.", flush=True)
            return
        self._save_attention_weights(test_loader, name="test")

    # ------------------------------------------------------------------
    # Shared post-validation logic
    # ------------------------------------------------------------------

    def _run_validation(
        self,
        train_stats: dict,
        val_loader: DataLoader,
        t0: float,
        progress_str: str,
        log_step: int,
        is_final_pass: bool = False,
    ) -> dict:
        """Run val_epoch, log metrics, save checkpoints. Shared by epoch and step modes."""
        val_stats = self.val_epoch(val_loader)
        elapsed = time.time() - t0

        print(
            f"{progress_str}  "
            f"train loss={train_stats['loss']:.4f} TSS={train_stats['tss']:.3f}  |  "
            f"val   loss={val_stats['loss']:.4f} TSS={val_stats['tss']:.3f} "
            f"({elapsed:.1f}s)"
        )

        learning_rate = self.optimizer.param_groups[0]['lr']
        record = {
            "epoch": self.epoch,
            "step": self.training_step,
            "train": train_stats,
            "val": val_stats,
            "learning_rate": learning_rate,
        }
        self.history.append(record)

        if self.wandb_run is not None and not self.log_wandb_batch_metrics:
            self.wandb_run.log(
                {"train_" + k: v for k, v in train_stats.items()}
                | {"val_" + k: v for k, v in val_stats.items()}
                | {"learning_rate": learning_rate}
                | {"train_loss": train_stats['loss']}
                | {"train_step": log_step},
            )
        if self.wandb_run is not None and self.log_wandb_batch_metrics:
            self.wandb_run.log(
                {"val_" + k: v for k, v in val_stats.items()}
                | {"learning_rate": learning_rate}
                | {"train_step": self.training_step},
            )

        self.val_pass_count += 1
        self.save_history_to_csv()
        if self.save_checkpoints_local:
            self.save_model_checkpoint_local(ckpt_mode="latest")

        # In step-based mode each validation pass is an "epoch" for checkpoint_epochs purposes.
        epoch_substitute = self.val_pass_count if self.total_steps is not None else self.epoch
        if epoch_substitute in self.checkpoint_epochs:
            if self.save_checkpoints_local:
                self.save_model_checkpoint_local(ckpt_mode="regular")
            if self.log_wandb_checkpoint and self.wandb_run is not None:
                wandb_epoch_ckpt_path = self.checkpoint_dir / f"model_epoch_{self.epoch:03d}.pt"
                self._save_and_log_artifact(
                    wandb_epoch_ckpt_path,
                    artifact_name=f"flare_ar_model_epoch_{self.epoch}",
                )

        if val_stats["tss"] > self.best_tss:
            self.best_tss = val_stats["tss"]
            ckpt_path = self.checkpoint_dir / "model_best.pt"
            if self.save_checkpoints_local:
                self.save_model_checkpoint_local(val_tss=val_stats["tss"], val_stats=val_stats, ckpt_mode="best")
            if self.wandb_run is not None:
                self.wandb_run.summary["best_val_tss"] = self.best_tss
                self.wandb_run.summary["best_val_hss"] = val_stats.get("hss", float('nan'))
                self.wandb_run.summary["best_val_f1_score"] = val_stats.get("f1", float('nan'))
                if self.log_wandb_checkpoint:
                    self._save_and_log_artifact(
                        ckpt_path,
                        artifact_name=f"flare_ar_model_best_epoch_{self.epoch}",
                    )

        if self.early_stopping_patience is not None:
            val_loss = val_stats["loss"]
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.no_improvement_counter = 0
            else:
                self.no_improvement_counter += 1
                print(
                    f"  Early stopping: no improvement for {self.no_improvement_counter}/"
                    f"{self.early_stopping_patience} validations "
                    f"(best val loss={self.best_val_loss:.4f}, current={val_loss:.4f})"
                )
                if self.no_improvement_counter >= self.early_stopping_patience:
                    print(
                        f"Early stopping triggered after {self.no_improvement_counter} "
                        f"validations without improvement."
                    )
                    self._early_stop = True

        if self.time_limit_seconds is not None:
            elapsed = time.time() - self._job_start_time
            if elapsed >= self.time_limit_seconds:
                print(
                    f"Time limit of {self.time_limit_seconds}s reached ({elapsed:.0f}s elapsed). "
                    f"Checkpoint saved; job will be resubmitted.",
                    flush=True,
                ) 
                self._time_limit_exceeded = True

        # The "last" validation pass is either the one dictated by the epoch/step
        # budget, or an earlier one if early stopping just fired — but never one cut
        # short by the condor time limit, since training resumes (with more validation
        # passes to come) in the next job segment.
        if self.save_attn_weights and (is_final_pass or self._early_stop) and not self._time_limit_exceeded:
            self._save_attention_weights(val_loader, name="val")

        return val_stats


    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        print_m: bool = False,
    ):
        """Train the model.

        Args:
            train_loader: DataLoader for training data
            val_loader:   DataLoader for validation data
            print_m:      Whether to print debug info from the model's forward pass for the first few steps. This can be set to True for the first call to fit() and then False for
        """
        if self.total_steps is not None:
            self._fit_step_based(train_loader, val_loader, print_m=print_m)
        else:
            self._fit_epoch_based(train_loader, val_loader, print_m=print_m)

    def _fit_epoch_based(self, train_loader: DataLoader, val_loader: DataLoader, print_m: bool = False):
        """Original epoch-based training loop."""
        assert self.epochs is not None
        for epoch in range(1, self.epochs + 1):
            self.epoch = epoch
            t0 = time.time()
            train_stats = self.train_epoch(train_loader)

            log_step = epoch if not self.log_wandb_batch_metrics else self.training_step
            self._run_validation(
                train_stats, val_loader, t0,
                progress_str=f"Epoch {epoch:03d}/{self.epochs}",
                log_step=log_step,
                is_final_pass=(epoch == self.epochs),
            )

            if self.scheduler is not None:
                self.scheduler.step()

            if self._early_stop or self._time_limit_exceeded:
                break

    def _fit_step_based(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        print_m: bool = False,
    ):
        """Step-based training loop.

        The train loader iterator is only reset when exhausted (end of a full pass).
        Validation never resets the iterator, so every sample is seen at least once
        before any sample is repeated.

        self.epoch counts complete passes through the training data.

        in train/val_metrics.csv the "epoch" is defined as the number of full passes through the training data, 
        as the number of validation passes is the number of rows
        """
        assert self.total_steps is not None
        assert self.steps_till_validation is not None
        self.num_pos_labels_seen = 0
        self.num_neg_labels_seen = 0
        # self.epoch is preserved from __init__ / load_checkpoint — do not reset here.
        self.full_training_set_passes = 0

        loader_iter = iter(train_loader)

        # Accumulators for one full pass (used when steps_till_validation is None)
        pass_metrics = FlareMetrics()
        pass_loss = 0.0
        pass_loss_neg = 0.0
        pass_loss_pos = 0.0
        steps_in_pass = 0

        # Accumulators since the last validation (used when steps_till_validation is set)
        interval_metrics = FlareMetrics()
        interval_loss = 0.0
        interval_loss_neg = 0.0
        interval_loss_pos = 0.0
        steps_in_interval = 0

        batch_metrics = FlareMetrics()  # reused each step for batch-level W&B/CSV logging

        t0 = time.time()

        print(
            f"Step-based training: total_steps={self.total_steps}, "
            f"steps_till_validation={self.steps_till_validation}",
            flush=True,
        )

        self.model.train()
        _t_load_total = 0.0
        _t_compute_total = 0.0
        _t_batch_start = time.perf_counter()

        while self.training_step < self.total_steps:
            # Fetch next batch — reset the iterator ONLY when the current pass is exhausted.
            try:
                batch = next(loader_iter)
                images, labels, meta = batch if len(batch) == 3 else (batch[0], batch[3], batch[4])
                self.num_pos_labels_seen += int(labels.sum().item())
                self.num_neg_labels_seen += int((labels == 0).sum().item())
                _t_load_total += time.perf_counter() - _t_batch_start
                #print(f" batch label distribution: {batch[1].sum().item()} positive labels out of {len(batch[1])} samples")

            except StopIteration:
                self.epoch += 1


                if self.steps_till_validation is None and steps_in_pass > 0:
                    # No step-based validation configured: validate once per full pass
                    train_stats = pass_metrics.compute()
                    train_stats["loss"] = pass_loss / steps_in_pass
                    if not math.isnan(pass_loss_neg):
                        train_stats["loss_neg"] = pass_loss_neg / steps_in_pass
                        train_stats["loss_pos"] = pass_loss_pos / steps_in_pass
                    self._run_validation(
                        train_stats, val_loader, t0,
                        progress_str=(
                            f"Pass {self.epoch} "
                            f"(step {self.training_step}/{self.total_steps})"
                        ),
                        log_step=self.training_step,
                        is_final_pass=(self.training_step >= self.total_steps),
                    )
                    if self.scheduler is not None:
                        self.scheduler.step()
                    if self.track_batch_metrics_local:
                        self.save_history_to_csv(mode="batch_wise")
                    t0 = time.time()

                if self._early_stop or self._time_limit_exceeded:
                    break

                # Reset for the next pass — the ONLY place the loader is restarted
                loader_iter = iter(train_loader)
                self.full_training_set_passes += 1
                print(f"  → completed full training set pass {self.full_training_set_passes}")
                pass_metrics = FlareMetrics()
                pass_loss = 0.0
                pass_loss_neg = 0.0
                pass_loss_pos = 0.0
                steps_in_pass = 0
                self.model.train()

                if self.training_step >= self.total_steps:
                    break

                batch = next(loader_iter)

            # --- One gradient step ---
            _t_compute_start = time.perf_counter()
            logits, labels = self._forward_batch(batch, 
            print_m=print_m
            )  # print debug info for first few steps
            #
            #print(f"logits.shape: {logits.shape}, labels.shape: {labels.shape}")
            #print(f" logits: {logits.detach().cpu().numpy()}, labels: {labels.detach().cpu().numpy()}")
            loss = self.loss_fn(logits, labels)
            loss_neg, loss_pos, _ = self._compute_per_class_losses(logits, labels)

            self.optimizer.zero_grad()
            loss.backward()

            total_norm_sq = 0.0
            for p in self.model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm_sq += float(param_norm.item()) ** 2
            grad_norm_before = total_norm_sq ** 0.5
            if grad_norm_before > 1000.0:
                print(f"Warning: large gradient norm {grad_norm_before:.2f} at step {self.training_step + 1}")
            if self.gradient_clipping:
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.gradient_clipping)

            self.optimizer.step()
            _t_compute_total += time.perf_counter() - _t_compute_start

            loss_val = loss.item()
            self.training_step += 1
            steps_in_pass += 1
            steps_in_interval += 1

            pass_loss += loss_val
            interval_loss += loss_val
            if not math.isnan(loss_neg):
                pass_loss_neg += loss_neg
                interval_loss_neg += loss_neg
            if not math.isnan(loss_pos):
                pass_loss_pos += loss_pos
                interval_loss_pos += loss_pos
            pass_metrics.accumulate(logits, labels)
            interval_metrics.accumulate(logits, labels)

            if self.training_step % self.log_every == 0:
                n = self.training_step
                tqdm.write(
                    f"  step {n}/{self.total_steps}: loss={loss_val:.4f} | "
                    f"load={1000*_t_load_total/n:.1f}ms  "
                    f"compute={1000*_t_compute_total/n:.1f}ms  "
                    f"(avg/batch)"
                )

            _t_batch_start = time.perf_counter()  # reset for next batch fetch

            # Batch-level logging (mirrors train_epoch behaviour)
            if (self.log_wandb_batch_metrics and self.wandb_run is not None) or self.track_batch_metrics_local:
                batch_metrics.reset()
                batch_metrics.accumulate(logits, labels)
                batch_metrics_dict = batch_metrics.compute()
                if self.wandb_run is not None and self.log_wandb_batch_metrics:
                    if self.print_every_n_steps is not None and self.training_step % self.print_every_n_steps == 0:
                        print(f"Logging batch metrics to W&B at step {self.training_step}: ")
                    log_dict = {f"train_batch_{k}": v for k, v in batch_metrics_dict.items()}
                    log_dict["learning_rate"] = self.optimizer.param_groups[0]['lr']
                    log_dict["train_loss"] = loss_val
                    if not math.isnan(loss_neg):
                        log_dict["train_loss_neg"] = loss_neg
                        log_dict["train_loss_pos"] = loss_pos
                    log_dict["original_grad_norm"] = grad_norm_before
                    log_dict["train_step"] = self.training_step
                    self.wandb_run.log(log_dict)
                if self.track_batch_metrics_local:
                    if self.print_every_n_steps is not None and self.training_step % self.print_every_n_steps == 0:
                        print(f"Saving batch metrics locally at step {self.training_step}: ")
                    train_dict = {**batch_metrics_dict, "loss": loss_val}
                    if not math.isnan(loss_neg):
                        train_dict["loss_neg"] = loss_neg
                        train_dict["loss_pos"] = loss_pos
                    self.train_batch_history.append({
                        "step": self.training_step,
                        "train": train_dict,
                        "learning_rate": self.optimizer.param_groups[0]['lr'],
                    })

            # Step-based validation — does NOT reset the loader or pass accumulators
            if self.steps_till_validation is not None and self.training_step % self.steps_till_validation == 0:
                train_stats = interval_metrics.compute()
                train_stats["loss"] = interval_loss / steps_in_interval
                if not math.isnan(interval_loss_neg):
                    train_stats["loss_neg"] = interval_loss_neg / steps_in_interval
                    train_stats["loss_pos"] = interval_loss_pos / steps_in_interval
                self._run_validation(
                    train_stats, val_loader, t0,
                    progress_str=(
                        f"Step {self.training_step}/{self.total_steps} "
                        f"(pass {self.epoch})"
                    ),
                    log_step=self.training_step,
                    is_final_pass=(self.training_step >= self.total_steps),
                )
                if self.scheduler is not None:
                    self.scheduler.step()
                # Reset interval accumulators only; the loader keeps running uninterrupted
                interval_metrics = FlareMetrics()
                interval_loss = 0.0
                interval_loss_neg = 0.0
                interval_loss_pos = 0.0
                steps_in_interval = 0
                if self.track_batch_metrics_local:
                    self.save_history_to_csv(mode="batch_wise")
                t0 = time.time()
                self.model.train()

                if self._early_stop or self._time_limit_exceeded:
                    break

            # Named checkpoint at specific step counts (mirrors checkpoint_epochs)
            if self.checkpoint_steps and self.training_step in self.checkpoint_steps:
                step_ckpt_path = self.checkpoint_dir / f"model_step_{self.training_step:06d}.pt"
                torch.save(
                    {
                        "step": self.training_step,
                        "epoch": self.epoch,
                        "model_state": self.model.state_dict(),
                        "optimizer_state": self.optimizer.state_dict(),
                        "model_cfg": getattr(self.model, "model_cfg", None),
                    },
                    step_ckpt_path,
                )
                print(f"  → saved step checkpoint at step {self.training_step}: {step_ckpt_path}")

        if self.track_batch_metrics_local:
            self.save_history_to_csv(mode="batch_wise")
        
        if self._time_limit_exceeded:
            print("Training in this job stopped due to time limit.")
        elif self._early_stop:
            print(f"Training stopped early due to no improvement in validation loss for {self.early_stopping_patience} validations.")
        else:
            print("Training completeted all steps.")
        print(
            f"Total steps: {self.training_step}/{self.total_steps}, "
            f"full passes through training data: {self.epoch}.",
            flush=True,
        )


    def save_history_to_csv(self, print_m: bool = False, mode: str = "epoch_wise"):
        """Save training history to separate train / val CSV files.

        epoch_wise → train_metrics.csv  (epoch, step, lr, train_*)
                     val_metrics.csv    (epoch, step, val_*)
        batch_wise → train_batch_metrics.csv (step, lr, train_* including loss)
        """
        if mode == "epoch_wise":
            train_records, val_records = [], []
            for entry in self.history:
                row_epoch = entry.get("epoch")
                row_step = entry.get("step", row_epoch)
                lr = entry.get("learning_rate", float("nan"))
                base = {"epoch": row_epoch, "step": row_step, "learning_rate": lr}
                train_records.append({**base, **{f"train_{k}": v for k, v in entry["train"].items()}})
                val_records.append({"epoch": row_epoch, "step": row_step, **{f"val_{k}": v for k, v in entry["val"].items()}})
            train_path = self.run_dir / "train_metrics.csv"
            val_path = self.run_dir / "val_metrics.csv"
            pd.DataFrame(train_records).to_csv(train_path, index=False)
            pd.DataFrame(val_records).to_csv(val_path, index=False)
            if print_m:
                print(f"Saved train metrics to {train_path}")
                print(f"Saved val metrics to {val_path}")
        elif mode == "batch_wise":
            records = []
            for entry in self.train_batch_history:
                lr = entry.get("learning_rate", float("nan"))
                record = {"step": entry["step"], "learning_rate": lr}
                record.update({f"train_{k}": v for k, v in entry["train"].items()})
                records.append(record)
            batch_path = self.run_dir / "train_batch_metrics.csv"
            pd.DataFrame(records).to_csv(batch_path, index=False)
            if print_m:
                print(f"Saved batch train metrics to {batch_path}")


    def save_model_checkpoint_local(self, val_tss: Optional[float] = None, val_stats: Optional[dict[str, float]] = None, ckpt_mode: str = "regular"):
        mode = "epoch"
        num = self.epoch

        if self.total_steps is not None:
            # In step-based mode, always use step count in filename for consistent sorting.
            # This ensures that alphabetical sort of filenames correctly identifies the most recent checkpoint.
            mode = "step"
            num = self.training_step
        label = f"{mode}_{num:06d}"

        ckpt_filename = f"model_{ckpt_mode}_{label}.pt"
        
        save_path = self.checkpoint_dir / ckpt_filename
        torch.save(
                    {
                        "epoch": self.epoch,
                        "step": self.training_step,
                        "val_pass_count": self.val_pass_count,
                        "model_state": self.model.state_dict(),
                        "optimizer_state": self.optimizer.state_dict(),
                        "scheduler_state": self.scheduler.state_dict() if self.scheduler is not None else None,
                        "best_tss": self.best_tss,
                        "best_val_loss": getattr(self, "best_val_loss", float("inf")),
                        "val_stats": val_stats,
                        "val_tss": val_tss,
                        "model_cfg": getattr(self.model, "model_cfg", None),
                    },
                    save_path,
                )
        if ckpt_mode == "regular":            
            print(f"  → saved checkpoint for {label}")
        elif ckpt_mode == "best":
            print(f"  → saved best checkpoint ({label} (TSS={self.best_tss:.3f})")
        elif ckpt_mode == "latest":
            print(f"  → saved latest checkpoint for {label}")
        else:
            raise ValueError(f"Unknown ckpt_mode: {ckpt_mode}")
        self.check_previous_checkpoints(ckpt_mode=ckpt_mode, current_ckpt_path=save_path)
        
        self.previous_label = label  # track the label of the most recently saved checkpoint for potential cleanup in the next save
        print(save_path)

    def check_previous_checkpoints(self, ckpt_mode: str, current_ckpt_path: Path):
        """deletes previous 'latest'/'best' checkpoints if they exists to save space, since we only keep one 'latest' and one 'best' checkpoint at a time
        For 'regular' checkpoints, we keep all of them (e.g. every epoch or step), so no cleanup is needed."""
        if ckpt_mode == "regular":
            # For regular checkpoints, we keep all of them (e.g. every epoch or step), so no cleanup is needed.
            return
        pattern = f"model_{ckpt_mode}_*.pt"
        existing_pattern_ckpts = list(self.checkpoint_dir.glob(pattern)) #list all "model_latest_*.pt", "model_best_*.pt" checkpoints in the directory
        old_ckpts = [p for p in existing_pattern_ckpts if p.name != current_ckpt_path.name] #exclude the current checkpoint from the list of candidates for deletion
        for old_ckpt in old_ckpts:
            try:
                old_ckpt.unlink()  # remove old checkpoint to save space
                print(f"    (removed old {ckpt_mode} checkpoint {old_ckpt.name})")
            except FileNotFoundError:
                # File may have already been deleted or not exist; continue silently
                pass

        

    def load_checkpoint(self, ckpt_path: str | Path):
        """Restore model, optimizer, scheduler, and counters from a saved checkpoint."""
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if self.scheduler is not None and ckpt.get("scheduler_state") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.training_step = ckpt.get("step", 0)
        self.epoch = ckpt.get("epoch", 0)
        # Fall back to history length for old checkpoints that don't store val_pass_count.
        self.val_pass_count = ckpt.get("val_pass_count", len(self.history))
        self.best_tss = ckpt.get("best_tss", -float("inf"))
        if self.early_stopping_patience is not None:
            self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(
            f"Resumed from checkpoint: epoch={self.epoch}, step={self.training_step}, "
            f"best_tss={self.best_tss:.4f}",
            flush=True,
        )

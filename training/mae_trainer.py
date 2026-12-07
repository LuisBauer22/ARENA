"""Trainer for MAE self-supervised pretraining (MAEFlarePipeline).

The model's forward() call returns the reconstruction loss directly, so
no external loss_fn is required. Pass loss_fn=None when instantiating.
"""

from __future__ import annotations

import time

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .trainer import Trainer


class MAETrainer(Trainer):
    """Train a MAEFlarePipeline (self-supervised reconstruction).

    The DataLoader is expected to return (images, _labels, _meta) — labels
    and meta are ignored. The model itself computes the reconstruction loss.

    Pass ``loss_fn=None`` when constructing: it is not used.
    """

    def __init__(self, *args, extra_val_loaders: dict | None = None, **kwargs):
        # loss_fn is not used by MAE — replace None with a harmless placeholder
        if kwargs.get("loss_fn") is None:
            kwargs["loss_fn"] = _identity_loss
        super().__init__(*args, **kwargs)
        self.best_val_recon_loss = float("inf")
        # Extra val loaders keyed by name, e.g. {"negatives": ..., "positives": ...}
        self.extra_val_loaders: dict = extra_val_loaders or {}

    # ------------------------------------------------------------------
    # One-step helper
    # ------------------------------------------------------------------

    def _mae_step(self, batch) -> float:
        """Forward + backward for one MAE batch. Returns reconstruction loss."""
        images, _, _ = batch
        images = self._to_device(images)

        loss = self.model(images)           # MAEFlarePipeline.forward → scalar loss

        self.optimizer.zero_grad()
        loss.backward()
        if self.gradient_clipping:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clipping)
        self.optimizer.step()
        self.training_step += 1
        return loss.item()

    def _log_batch_step(self, loss_val: float) -> None:
        """Log a single training step's loss to wandb and/or local CSV."""
        do_wandb = self.log_wandb_batch_metrics and self.wandb_run is not None
        do_local = self.track_batch_metrics_local
        if not (do_wandb or do_local):
            return
        lr = self.optimizer.param_groups[0]["lr"]
        if do_wandb:
            self.wandb_run.log(
                {"train_loss": loss_val, "learning_rate": lr},
                step=self.training_step,
            )
        if do_local:
            self.train_batch_history.append({
                "step": self.training_step,
                "train": {"loss": loss_val},
                "learning_rate": lr,
            })

    # ------------------------------------------------------------------
    # Epoch-level train / val
    # ------------------------------------------------------------------

    def train_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n = 0
        for batch in tqdm(loader, desc="train", leave=False):
            loss_val = self._mae_step(batch)
            total_loss += loss_val
            n += 1
            self._log_batch_step(loss_val)
        return {"loss": total_loss / max(n, 1)}

    @torch.no_grad()
    def val_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        n = 0
        for batch in tqdm(loader, desc="val  ", leave=False):
            images, _, _ = batch
            images = self._to_device(images)
            loss = self.model(images)
            total_loss += loss.item()
            n += 1
        return {"loss": total_loss / max(n, 1)}

    # ------------------------------------------------------------------
    # Post-validation (override for reconstruction-loss tracking)
    # ------------------------------------------------------------------

    def _run_validation(
        self,
        train_stats: dict,
        val_loader: DataLoader,
        t0: float,
        progress_str: str,
        log_step: int,
    ) -> dict:
        val_stats = self.val_epoch(val_loader)
        elapsed = time.time() - t0

        # Evaluate extra val sets (positives-only, negatives-only, etc.)
        extra_stats: dict[str, dict] = {}
        for name, loader in self.extra_val_loaders.items():
            extra_stats[name] = self.val_epoch(loader)

        extra_summary = "  ".join(
            f"{n}={s['loss']:.4f}" for n, s in extra_stats.items()
        )
        print(
            f"{progress_str}  "
            f"train recon={train_stats['loss']:.4f}  |  "
            f"val recon={val_stats['loss']:.4f}"
            + (f"  [{extra_summary}]" if extra_summary else "")
            + f"  ({elapsed:.1f}s)"
        )

        lr = self.optimizer.param_groups[0]["lr"]
        record = {
            "epoch": self.epoch,
            "step": self.training_step,
            "train": train_stats,
            "val": val_stats,
            "val_extra": extra_stats,  # dict name → {loss: float}
            "learning_rate": lr,
        }
        self.history.append(record)

        wandb_log = {
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"val_{k}": v for k, v in val_stats.items()},
            "learning_rate": lr,
        }
        for name, stats in extra_stats.items():
            wandb_log.update({f"val_{name}_{k}": v for k, v in stats.items()})
        if self.wandb_run is not None:
            self.wandb_run.log(wandb_log, step=log_step)

        self.save_history_to_csv()
        if self.save_checkpoints_local:
            self.save_model_checkpoint_local(mode="latest")

        if val_stats["loss"] < self.best_val_recon_loss:
            self.best_val_recon_loss = val_stats["loss"]
            if self.wandb_run is not None:
                self.wandb_run.summary["best_val_recon_loss"] = self.best_val_recon_loss
            if self.save_checkpoints_local:
                self.save_model_checkpoint_local(mode="best_epoch")

        if self.early_stopping_patience is not None:
            if val_stats["loss"] < self.best_val_loss:
                self.best_val_loss = val_stats["loss"]
                self.no_improvement_counter = 0
            else:
                self.no_improvement_counter += 1
                if self.no_improvement_counter >= self.early_stopping_patience:
                    self._early_stop = True

        return val_stats

    # ------------------------------------------------------------------
    # Step-based loop override
    # ------------------------------------------------------------------

    def _fit_step_based(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        total_steps: int,
        steps_till_validation: int | None,
    ):
        self.epoch = 0
        loader_iter = iter(train_loader)
        interval_loss = 0.0
        interval_n = 0
        t0 = time.time()

        self.model.train()
        while self.training_step < total_steps:
            try:
                batch = next(loader_iter)
            except StopIteration:
                self.epoch += 1
                loader_iter = iter(train_loader)
                self.model.train()
                if self.training_step >= total_steps:
                    break
                batch = next(loader_iter)

            loss_val = self._mae_step(batch)
            interval_loss += loss_val
            interval_n += 1
            self._log_batch_step(loss_val)

            if steps_till_validation and self.training_step % steps_till_validation == 0:
                train_stats = {"loss": interval_loss / max(interval_n, 1)}
                self._run_validation(
                    train_stats, val_loader, t0,
                    f"Step {self.training_step}/{total_steps} (pass {self.epoch})",
                    self.training_step,
                )
                if self.scheduler is not None:
                    self.scheduler.step()
                if self.track_batch_metrics_local:
                    self.save_history_to_csv(mode="batch_wise")
                interval_loss = 0.0
                interval_n = 0
                t0 = time.time()
                self.model.train()
                if self._early_stop:
                    break

        if self.track_batch_metrics_local:
            self.save_history_to_csv(mode="batch_wise")
        print(
            f"MAE pretraining complete. "
            f"Total steps: {self.training_step}/{total_steps}, passes: {self.epoch}.",
            flush=True,
        )

    # ------------------------------------------------------------------
    # CSV history — override to include extra val sets
    # ------------------------------------------------------------------

    def save_history_to_csv(self, print_m: bool = False, mode: str = "epoch_wise"):
        if mode == "batch_wise":
            super().save_history_to_csv(print_m=print_m, mode="batch_wise")
            return

        records = []
        for entry in self.history:
            row = {
                "epoch": entry.get("epoch"),
                "step": entry.get("step"),
                "learning_rate": entry.get("learning_rate", float("nan")),
            }
            row.update({f"train_{k}": v for k, v in entry["train"].items()})
            row.update({f"val_{k}": v for k, v in entry["val"].items()})
            for name, stats in entry.get("val_extra", {}).items():
                row.update({f"val_{name}_{k}": v for k, v in stats.items()})
            records.append(row) 

        df = pd.DataFrame(records)
        csv_path = self.run_dir / "training_history_epoch_wise.csv"
        df.to_csv(csv_path, index=False)
        if print_m:
            print(f"Saved training history to {csv_path}")


def _identity_loss(preds, targets):
    """Placeholder loss_fn — MAETrainer doesn't use an external loss_fn."""
    return preds

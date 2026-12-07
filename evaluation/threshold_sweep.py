"""Threshold sweep for binary flare prediction.

Loads a model checkpoint (local path or W&B artifact), runs inference on the
validation set, and plots TSS / HSS / F1 as a function of the classification
threshold.

When using --artifact the run config is fetched automatically from W&B so
--config is not required.  Pass --config explicitly only to override specific
values (e.g. a different index_dir or aarp_base on a new machine).

Usage:
    # W&B artifact — config is loaded from the run automatically
    uv run python validation/threshold_sweep.py \
        --artifact <wandb-entity>/Single_AR_Flare_prediction/flare_ar_model_best:latest

    # Local checkpoint — config file is required
    uv run python validation/threshold_sweep.py \
        --checkpoint /path/to/best.pt \
        --config config/flare_per_ar.yaml

    # Override part of the config (e.g. different data path) on top of the W&B config
    uv run python validation/threshold_sweep.py \
        --artifact <wandb-entity>/Single_AR_Flare_prediction/flare_ar_model_best:latest \
        --config config/flare_per_ar.yaml

    # Test split instead of val
    uv run python validation/threshold_sweep.py \
        --artifact <wandb-entity>/Single_AR_Flare_prediction/flare_ar_model_best:latest \
        --split test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow running from project root without installing the package
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dataloader.flare_ar_dataset import FlareARDataset
from dataloader.transforms import no_norm_resize_transform
from flare_prediction.per_ar_pipeline import PerARFlarePipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_device(requested: str | None) -> torch.device:
    if requested is None or requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available — falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def fetch_wandb_artifact(artifact_path: str, download_dir: Path) -> tuple[Path, dict]:
    """Download a W&B artifact and fetch the config from the run that logged it.

    Returns:
        (ckpt_path, run_cfg) — local path to the .pt file and the run's config dict.
    """
    import wandb

    api = wandb.Api()
    artifact = api.artifact(artifact_path, type="model")

    run = artifact.logged_by()
    if run is None:
        raise RuntimeError(
            f"Could not find the W&B run that logged artifact '{artifact_path}'. "
            "Pass --config explicitly instead."
        )
    run_cfg = dict(run.config)
    print(f"Loaded config from W&B run '{run.name}' ({run.id})")

    local_dir = Path(artifact.download(root=str(download_dir)))
    pt_files = list(local_dir.glob("*.pt"))
    if not pt_files:
        raise FileNotFoundError(f"No .pt file found in downloaded artifact at {local_dir}")
    return pt_files[0], run_cfg


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins on conflicts)."""
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def build_model(cfg: dict) -> PerARFlarePipeline:
    model_cfg = cfg.get("model", {})
    channels = cfg["data"].get("channels", None)
    in_channels = len(channels) if channels else model_cfg.get("in_channels", 1)
    return PerARFlarePipeline(
        in_channels=in_channels,
        arch=model_cfg.get("arch", "resnet18"),
        pretrained=False,
        use_patch_size=model_cfg.get("use_patch_size", False),
        use_positional_embedding=model_cfg.get("use_positional_embedding", False),
        aux_layers=model_cfg.get("aux_layers", [32, 32]),
        head_hidden=model_cfg.get("head_hidden", 256),
        head_dropout=model_cfg.get("head_dropout", 0.0),
    )


def load_checkpoint(model: PerARFlarePipeline, ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model_state", ckpt)  # handle both wrapped and raw state dicts
    model.load_state_dict(state)
    epoch = ckpt.get("epoch", "?")
    val_tss = ckpt.get("val_tss", ckpt.get("val_stats", {}).get("tss", float("nan")))
    print(f"Loaded checkpoint: epoch={epoch}  val_tss={val_tss:.4f}" if not isinstance(val_tss, float) or not np.isnan(val_tss) else f"Loaded checkpoint: epoch={epoch}")


def build_val_loader(cfg: dict, split: str, num_workers: int) -> DataLoader:
    data_cfg = cfg["data"]
    img_format = data_cfg.get("image_size", 224)
    if isinstance(img_format, int):
        transform = no_norm_resize_transform(img_format)
    else:
        raise NotImplementedError("Only integer image_format (resize) is currently supported")

    if split == "val":
        date_range = data_cfg.get("date_range", ["2010-01-01", "2018-12-31"])
        split_range = data_cfg.get("val_date_range", None)
        mode = "val"
    elif split == "test":
        date_range = data_cfg.get("test_date_range", ["2021-01-01", "2024-12-31"])
        split_range = None
        mode = "val"  # FlareARDataset only accepts 'train'/'val'; test set uses val CSV with its own date_range
    else:
        raise ValueError(f"Unknown split {split!r}. Expected 'val' or 'test'.")

    ds = FlareARDataset(
        index_dir=data_cfg["index_dir"],
        aarp_base=data_cfg["aarp_base"],
        date_range=tuple(date_range),
        split=split_range,
        channels=data_cfg.get("channels", None),
        transform=transform,
        mode=mode,
        augmentations=None,
        undersample_negatives=False,
    )
    return DataLoader(
        ds,
        batch_size=cfg.get("training", {}).get("batch_size", 32),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


@torch.no_grad()
def collect_logits(
    model: PerARFlarePipeline,
    loader: DataLoader,
    device: torch.device,
    use_patch_size: bool,
    use_positional_embedding: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Run full inference pass, return (probs, labels) as numpy arrays."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for batch in tqdm(loader, desc="inference"):
        images, labels, meta = batch
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        aux_cols = []
        if use_patch_size and "x_dim" in meta and "y_dim" in meta:
            aux_cols.append(torch.as_tensor(meta["x_dim"], dtype=torch.float32))
            aux_cols.append(torch.as_tensor(meta["y_dim"], dtype=torch.float32))
        if use_positional_embedding and "center_x" in meta and "center_y" in meta:
            aux_cols.append(torch.as_tensor(meta["center_x"], dtype=torch.float32))
            aux_cols.append(torch.as_tensor(meta["center_y"], dtype=torch.float32))

        aux_tensor = torch.stack(aux_cols, dim=1).to(device) if aux_cols else None
        logits = model(images, aux_tensor)

        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    logits_all = torch.cat(all_logits).float()
    labels_all = torch.cat(all_labels).float()
    probs = torch.sigmoid(logits_all).numpy()
    labels_np = labels_all.numpy()
    return probs, labels_np


# ---------------------------------------------------------------------------
# Threshold sweep
# ---------------------------------------------------------------------------

def sweep_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    n_steps: int = 200,
) -> dict[str, np.ndarray]:
    thresholds = np.linspace(0.0, 1.0, n_steps + 1)
    tss_vals   = np.empty(len(thresholds))
    hss_vals   = np.empty(len(thresholds))
    f1_vals    = np.empty(len(thresholds))
    tpr_vals   = np.empty(len(thresholds))
    tnr_vals   = np.empty(len(thresholds))
    prec_vals  = np.empty(len(thresholds))

    for i, thr in enumerate(thresholds):
        preds = (probs >= thr).astype(int)
        tp = int(((preds == 1) & (labels == 1)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())

        tpr  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        tnr  = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        tss = tpr + tnr - 1.0

        denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
        hss   = 2 * (tp * tn - fp * fn) / denom if denom > 0 else 0.0

        f1 = (2 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0 else 0.0

        tss_vals[i]  = tss
        hss_vals[i]  = hss
        f1_vals[i]   = f1
        tpr_vals[i]  = tpr
        tnr_vals[i]  = tnr
        prec_vals[i] = prec

    return {
        "threshold": thresholds,
        "tss":       tss_vals,
        "hss":       hss_vals,
        "f1":        f1_vals,
        "tpr":       tpr_vals,
        "tnr":       tnr_vals,
        "precision": prec_vals,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_sweep(results: dict[str, np.ndarray], output_path: Path, split: str, run_label: str = ""):
    thresholds = results["threshold"]
    best_tss_idx = int(np.argmax(results["tss"]))
    best_hss_idx = int(np.argmax(results["hss"]))
    best_f1_idx  = int(np.argmax(results["f1"]))

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    title = f"Threshold sweep — {split} set"
    if run_label:
        title += f"\n{run_label}"
    fig.suptitle(title, fontsize=13)

    # ── TSS & HSS ────────────────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(thresholds, results["tss"], label="TSS", color="steelblue")
    ax.plot(thresholds, results["hss"], label="HSS", color="darkorange")
    ax.axvline(thresholds[best_tss_idx], color="steelblue", linestyle="--", alpha=0.6,
               label=f"best TSS thr={thresholds[best_tss_idx]:.3f} ({results['tss'][best_tss_idx]:.3f})")
    ax.axvline(thresholds[best_hss_idx], color="darkorange", linestyle="--", alpha=0.6,
               label=f"best HSS thr={thresholds[best_hss_idx]:.3f} ({results['hss'][best_hss_idx]:.3f})")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("TSS & HSS vs Threshold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── F1 ───────────────────────────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(thresholds, results["f1"], label="F1", color="seagreen")
    ax.axvline(thresholds[best_f1_idx], color="seagreen", linestyle="--", alpha=0.6,
               label=f"best F1 thr={thresholds[best_f1_idx]:.3f} ({results['f1'][best_f1_idx]:.3f})")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("F1")
    ax.set_title("F1 vs Threshold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── TPR / TNR ────────────────────────────────────────────────────────────
    ax = axes[1, 0]
    ax.plot(thresholds, results["tpr"], label="TPR (recall)", color="crimson")
    ax.plot(thresholds, results["tnr"], label="TNR (specificity)", color="royalblue")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Rate")
    ax.set_title("TPR & TNR vs Threshold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Precision–Recall ─────────────────────────────────────────────────────
    ax = axes[1, 1]
    ax.plot(results["tpr"], results["precision"], color="purple")
    ax.set_xlabel("Recall (TPR)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall curve")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"Plot saved to {output_path}")
    plt.close(fig)


def print_best(results: dict[str, np.ndarray]):
    thresholds = results["threshold"]
    for metric in ("tss", "hss", "f1"):
        idx = int(np.argmax(results[metric]))
        print(
            f"  best {metric.upper():3s}: {results[metric][idx]:.4f}  "
            f"@ threshold={thresholds[idx]:.4f}  "
            f"(TPR={results['tpr'][idx]:.3f}, TNR={results['tnr'][idx]:.3f})"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Threshold sweep for flare prediction")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=str, help="Local path to a .pt checkpoint file")
    src.add_argument("--artifact",   type=str,
                     help="W&B artifact path, e.g. entity/project/name:version. "
                          "Config is fetched from the logged run automatically.")

    parser.add_argument("--config",  default=None,
                        help="Path to a YAML config file. Required when using --checkpoint. "
                             "When using --artifact, overrides the run config with these values.")
    parser.add_argument("--split",   default="val", choices=["val", "test"],
                        help="Which dataset split to evaluate (default: val)")
    parser.add_argument("--device",  default=None, help="Device override (cuda / cpu)")
    parser.add_argument("--n_steps", type=int, default=200,
                        help="Number of threshold steps (default: 200)")
    parser.add_argument("--workers", type=int, default=None,
                        help="DataLoader workers; defaults to config value")
    parser.add_argument("--output",  type=str, default=None,
                        help="Output path for the plot (default: validation/threshold_sweep_<split>.png)")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Resolve config and checkpoint ────────────────────────────────────────
    run_label = ""  # used in plot title

    if args.artifact:
        artifact_dir = Path("wandb/artifacts")
        artifact_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading W&B artifact: {args.artifact}")
        ckpt_path, cfg = fetch_wandb_artifact(args.artifact, artifact_dir)
        print(f"  checkpoint → {ckpt_path}")
        run_label = args.artifact.split("/")[-1]  # e.g. "flare_ar_model_best:latest"
        print(f"  run config: {cfg}")

        if args.config:
            with open(args.config) as f:
                file_cfg = yaml.safe_load(f)
            cfg = _deep_merge(cfg, file_cfg)
            print(f"Config overridden with values from {args.config}")
    else:
        # --checkpoint path
        if args.config is None:
            raise SystemExit(
                "ERROR: --config is required when using --checkpoint. "
                "Use --artifact to load config automatically from W&B."
            )
        ckpt_path = Path(args.checkpoint)
        with open(args.config) as f:
            cfg = yaml.safe_load(f)

    device = resolve_device(args.device or cfg.get("device", "auto"))
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(device)}")

    # ── Build model and load weights ─────────────────────────────────────────
    model = build_model(cfg)
    load_checkpoint(model, ckpt_path, device)
    model = model.to(device)

    # ── Build data loader ────────────────────────────────────────────────────
    num_workers = args.workers if args.workers is not None else cfg.get("training", {}).get("num_workers", 4)
    loader = build_val_loader(cfg, args.split, num_workers)
    print(f"Evaluating {len(loader.dataset):,} samples ({args.split} split)")

    # ── Inference ────────────────────────────────────────────────────────────
    model_cfg = cfg.get("model", {})
    probs, labels = collect_logits(
        model, loader, device,
        use_patch_size=model_cfg.get("use_patch_size", False),
        use_positional_embedding=model_cfg.get("use_positional_embedding", False),
    )
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    print(f"Class balance: {n_pos} positive / {n_neg} negative ({100*n_pos/len(labels):.1f}% positive)")

    # ── Threshold sweep ──────────────────────────────────────────────────────
    print(f"Sweeping {args.n_steps} thresholds...")
    results = sweep_thresholds(probs, labels, n_steps=args.n_steps)

    print("\nBest scores per metric:")
    print_best(results)

    # ── Plot ─────────────────────────────────────────────────────────────────
    if args.output:
        out_path = Path(args.output)
    else:
        out_path = Path(__file__).parent / f"threshold_sweep_{args.split}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_sweep(results, out_path, args.split, run_label=run_label)


if __name__ == "__main__":
    main()

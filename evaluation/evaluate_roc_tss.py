"""Full validation-set ROC and TSS evaluation for the MIL aggregate model.

Loads a trained checkpoint, reconstructs the full validation dataset from the
training config (``train_settings.yaml`` in the checkpoint's run directory),
runs a batched forward pass over every item, then produces:

  * ROC curve with the optimal decision boundary highlighted (maximises TSS)
  * TSS (True Skill Score = TPR - FPR) vs threshold plot
  * A per-item CSV with logits, predicted probabilities, and labels

All outputs are saved to ``<run_dir>/evaluation_outputs/``.

BIDIR vs SINGLE-LABEL
---------------------
Detection follows the same rule as ``build_mil`` / ``evaluate_event_lead_time``:
"bidir" in the config's ``data.index_dir`` name → two-logit head.
  * Standard: single logit → sigmoid → event probability
  * Bidir: logit[0] = south/neg-Bz, logit[1] = north/pos-Bz.
    Use ``--bidir_channel`` to pick which head (and matching label) to evaluate.

CACHE
-----
If the results CSV already exists the forward pass is skipped and only the
plots are regenerated.

FROM ATTENTION.PT
-----------------
Pass ``--from_attention`` to skip the model/dataset forward pass entirely and
instead read (timestamp, label, logit) straight out of
``<run_dir>/attention/val_attention.pt`` (produced by
``evaluation/extract_attention.py`` -- see ``evaluation/plot_attention.py``'s
``load_attention``). Requires ``--run_dir`` instead of ``--checkpoint``. Much
faster since it reuses an already-extracted forward pass instead of re-running
the model.

TEST SET
--------
Pass ``--split test`` (or leave ``--split auto``, the default, when the config's
``data.test_date_range`` is set) to evaluate on the test set instead of validation.
If ``<run_dir>/test_set_predictions.csv`` already exists (produced by the training
pipeline's own test-set evaluation, see ``training.trainer.evaluate_test_set_cached``),
it's read directly -- no forward pass. Otherwise a fresh forward pass is run over
``AggregateARDataset(mode="test")``, which requires ``--checkpoint``.
``--from_attention`` always forces the validation set, since ``val_attention.pt`` only
ever covers validation timestamps.

FULL METRICS
------------
In addition to the ROC/TSS outputs, every run also sweeps every observed
probability threshold and reports TP/FP/TN/FN, TPR (recall/sensitivity), TNR
(specificity), precision, TSS (TPR-FPR), and HSS (Heidke Skill Score) at each
one, saved to ``<run_dir>/evaluation_outputs/full_metrics_<name>.csv``. The
row at the TSS-optimal threshold is also printed.

Example
-------
    uv run python evaluation/evaluate_roc_tss.py \\
        --checkpoint /path/to/run/checkpoints/model_best_*.pt

    uv run python evaluation/evaluate_roc_tss.py \\
        --from_attention --run_dir /path/to/run/

Pass ``--config`` to override the auto-resolved ``train_settings.yaml``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dataloader.aggregate_dataset import AggregateARDataset, collate_disk_batch  # noqa: E402
from training.mil_model import MIL_MODEL  # noqa: E402
from evaluation.plot_attention import load_attention  # noqa: E402

try:
    from training.train import resolve_device  # noqa: E402
except Exception:
    def resolve_device(requested_device: str | None) -> str:
        if requested_device in (None, "auto"):
            return "cuda" if torch.cuda.is_available() else "cpu"
        return requested_device


# ---------------------------------------------------------------------------
# Helpers shared with evaluate_event_lead_time (duplicated to keep standalone)
# ---------------------------------------------------------------------------

def resolve_config_path(checkpoint: str | Path, explicit_config: str | None) -> Path:
    if explicit_config is not None:
        cfg_path = Path(explicit_config) if isinstance(cfg_path, str) else explicit_config
        if not cfg_path.exists():
            raise FileNotFoundError(f"--config not found: {cfg_path}")
        return cfg_path
    ckpt_path = Path(checkpoint).resolve() if isinstance(checkpoint, str) else checkpoint
    ckpt_parent = ckpt_path.parent
    run_dir = ckpt_parent.parent if ckpt_parent.name == "checkpoints" else ckpt_parent
    cfg_path = run_dir / "train_settings.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Could not auto-resolve config: expected '{cfg_path}'. "
            "Pass --config explicitly or check that the checkpoint lives in "
            "'<run_dir>/checkpoints/'."
        )
    print(f"[config] auto-resolved: {cfg_path}")
    return cfg_path


def build_model_from_cfg(cfg: dict) -> tuple[MIL_MODEL, str]:
    data_cfg = cfg["data"]
    model_cfg = cfg.get("model", {})
    channels = data_cfg.get("channels", None)
    in_channels = len(channels) if channels else model_cfg.get("in_channels", 1)
    index_dir_name = Path(str(data_cfg.get("index_dir", "unknown"))).name
    classification_mode = (
        "bidir" if "bidir" in index_dir_name else "standard_binary_classification"
    )
    model = MIL_MODEL(
        in_channels=in_channels,
        model_cfg=model_cfg,
        classification_mode=classification_mode,
    )
    return model, classification_mode


def load_checkpoint_into_model(model: MIL_MODEL, ckpt_path: str | Path, device: str) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[checkpoint] missing keys ({len(missing)}): "
              f"{missing[:8]}{' ...' if len(missing) > 8 else ''}")
    if unexpected:
        print(f"[checkpoint] unexpected keys ({len(unexpected)}): "
              f"{unexpected[:8]}{' ...' if len(unexpected) > 8 else ''}")
    print(f"[checkpoint] loaded from {ckpt_path}")


def _chunks(seq: list, size: int):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


# ---------------------------------------------------------------------------
# Forward pass over the full validation set
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_full_val(
    model: MIL_MODEL,
    dataset: AggregateARDataset,
    device: str,
    batch_size: int,
    bidir_idx: int,
    is_bidir: bool,
) -> pd.DataFrame:
    """Run the model over every item in *dataset*, return a results DataFrame.

    Columns: item_idx, timestamp, plotted_logit, plotted_probability, label,
             south_neg_bz_logit, north_pos_bz_logit.
    """
    records: list[dict] = []
    n = len(dataset)
    processed = 0
    for chunk in _chunks(list(range(n)), batch_size):
        items = [dataset[i] for i in chunk]
        images, aux, mask, labels_t, metas = collate_disk_batch(items)
        images = images.to(device)
        mask = mask.to(device)
        aux_arg = aux.to(device) if aux.shape[-1] > 0 else None

        logits_t = model(images, mask, aux_features=aux_arg, print_m=False)
        # shapes: logits (B, 1) or (B, 2); labels (B, 1) or (B, 2)
        logits_np = logits_t.detach().float().cpu().reshape(len(chunk), -1).numpy()
        labels_np = labels_t.detach().float().cpu().reshape(len(chunk), -1).numpy()

        for j, i in enumerate(chunk):
            row_l = logits_np[j]
            row_y = labels_np[j]

            south_logit = float(row_l[0]) if is_bidir else float("nan")
            north_logit = float(row_l[1]) if is_bidir and len(row_l) > 1 else float("nan")

            plotted_logit = float(row_l[bidir_idx]) if bidir_idx < len(row_l) else float(row_l[0])
            prob = float(1.0 / (1.0 + np.exp(-plotted_logit)))

            # Pick the matching label channel
            if is_bidir and bidir_idx < len(row_y):
                label = float(row_y[bidir_idx])
            else:
                label = float(row_y[0])

            timestamp = metas[j].get("timestamp", "") if metas else ""
            records.append({
                "item_idx": i,
                "timestamp": timestamp,
                "plotted_logit": plotted_logit,
                "plotted_probability": prob,
                "label": label,
                "south_neg_bz_logit": south_logit,
                "north_pos_bz_logit": north_logit,
            })

        processed += len(chunk)
        print(f"[forward] {processed}/{n}", end="\r")

    print()
    return pd.DataFrame(records)


def run_forward_pass(
    cfg: dict, checkpoint: str | Path, run_dir: Path, mode: str,
    device_arg: str, batch_size: int, sequential: bool,
    bidir_idx: int, is_bidir: bool,
) -> pd.DataFrame:
    """Build the model + dataset for `mode` ('val' or 'test') from `cfg` and run a
    fresh forward pass, returning the same schema as `forward_full_val`."""
    if checkpoint is None:
        raise ValueError(
            f"No cached predictions found for the {mode} set, and --checkpoint was not "
            "given to run a fresh forward pass."
        )
    device = resolve_device(device_arg)
    print(f"[device] {device}")
    if device == "cpu" and batch_size != 1:
        print(f"[device] CPU mode — overriding batch_size {batch_size}→1.")
        batch_size = 1

    model, classification_mode = build_model_from_cfg(cfg)
    load_checkpoint_into_model(model, checkpoint, device)
    model.to(device)
    model.eval()
    print(f"[model] classification_mode = {classification_mode}")

    model_cfg = cfg.get("model", {})
    train_cfg = {**cfg.get("training", {}), "augment_validation": False}
    if mode == "val":
        # Widen data.date_range so it never accidentally clips the val split (mode="val"
        # otherwise falls back to a narrow default range -- see AggregateARDataset).
        data_cfg = {**cfg["data"], "date_range": ["2010-01-01", "2099-12-31"]}
    else:
        data_cfg = cfg["data"]

    dataset = AggregateARDataset(data_cfg=data_cfg, model_cfg=model_cfg, train_cfg=train_cfg, mode=mode, run_dir=run_dir)
    df_cols = dataset._items_df.columns
    if "label" in df_cols:
        n_pos = int((dataset._items_df["label"] == 1).sum())
    elif "label_neg_bz" in df_cols:
        lbl_col = "label_neg_bz" if bidir_idx == 0 else "label_pos_bz"
        n_pos = int((dataset._items_df[lbl_col] == 1).sum())
    else:
        n_pos = -1
    print(f"[dataset] full {mode} set: {len(dataset)} items  (positive: {n_pos})")

    effective_bs = 1 if sequential else batch_size
    mode_str = "sequential" if effective_bs == 1 else f"batched (batch_size={effective_bs})"
    print(f"[forward] running {len(dataset)} items — {mode_str}")

    return forward_full_val(model, dataset, device, effective_bs, bidir_idx, is_bidir)


def results_from_test_predictions_csv(df: pd.DataFrame, bidir_idx: int, is_bidir: bool) -> pd.DataFrame:
    """Normalize an already-saved `test_set_predictions.csv` (produced by the training
    pipeline's own test-set evaluation, see training.trainer.evaluate_test_set_cached)
    into the same schema as `forward_full_val`/`results_from_attention`.

    Single-label runs have columns (timestamp, prob, label); bidir runs have
    (timestamp, prob_southw, prob_northw, label_southw, label_northw).
    """
    if is_bidir:
        prob_col, label_col = ("prob_southw", "label_southw") if bidir_idx == 0 else ("prob_northw", "label_northw")
    else:
        prob_col, label_col = "prob", "label"

    probs = df[prob_col].to_numpy(dtype=float)
    labels = df[label_col].to_numpy(dtype=float)
    probs_clipped = np.clip(probs, 1e-12, 1.0 - 1e-12)
    logits = np.log(probs_clipped / (1.0 - probs_clipped))

    south_logits = logits if is_bidir and bidir_idx == 0 else np.full(len(df), np.nan)
    north_logits = logits if is_bidir and bidir_idx == 1 else np.full(len(df), np.nan)

    return pd.DataFrame({
        "item_idx": -1,
        "timestamp": df["timestamp"],
        "plotted_logit": logits,
        "plotted_probability": probs,
        "label": labels,
        "south_neg_bz_logit": south_logits,
        "north_pos_bz_logit": north_logits,
    })


def results_from_attention(run_dir: Path, bidir_idx: int, is_bidir: bool) -> pd.DataFrame:
    """Build the same (timestamp, plotted_logit, plotted_probability, label)
    results DataFrame as `forward_full_val`, but read straight out of
    `<run_dir>/attention/val_attention.pt` instead of re-running the model --
    that file already has one (label, logit) pair per validation timestamp,
    saved by evaluation/extract_attention.py."""
    attention = load_attention(run_dir)
    records: list[dict] = []
    for timestamp, entry in attention.items():
        label = entry.get("label")
        logit = entry.get("logit")
        if label is None or logit is None:
            continue
        label_arr = np.atleast_1d(np.asarray(label, dtype=float))
        logit_arr = np.atleast_1d(np.asarray(logit, dtype=float))

        south_logit = float(logit_arr[0]) if is_bidir else float("nan")
        north_logit = float(logit_arr[1]) if is_bidir and len(logit_arr) > 1 else float("nan")

        plotted_logit = float(logit_arr[bidir_idx]) if bidir_idx < len(logit_arr) else float(logit_arr[0])
        prob = float(1.0 / (1.0 + np.exp(-plotted_logit)))
        lbl = float(label_arr[bidir_idx]) if is_bidir and bidir_idx < len(label_arr) else float(label_arr[0])

        records.append({
            "item_idx": -1,
            "timestamp": timestamp,
            "plotted_logit": plotted_logit,
            "plotted_probability": prob,
            "label": lbl,
            "south_neg_bz_logit": south_logit,
            "north_pos_bz_logit": north_logit,
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_roc_tss(
    probs: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sweep thresholds and return (thresholds, tpr, fpr, tss).

    Thresholds run from high to low so the ROC curve is in the canonical
    (fpr, tpr) direction.  TSS = TPR − FPR (Youden's J statistic).
    """
    # Unique predicted probabilities as candidate thresholds (descending).
    thresholds = np.concatenate([[1.0 + 1e-9], np.sort(np.unique(probs))[::-1], [0.0], [-1e-9]])
    pos = float(np.sum(labels == 1))
    neg = float(np.sum(labels == 0))

    tpr_arr, fpr_arr, tss_arr = [], [], []
    for thr in thresholds:
        pred = (probs >= thr).astype(float)
        tp = float(np.sum((pred == 1) & (labels == 1)))
        fp = float(np.sum((pred == 1) & (labels == 0)))
        tpr = tp / pos if pos > 0 else 0.0
        fpr = fp / neg if neg > 0 else 0.0
        tpr_arr.append(tpr)
        fpr_arr.append(fpr)
        tss_arr.append(tpr - fpr)

    return (
        np.array(thresholds),
        np.array(tpr_arr),
        np.array(fpr_arr),
        np.array(tss_arr),
    )


def compute_auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    order = np.argsort(fpr)
    return float(np.trapezoid(tpr[order], fpr[order]))


def compute_full_metrics(probs: np.ndarray, labels: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    """Sweep every threshold and report the full confusion-matrix-derived metric
    set: TP/FP/TN/FN, TPR (sensitivity/recall), TNR (specificity), precision,
    TSS (TPR-FPR, Youden's J), and HSS (Heidke Skill Score)."""
    pos = float(np.sum(labels == 1))
    neg = float(np.sum(labels == 0))

    rows = []
    for thr in thresholds:
        pred = (probs >= thr).astype(float)
        tp = float(np.sum((pred == 1) & (labels == 1)))
        fp = float(np.sum((pred == 1) & (labels == 0)))
        tn = float(np.sum((pred == 0) & (labels == 0)))
        fn = float(np.sum((pred == 0) & (labels == 1)))

        tpr = tp / pos if pos > 0 else 0.0
        tnr = tn / neg if neg > 0 else 0.0
        fpr = fp / neg if neg > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        tss = tpr - fpr
        hss_denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
        hss = 2.0 * (tp * tn - fn * fp) / hss_denom if hss_denom > 0 else 0.0

        rows.append({
            "threshold": thr, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "tpr": tpr, "tnr": tnr, "fpr": fpr, "precision": precision,
            "tss": tss, "hss": hss,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _make_roc_plot(
    fpr: np.ndarray, tpr: np.ndarray, auc: float,
    best_fpr: float, best_tpr: float, best_thr: float,
    prob_label: str, ckpt_name: str, path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(fpr)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr[order], tpr[order], color="tab:blue", lw=2, label=f"ROC  AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="random")
    ax.scatter(
        [best_fpr], [best_tpr], color="tab:red", zorder=5, s=60,
        label=f"optimal thr = {best_thr:.3f}\nTPR = {best_tpr:.3f},  FPR = {best_fpr:.3f}",
    )
    ax.set_xlabel("False Positive Rate (FPR = 1 − specificity)")
    ax.set_ylabel("True Positive Rate (TPR = sensitivity / recall)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title(f"ROC curve\n{ckpt_name}  |  {prob_label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _make_tss_plot(
    thresholds: np.ndarray, tss: np.ndarray,
    best_thr: float, best_tss: float,
    prob_label: str, ckpt_name: str, path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Clip to [0, 1] for readability (boundary sentinels go outside)
    mask = (thresholds >= 0.0) & (thresholds <= 1.0)
    x = thresholds[mask]
    y = tss[mask]
    order = np.argsort(x)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x[order], y[order], color="tab:blue", lw=2)
    ax.axvline(
        best_thr, color="tab:red", linestyle="--", lw=1.5,
        label=f"optimal thr = {best_thr:.3f}  (TSS = {best_tss:.3f})",
    )
    ax.scatter([best_thr], [best_tss], color="tab:red", zorder=5, s=60)
    ax.axhline(0, color="gray", lw=0.8, linestyle=":")
    ax.set_xlabel(f"Decision threshold  ({prob_label})")
    ax.set_ylabel("TSS  (TPR − FPR)")
    ax.set_xlim(-0.01, 1.01)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title(f"TSS vs decision threshold\n{ckpt_name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _make_precision_tpr_tnr_plot(
    full_metrics: pd.DataFrame, best_thr: float,
    prob_label: str, ckpt_name: str, path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Clip to [0, 1] for readability (boundary sentinels go outside)
    mask = (full_metrics["threshold"] >= 0.0) & (full_metrics["threshold"] <= 1.0)
    df = full_metrics[mask].sort_values("threshold")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["threshold"], df["precision"], color="tab:green", lw=2, label="precision")
    ax.plot(df["threshold"], df["tpr"], color="tab:blue", lw=2, label="TPR (sensitivity/recall)")
    ax.plot(df["threshold"], df["tnr"], color="tab:orange", lw=2, label="TNR (specificity)")
    ax.axvline(best_thr, color="tab:red", linestyle="--", lw=1.5, label=f"TSS-optimal thr = {best_thr:.3f}")
    ax.set_xlabel(f"Decision threshold  ({prob_label})")
    ax.set_ylabel("Metric value")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title(f"Precision / TPR / TNR vs decision threshold\n{ckpt_name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _make_hss_plot(
    full_metrics: pd.DataFrame, best_thr: float, best_hss_thr: float, best_hss: float,
    prob_label: str, ckpt_name: str, path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Clip to [0, 1] for readability (boundary sentinels go outside)
    mask = (full_metrics["threshold"] >= 0.0) & (full_metrics["threshold"] <= 1.0)
    df = full_metrics[mask].sort_values("threshold")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["threshold"], df["hss"], color="tab:purple", lw=2)
    ax.axvline(
        best_hss_thr, color="tab:red", linestyle="--", lw=1.5,
        label=f"HSS-optimal thr = {best_hss_thr:.3f}  (HSS = {best_hss:.3f})",
    )
    ax.scatter([best_hss_thr], [best_hss], color="tab:red", zorder=5, s=60)
    if abs(best_hss_thr - best_thr) > 1e-9:
        ax.axvline(
            best_thr, color="gray", linestyle=":", lw=1.5,
            label=f"TSS-optimal thr = {best_thr:.3f}",
        )
    ax.axhline(0, color="gray", lw=0.8, linestyle=":")
    ax.set_xlabel(f"Decision threshold  ({prob_label})")
    ax.set_ylabel("HSS  (Heidke Skill Score)")
    ax.set_xlim(-0.01, 1.01)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title(f"HSS vs decision threshold\n{ckpt_name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _make_tss_vs_precision_plot(
    full_metrics: pd.DataFrame, best_thr: float, best_tss: float,
    ckpt_name: str, path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask = (full_metrics["threshold"] >= 0.0) & (full_metrics["threshold"] <= 1.0)
    df = full_metrics[mask].sort_values("threshold")
    best_row = full_metrics.iloc[(full_metrics["threshold"] - best_thr).abs().idxmin()]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(df["precision"], df["tss"], color="tab:blue", lw=2)
    ax.scatter(
        [best_row["precision"]], [best_tss], color="tab:red", zorder=5, s=60,
        label=f"TSS-optimal thr = {best_thr:.3f}\nprecision = {best_row['precision']:.3f},  TSS = {best_tss:.3f}",
    )
    ax.set_xlabel("Precision")
    ax.set_ylabel("TSS  (TPR − FPR)")
    ax.set_xlim(-0.01, 1.01)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title(f"TSS vs precision\n{ckpt_name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _make_confusion_matrices_plot(
    probs: np.ndarray, labels: np.ndarray, thresholds: list[float],
    ckpt_name: str, path: Path,
) -> None:
    """One 2x2 confusion matrix per threshold, laid out side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(thresholds), figsize=(3.6 * len(thresholds), 5.6))
    if len(thresholds) == 1:
        axes = [axes]

    # TN top-left, TP top-right, FN bottom-left, FP bottom-right.
    cell_names = [["TN", "TP"], ["FN", "FP"]]

    for ax, thr in zip(axes, thresholds):
        pred = (probs >= thr).astype(float)
        tp = int(np.sum((pred == 1) & (labels == 1)))
        fp = int(np.sum((pred == 1) & (labels == 0)))
        tn = int(np.sum((pred == 0) & (labels == 0)))
        fn = int(np.sum((pred == 0) & (labels == 1)))
        cm = np.array([[tn, tp], [fn, fp]])

        pos, neg = tp + fn, tn + fp
        tpr = tp / pos if pos > 0 else 0.0
        tnr = tn / neg if neg > 0 else 0.0
        fpr = fp / neg if neg > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        tss = tpr - fpr
        hss_denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
        hss = 2.0 * (tp * tn - fn * fp) / hss_denom if hss_denom > 0 else 0.0
        f1 = 2 * precision * tpr / (precision + tpr) if (precision + tpr) > 0 else 0.0

        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cell_names[i][j]}\n{cm[i, j]}", ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"thr = {thr:.2f}", fontsize=12)
        ax.set_xlabel(
            f"TSS = {tss:.3f}\nHSS = {hss:.3f}\nF1 = {f1:.3f}\n"
            f"precision = {precision:.3f}\nTPR = {tpr:.3f}\nTNR = {tnr:.3f}",
            fontsize=10,
        )

    fig.suptitle(f"Confusion matrices at fixed thresholds\n{ckpt_name}", fontsize=13)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Full-validation ROC and TSS evaluation for a MIL checkpoint.",
    )
    p.add_argument(
        "--checkpoint", default=None,
        help="Path to a trained MIL checkpoint (Trainer dict with key 'model_state'). "
             "Required unless --from_attention is passed.",
    )
    p.add_argument(
        "--config", default=None,
        help="Training config YAML (must match the checkpoint). "
             "Auto-resolved to 'train_settings.yaml' in the run dir if omitted.",
    )
    p.add_argument(
        "--from_attention", action="store_true",
        help="Skip the model/dataset forward pass and read (timestamp, label, logit) "
             "straight out of <run_dir>/attention/val_attention.pt instead (produced by "
             "evaluation/extract_attention.py). Requires --run_dir instead of --checkpoint.",
    )
    p.add_argument(
        "--run_dir", default=None,
        help="Run dir containing attention/val_attention.pt and train_settings.yaml. "
             "Required with --from_attention; otherwise auto-resolved from --checkpoint.",
    )
    p.add_argument(
        "--batch_size", type=int, default=32,
        help="Items per forward pass (default 32). Lower to reduce GPU memory.",
    )
    p.add_argument(
        "--sequential", action="store_true",
        help="Disable batching — run one item at a time (== --batch_size 1).",
    )
    p.add_argument(
        "--device", default="auto",
        help="'auto' | 'cpu' | 'cuda' | 'cuda:N'. Default auto-picks CUDA if available.",
    )
    p.add_argument(
        "--bidir_channel", choices=["south", "north"], default="south",
        help="For bidir models: which Bz channel (head) to evaluate (default south/neg-Bz).",
    )
    p.add_argument(
        "--output_dir", default=None,
        help="Where to write CSVs/plots (default: <run_dir>/evaluation_outputs). "
             "Override if the run dir is read-only.",
    )
    p.add_argument(
        "--cm_thresholds", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9],
        help="Fixed decision thresholds to plot confusion matrices for, side by side "
             "(default: 0.5 0.6 0.7 0.8 0.9).",
    )
    p.add_argument(
        "--split", choices=["auto", "val", "test"], default="auto",
        help="Which split to evaluate. 'auto' (default) uses the test set if "
             "data.test_date_range is set in the config, otherwise the validation set. "
             "Ignored (forced to 'val') when --from_attention is passed, since "
             "val_attention.pt only ever covers the validation set.",
    )
    p.add_argument(
        "--test_predictions_csv", default=None,
        help="Path to an already-saved test_set_predictions.csv (default: "
             "<run_dir>/test_set_predictions.csv). If it exists, it's used directly "
             "instead of running a fresh forward pass over the test set.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.from_attention:
        if args.run_dir is None:
            raise ValueError("--from_attention requires --run_dir.")
        run_dir = Path(args.run_dir).resolve()
        config_path = Path(args.config) if args.config else run_dir / "train_settings.yaml"
        ckpt_name = "val_attention"
    elif args.checkpoint is not None:
        ckpt_name = Path(args.checkpoint).name.replace(".pt", "")
        config_path = resolve_config_path(args.checkpoint, args.config)
        run_dir = Path(config_path).resolve().parent
    elif args.run_dir is not None:
        # No checkpoint given -- fine as long as cached predictions (test_set_predictions.csv,
        # or an already-saved roc_tss_*.csv) cover what we need; run_forward_pass() raises
        # a clear error later if a forward pass turns out to be unavoidable.
        run_dir = Path(args.run_dir).resolve()
        config_path = Path(args.config) if args.config else run_dir / "train_settings.yaml"
        ckpt_name = "cached_predictions"
    else:
        raise ValueError("Pass --checkpoint, --run_dir, or --from_attention.")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    print(f"[config] {config_path}")
    print(f"[run_dir] {run_dir}")

    index_dir_name = Path(str(cfg["data"].get("index_dir", ""))).name
    is_bidir = "bidir" in index_dir_name
    if is_bidir:
        bidir_idx = 0 if args.bidir_channel == "south" else 1
        prob_label = f"{args.bidir_channel}/{'neg' if bidir_idx == 0 else 'pos'}-Bz probability"
    else:
        bidir_idx = 0
        prob_label = "event probability"

    # ── Which split? ─────────────────────────────────────────────────────────
    has_test_set = cfg["data"].get("test_date_range") is not None
    if args.from_attention:
        if args.split == "test":
            print("[split] --split test is ignored with --from_attention (val_attention.pt "
                  "only covers the validation set) — using val.")
        use_test = False
    elif args.split == "test":
        if not has_test_set:
            raise ValueError("--split test requires data.test_date_range to be set in the config.")
        use_test = True
    elif args.split == "val":
        use_test = False
    else:  # auto
        use_test = has_test_set
        if use_test:
            print(f"[split] data.test_date_range = {cfg['data']['test_date_range']} — auto-selecting the test set.")
    split_name = "test" if use_test else "val"
    print(f"[split] evaluating on the {split_name} set")
    if use_test:
        ckpt_name = f"{ckpt_name}_test"

    # ── Output paths ─────────────────────────────────────────────────────────
    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "evaluation_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"roc_tss_{ckpt_name}.csv"
    roc_plot_path = out_dir / f"roc_{ckpt_name}.png"
    tss_plot_path = out_dir / f"tss_{ckpt_name}.png"

    # ── Short-circuit: replot from existing CSV ───────────────────────────────
    if csv_path.exists():
        print(f"[cache] CSV exists — skipping inference, regenerating plots only.")
        print(f"[cache] {csv_path}")
        results = pd.read_csv(csv_path)
    elif args.from_attention:
        print(f"[from_attention] reading (label, logit) from {run_dir / 'attention' / 'val_attention.pt'}")
        results = results_from_attention(run_dir, bidir_idx, is_bidir)
        results.to_csv(csv_path, index=False)
        print(f"[output] CSV -> {csv_path}")
    elif use_test:
        test_csv_path = Path(args.test_predictions_csv) if args.test_predictions_csv else run_dir / "test_set_predictions.csv"
        if test_csv_path.exists():
            print(f"[test] using cached predictions from {test_csv_path}")
            raw_df = pd.read_csv(test_csv_path)
            results = results_from_test_predictions_csv(raw_df, bidir_idx, is_bidir)
        else:
            print(f"[test] no cached predictions at {test_csv_path} — running a fresh forward pass.")
            results = run_forward_pass(
                cfg, args.checkpoint, run_dir, "test",
                args.device, args.batch_size, args.sequential, bidir_idx, is_bidir,
            )
        results.to_csv(csv_path, index=False)
        print(f"[output] CSV -> {csv_path}")
    else:
        results = run_forward_pass(
            cfg, args.checkpoint, run_dir, "val",
            args.device, args.batch_size, args.sequential, bidir_idx, is_bidir,
        )
        results.to_csv(csv_path, index=False)
        print(f"[output] CSV -> {csv_path}")

    # ── Compute ROC + TSS ────────────────────────────────────────────────────
    probs = results["plotted_probability"].to_numpy()
    labels = results["label"].to_numpy()
    valid = ~(np.isnan(probs) | np.isnan(labels))
    if not valid.all():
        n_dropped = int((~valid).sum())
        print(f"[roc] dropping {n_dropped} rows with NaN probs or labels.")
    probs, labels = probs[valid], labels[valid]
    labels_bin = (labels >= 0.5).astype(float)

    n_pos = int(labels_bin.sum())
    n_neg = int((labels_bin == 0).sum())
    print(f"[roc] {n_pos} positives / {n_neg} negatives in {split_name} set")

    thresholds, tpr, fpr, tss = compute_roc_tss(probs, labels_bin)
    auc = compute_auc(fpr, tpr)
    best_idx = int(np.argmax(tss))
    best_thr = float(thresholds[best_idx])
    best_tss = float(tss[best_idx])
    best_tpr = float(tpr[best_idx])
    best_fpr = float(fpr[best_idx])

    print(f"[roc] AUC  = {auc:.4f}")
    print(f"[tss] optimal threshold = {best_thr:.4f}  ->  TSS = {best_tss:.4f}"
          f"  (TPR = {best_tpr:.4f}, FPR = {best_fpr:.4f})")

    # ── Full metrics sweep (TP/FP/TN/FN, TPR, TNR, precision, TSS, HSS) ────────
    full_metrics = compute_full_metrics(probs, labels_bin, thresholds)
    full_metrics_path = out_dir / f"full_metrics_{ckpt_name}.csv"
    full_metrics.to_csv(full_metrics_path, index=False)
    best_row = full_metrics.iloc[int(full_metrics["tss"].idxmax())]
    print(
        f"[full_metrics] at TSS-optimal threshold={best_row['threshold']:.4f}: "
        f"TSS={best_row['tss']:.4f}  HSS={best_row['hss']:.4f}  "
        f"precision={best_row['precision']:.4f}  TPR={best_row['tpr']:.4f}  TNR={best_row['tnr']:.4f}"
    )
    print(f"[output] full metrics CSV -> {full_metrics_path}")

    # ── Plots ────────────────────────────────────────────────────────────────
    _make_roc_plot(fpr, tpr, auc, best_fpr, best_tpr, best_thr,
                   prob_label, ckpt_name, roc_plot_path)
    _make_tss_plot(thresholds, tss, best_thr, best_tss,
                   prob_label, ckpt_name, tss_plot_path)
    metrics_plot_path = out_dir / f"precision_tpr_tnr_{ckpt_name}.png"
    _make_precision_tpr_tnr_plot(full_metrics, best_thr, prob_label, ckpt_name, metrics_plot_path)
    print(f"[output] precision/TPR/TNR plot -> {metrics_plot_path}")

    best_hss_idx = int(full_metrics["hss"].idxmax())
    best_hss_thr = float(full_metrics.loc[best_hss_idx, "threshold"])
    best_hss = float(full_metrics.loc[best_hss_idx, "hss"])
    hss_plot_path = out_dir / f"hss_{ckpt_name}.png"
    _make_hss_plot(full_metrics, best_thr, best_hss_thr, best_hss, prob_label, ckpt_name, hss_plot_path)
    print(f"[output] HSS plot -> {hss_plot_path}")

    tss_vs_precision_path = out_dir / f"tss_vs_precision_{ckpt_name}.png"
    _make_tss_vs_precision_plot(full_metrics, best_thr, best_tss, ckpt_name, tss_vs_precision_path)
    print(f"[output] TSS vs precision plot -> {tss_vs_precision_path}")

    cm_plot_path = out_dir / f"confusion_matrices_{ckpt_name}.png"
    _make_confusion_matrices_plot(probs, labels_bin, args.cm_thresholds, ckpt_name, cm_plot_path)
    print(f"[output] confusion matrices plot -> {cm_plot_path}")

    print(f"[output] ROC plot -> {roc_plot_path}")
    print(f"[output] TSS plot -> {tss_plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

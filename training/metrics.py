"""Evaluation metrics for binary flare prediction.

Standard solar physics metrics:
  TSS  (True Skill Statistic)  = TPR - FPR  ∈ [-1, 1], 1 is perfect
  HSS  (Heidke Skill Score)                  ∈ (-∞, 1], 1 is perfect
  ROC-AUC  (area under receiver operating characteristic curve)

Usage:
    m = FlareMetrics(threshold=0.5)
    m.update(logits_batch, labels_batch)
    print(m.compute())
    m.reset()
"""

from __future__ import annotations

import numpy as np
from math import sqrt
import torch
from sklearn.metrics import (
    #roc_auc_score,
    average_precision_score
)


def _binary_metrics_from_probs(probs, labels_np, threshold: float = 0.5) -> dict[str, float]:
    """Compute all metrics for a single 1-D binary probability/label pair."""
    probs = np.asarray(probs, dtype=float)
    labels_np = np.asarray(labels_np, dtype=float)
    preds = (probs >= threshold).astype(int)

    tp = int(((preds == 1) & (labels_np == 1)).sum())
    tn = int(((preds == 0) & (labels_np == 0)).sum())
    fp = int(((preds == 1) & (labels_np == 0)).sum())
    fn = int(((preds == 0) & (labels_np == 1)).sum())

    p = tp + fn
    n = tn + fp

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc = (tp + tn) / len(labels_np) if len(labels_np) > 0 else 0.0
    tss = tpr + tnr - 1.0

    precision_ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    far = 1 - precision_ppv if (tp + fp) > 0 else 0.0

    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = 2 * (tp * tn - fp * fn) / denom if denom > 0 else 0.0

    mcc_denom = sqrt(p * (tn + fn) * n * (tp + fp)) if p > 0 and n > 0 else 0.0
    mcc = (tp * tn - fn * fp) / mcc_denom if mcc_denom > 0 else 0.0

    f1 = (2 * precision_ppv * tpr / (precision_ppv + tpr)) if (precision_ppv + tpr) > 0 else 0.0

    recall = tpr

    results: dict[str, float] = {
        "tss": tss,
        "hss": hss,
        "tpr": tpr,
        "tnr": tnr,
        "precision_ppv": precision_ppv,
        "f1": f1,
        "accuracy": acc,
        "far": far,
        "mcc": mcc,
        "recall_sensitivity": recall,
    }

    n_pos = int(labels_np.sum())
    n_neg = len(labels_np) - n_pos
    if n_pos > 0 and n_neg > 0:
        results["avg_precision"] = float(average_precision_score(labels_np, probs))
    else:
        results["avg_precision"] = float("nan")

    return results


_COMBINED_KEYS = (
    "tss", "hss", "f1", "avg_precision", "tpr", "tnr",
    "precision_ppv", "accuracy", "far", "mcc", "recall_sensitivity",
)


def metrics_from_predictions_df(df, threshold: float = 0.5) -> dict[str, float]:
    """Compute the same aggregate metrics as ``FlareMetrics.compute()``, directly from a
    predictions dataframe with the columns written by ``Trainer.predict_test_set``
    (either ``prob``/``label``, or ``prob_southw``/``prob_northw``/``label_southw``/``label_northw``
    for bidir mode). Lets cached test-set predictions be re-aggregated without rerunning the model.
    """
    if "prob_southw" in df.columns:
        southw = _binary_metrics_from_probs(df["prob_southw"].to_numpy(), df["label_southw"].to_numpy(), threshold)
        northw = _binary_metrics_from_probs(df["prob_northw"].to_numpy(), df["label_northw"].to_numpy(), threshold)
        out: dict[str, float] = {}
        for k, v in southw.items():
            out[f"{k}_southw"] = v
        for k, v in northw.items():
            out[f"{k}_northw"] = v
        for key in _COMBINED_KEYS:
            out[key] = (southw[key] + northw[key]) / 2.0
        return out

    return _binary_metrics_from_probs(df["prob"].to_numpy(), df["label"].to_numpy(), threshold)

class FlareMetrics:
    """Accumulates predictions over batches and computes flare metrics.

    Args:
        threshold: probability threshold for converting probabilities → binary
                   predictions (default 0.5; consider tuning on val set)
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self._logits: list[torch.Tensor] = []
        self._labels: list[torch.Tensor] = []

    def accumulate(self, logits: torch.Tensor, labels: torch.Tensor):
        """Accumulate a batch of logits and labels."""
        self._logits.append(logits.detach().cpu())
        self._labels.append(labels.detach().cpu())

    def _compute_binary(self, logits: torch.Tensor, labels_np) -> dict[str, float]:
        """Compute all metrics for a single 1-D binary logit/label pair."""
        probs = torch.sigmoid(logits).numpy()
        return _binary_metrics_from_probs(probs, labels_np, self.threshold)

    def compute(self) -> dict[str, float]:
        logits = torch.cat(self._logits).float()
        labels = torch.cat(self._labels).float()

        # Bidir mode: logits and labels are (N, 2) — column 0 = neg Bz, column 1 = pos Bz
        if logits.dim() == 2 and logits.shape[1] == 2:
            southw = self._compute_binary(logits[:, 0], labels[:, 0].numpy()) #0 is southward Bz, 1 is northward Bz
            northw = self._compute_binary(logits[:, 1], labels[:, 1].numpy())
            out: dict[str, float] = {}
            for k, v in southw.items():
                out[f"{k}_southw"] = v
            for k, v in northw.items():
                out[f"{k}_northw"] = v
            # Combined scalars so trainer checkpoint/logging logic reading "tss", "hss", etc. works unchanged.
            out["tss"] = (southw["tss"] + northw["tss"]) / 2.0
            out["hss"] = (southw["hss"] + northw["hss"]) / 2.0
            out["f1"] = (southw["f1"] + northw["f1"]) / 2.0
            out["avg_precision"] = (southw["avg_precision"] + northw["avg_precision"]) / 2.0
            out["tpr"] = (southw["tpr"] + northw["tpr"]) / 2.0
            out["tnr"] = (southw["tnr"] + northw["tnr"]) / 2.0
            out["precision_ppv"] = (southw["precision_ppv"] + northw["precision_ppv"]) / 2.0
            out["accuracy"] = (southw["accuracy"] + northw["accuracy"]) / 2.0
            out["far"] = (southw["far"] + northw["far"]) / 2.0
            out["mcc"] = (southw["mcc"] + northw["mcc"]) / 2.0
            out["recall_sensitivity"] = (southw["recall_sensitivity"] + northw["recall_sensitivity"]) / 2.0
            return out

        return self._compute_binary(logits.reshape(-1), labels.numpy().reshape(-1))

        return self._compute_binary(logits, labels.numpy())

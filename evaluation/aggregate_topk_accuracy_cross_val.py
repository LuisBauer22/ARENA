"""Run --task topk_accuracy (evaluation/analyze_attention.py) over every run_dir in a
cross-validation directories.py file, and aggregate the per-fold results into one CSV.

Each run_dir is one validation fold (e.g. 2017_cross_val_abmil_7_ch/directories.py holds
5 folds, one per held-out 2-month block). This script loads each fold's saved attention
file (evaluation/extract_attention.py output), computes top-k hit rate the same way
analyze_attention.analyze_topk_accuracy does, then reports mean/std and median +- Q25/Q75
across folds for each k.

Example
-------
    uv run python evaluation/aggregate_topk_accuracy_cross_val.py \\
        --directories results/2017_cross_val_abmil_7_ch/directories.py \\
        --out results/2017_cross_val_abmil_7_ch/topk_accuracy.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.analyze_attention import (  # noqa: E402
    RAW_PER_AR_CATALOG,
    collect_topk_stats,
    load_raw_per_ar_catalog,
)
from evaluation.plot_attention_histograms import find_attention_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--directories", required=True, help="Path to a directories.py file exposing `run_dirs = [...]`")
    parser.add_argument("--per_ar_catalog", default=str(RAW_PER_AR_CATALOG))
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--head", type=int, default=None)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--out", required=True, help="Output CSV path")
    return parser.parse_args()


def _resolve_run_dir(run_dir_str: str) -> Path:
    """Some run_dirs are recorded without the /lustre prefix used on this host's NFS
    mount -- fall back to prepending it if the bare path doesn't exist."""
    path = Path(run_dir_str)
    if path.exists():
        return path
    lustre_path = Path("/lustre") / path.relative_to("/")
    if lustre_path.exists():
        return lustre_path
    raise FileNotFoundError(f"run_dir not found (tried {path} and {lustre_path})")


def load_run_dirs(directories_path: Path) -> list[str]:
    spec = importlib.util.spec_from_file_location("directories", directories_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_dirs


def q25(values: np.ndarray) -> float:
    return float(np.percentile(values, 25)) if values.size else float("nan")


def q75(values: np.ndarray) -> float:
    return float(np.percentile(values, 75)) if values.size else float("nan")


def main() -> int:
    args = parse_args()
    run_dirs = load_run_dirs(Path(args.directories))
    catalog_df = load_raw_per_ar_catalog(Path(args.per_ar_catalog))
    ks = sorted(set(args.ks))

    per_fold_rows: list[dict] = []
    for run_dir_str in run_dirs:
        run_dir = _resolve_run_dir(run_dir_str)
        attention_path = find_attention_file(run_dir, None)
        print(f"[{run_dir.name}] loading {attention_path}")
        attention = torch.load(attention_path, weights_only=False)

        stats = collect_topk_stats(attention, catalog_df, args.layer, args.head, ks)
        row = {"run_dir": run_dir_str, "fold": run_dir.name, "n_eval": stats["n_eval"]}
        for k in ks:
            n_hit = stats["hits"][k]
            row[f"top{k}_hits"] = n_hit
            row[f"top{k}_pct"] = 100.0 * n_hit / stats["n_eval"] if stats["n_eval"] else float("nan")
        for group in ("global_TP", "global_FN"):
            row[f"n_eval_{group}"] = stats["n_eval_by_pred"][group]
            for k in ks:
                n_hit = stats["hits_by_pred"][group][k]
                n_eval_group = stats["n_eval_by_pred"][group]
                row[f"top{k}_pct_{group}"] = 100.0 * n_hit / n_eval_group if n_eval_group else float("nan")
        per_fold_rows.append(row)

    per_fold_df = pd.DataFrame(per_fold_rows)

    summary_cols = [c for c in per_fold_df.columns if c.startswith("top") and c.endswith("_pct")]
    summary_rows = []
    for col in summary_cols:
        values = per_fold_df[col].dropna().to_numpy(dtype=float)
        summary_rows.append({
            "metric": col,
            "mean": float(values.mean()) if values.size else float("nan"),
            "std": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
            "median": float(np.median(values)) if values.size else float("nan"),
            "q25": q25(values),
            "q75": q75(values),
            "n_folds": values.size,
        })
    summary_df = pd.DataFrame(summary_rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_fold_df.to_csv(out_path, index=False)
    summary_path = out_path.with_name(out_path.stem + "_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print(f"\nSaved per-fold results -> {out_path}")
    print(f"Saved cross-fold summary (mean/std, median/Q25/Q75) -> {summary_path}")
    print("\nPer-fold:")
    print(per_fold_df.to_string(index=False))
    print("\nSummary:")
    print(summary_df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

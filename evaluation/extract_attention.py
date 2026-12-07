"""Run the full validation set through a MIL checkpoint and save attention weights.

For every validation-set timestamp this saves whatever interpretability signal
the model's aggregator actually produces:

  * aggregation_method == "abmil_attention" -> per-AR softmax attention weights (N,)
  * aggregation_method == "CLS" (with self_attention configured)
                       -> raw (pre-softmax, scaled) Q·K^T scores between the
                          CLS token and every AR token, for every self-attention
                          layer and head: (num_layers, num_heads, N)
  * aggregation_method in ("mean", "max") -> nothing to save (no attention)

Output is a single torch .pt file at ``<run_dir>/attention/val_attention.pt``
containing a dict keyed by timestamp string, each entry holding:
    "sharp_nums":   list[int]      — AR order as fed to the model (see aggregate_dataset.py)
    "label":        list[float]
    "logit":        list[float]
    "aggregation_method": str
    "abmil_weights": np.ndarray (N,) or None
    "self_attn_cls_qk": np.ndarray (num_layers, num_heads, N) or None

Batch size is fixed at 1 so bag order (sharp_nums) unambiguously matches the
saved attention tensors, one bag per timestamp.

Example
-------
    uv run python evaluation/extract_attention.py \\
        --checkpoint /path/to/run/checkpoints/model_best_*.pt

    # Extract attention on a specific validation index (e.g. a per-AR-confirmed
    # subset), overriding data.val_index_dir from the run's train_settings.yaml:
    uv run python evaluation/extract_attention.py \\
        --checkpoint /path/to/run/checkpoints/model_best_*.pt \\
        --index_dir data/index_files/aggregate_flare_24h_lookahead_per_AR_confirmed

    # Extract attention over a TEST-mode subset instead (e.g. the 2017
    # per-AR-confirmed test overlap) -- overrides data.index_dir and
    # data.test_date_range instead of data.val_index_dir:
    uv run python evaluation/extract_attention.py \\
        --checkpoint /path/to/run/checkpoints/model_best_*.pt \\
        --mode test --index_dir data/index_files/flare_2017_per_AR_overlap \\
        --test_date_range 2017-01-01 2017-12-31
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np 
import pandas as pd
import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dataloader.aggregate_dataset import AggregateARDataset, collate_disk_batch  # noqa: E402
from evaluation.evaluate_roc_tss import (  # noqa: E402
    resolve_config_path,
    build_model_from_cfg,
    load_checkpoint_into_model,
)
from training.train import get_best_checkpoint, normalize_data_paths  # noqa: E402

# Pre-2018 timestamps are only kept if they're in this per-AR-confirmed catalog
# (built by matching the global M+ flare catalog against the per-AR/SWAN catalog
# within +-1h -- see data/index_files/aggregate_flare_24h_lookahead_per_AR_confirmed/).
# Timestamps on/after 2018-01-01 aren't covered by that catalog at all, so they
# pass through unfiltered.
CONFIRMED_LABELS_CSV = _REPO_ROOT / "data/index_files/aggregate_flare_24h_lookahead_per_AR_confirmed/total.csv"
PRE_2018_CUTOFF = pd.Timestamp("2018-01-01")


def _load_confirmed_pre2018_timestamps(path: Path) -> set[pd.Timestamp]:
    df = pd.read_csv(path, usecols=["timestamp"])
    ts = pd.to_datetime(df["timestamp"])
    return set(ts[ts < PRE_2018_CUTOFF])

try:
    from training.train import resolve_device  # noqa: E402
except Exception:
    def resolve_device(requested_device: str | None) -> str:
        if requested_device in (None, "auto"):
            return "cuda" if torch.cuda.is_available() else "cpu"
        return requested_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=None, help="Path to a MIL checkpoint (.pt)")
    parser.add_argument("--config", default=None, help="Override auto-resolved train_settings.yaml")
    parser.add_argument("--run_dir", required=True, help="Override auto-resolved run_dir (defaults to checkpoint's parent run dir)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_samples", type=int, default=None, help="Debug: only process the first N val/test samples")
    parser.add_argument(
        "--mode", choices=["val", "test"], default="val",
        help="Which AggregateARDataset split to run the forward pass over (default: val).",
    )
    parser.add_argument(
        "--index_dir", default=None,
        help="Index directory to extract attention on (must contain total.csv). "
             "In --mode val this overrides data.val_index_dir (data.index_dir as fallback); "
             "in --mode test this overrides data.index_dir directly -- "
             "e.g. to point at a per-AR-confirmed subset.",
    )
    parser.add_argument(
        "--test_date_range", nargs=2, default=None, metavar=("START", "END"),
        help="Only used with --mode test: overrides data.test_date_range, e.g. "
             "--test_date_range 2017-01-01 2017-12-31.",
    )
    parser.add_argument(
        "--output_name", default=None,
        help="Override the output filename (default: '<mode>_attention.pt', or "
             "'<mode>_attention_<index_dir name>.pt' when --index_dir is given).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg_path = Path(args.run_dir) / "train_settings.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    if args.index_dir is not None:
        if args.mode == "test":
            print(f"Overriding data.index_dir with passed --index_dir={args.index_dir} (mode=test)")
            cfg.setdefault("data", {})["index_dir"] = str(args.index_dir)
        else:
            print(f"Overriding data.val_index_dir with passed --index_dir={args.index_dir}")
            cfg.setdefault("data", {})["val_index_dir"] = str(args.index_dir)
    if args.mode == "test" and args.test_date_range is not None:
        print(f"Overriding data.test_date_range with passed --test_date_range={args.test_date_range}")
        cfg.setdefault("data", {})["test_date_range"] = list(args.test_date_range)
    normalize_data_paths(cfg)

    if args.run_dir is not None:
        run_dir = Path(args.run_dir)
    if args.checkpoint is None:
        best_ckpt_path = get_best_checkpoint(run_dir)
    else:
        best_ckpt_path = Path(args.checkpoint)
        if not best_ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint {best_ckpt_path} does not exist")


    device = resolve_device(args.device)
    model, _classification_mode = build_model_from_cfg(cfg)
    load_checkpoint_into_model(model, best_ckpt_path, device)
    model = model.to(device).eval()

    aggregation_method = cfg.get("model", {}).get("aggregation_method")
    if aggregation_method not in ("abmil_attention", "CLS"):
        raise NotImplementedError(
            f"aggregation_method={aggregation_method!r} produces no per-AR attention "
            "signal (mean/max pooling has nothing to save)."
        )

    val_ds = AggregateARDataset(
        data_cfg=cfg["data"], model_cfg=cfg.get("model", {}), train_cfg=cfg.get("training", {}),
        mode=args.mode, run_dir=run_dir,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_disk_batch,
    )

    out_dir = run_dir / "attention"
    out_dir.mkdir(parents=True, exist_ok=True)

    # This pre-2018 filter is a flare-task-specific workaround that predates
    # data.val_index_dir: it hard-codes CONFIRMED_LABELS_CSV to backfill exactly what
    # val_index_dir now does properly (and generally, for any task). Once the caller has
    # pointed validation at an explicit index (via config's val_index_dir or --index_dir),
    # val_ds already reflects the desired subset -- applying this hack on top would just
    # re-filter against a hard-coded flare catalog that may not even match the chosen task.
    using_explicit_val_index = cfg.get("data", {}).get("val_index_dir") is not None
    if args.mode == "test":
        confirmed_pre2018_timestamps = None
        print(
            "--mode test -- skipping the legacy pre-2018 per-AR-confirmed catalog filter "
            "(it only ever applied to the validation split)."
        )
    elif using_explicit_val_index:
        confirmed_pre2018_timestamps = None
        print(
            "data.val_index_dir is set -- skipping the legacy pre-2018 per-AR-confirmed "
            "catalog filter (val_ds already reflects the chosen validation index)."
        )
    else:
        confirmed_pre2018_timestamps = _load_confirmed_pre2018_timestamps(CONFIRMED_LABELS_CSV)
        print(
            f"Loaded {len(confirmed_pre2018_timestamps):,} per-AR-confirmed pre-2018 timestamps "
            f"from {CONFIRMED_LABELS_CSV} -- pre-2018 val timestamps not in this set are skipped."
        )

    results: dict[str, dict] = {}
    n = len(val_loader) if args.max_samples is None else min(args.max_samples, len(val_loader))
    print(f"Extracting attention for {n} {args.mode} timestamps")
    timestamps = []
    n_skipped_unconfirmed = 0
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if args.max_samples is not None and i >= args.max_samples:
                break
            images, aux, mask, labels, metas = batch
            #print("metadata:")
            #print(metas)
            meta = metas[0]
            timestamp = meta["timestamp"]
            if confirmed_pre2018_timestamps is not None:
                # H5 "timestamp" attrs mix ISO-ish strings and the compact "20200101_0200"
                # format (see trainer.parse_mixed_timestamps) -- only needed for this legacy
                # filter, so only parsed when the filter is actually active.
                try:
                    ts_dt = pd.Timestamp(timestamp)
                except ValueError:
                    ts_dt = pd.to_datetime(timestamp, format="%Y%m%d_%H%M")
                if ts_dt < PRE_2018_CUTOFF and ts_dt not in confirmed_pre2018_timestamps:
                    n_skipped_unconfirmed += 1
                    continue
            print(f"Passed timestamp: {timestamp}")
            sharp_nums = meta["sharp_nums"]
            n_ars = meta["n_ars"]

            images = images.to(device)
            mask = mask.to(device)
            aux_arg = aux.to(device) if aux.shape[-1] > 0 else None

            logits, info = model.forward_with_attention(images, mask, aux_features=aux_arg)

            abmil_weights = None
            self_attn_cls_qk = None
            if info["abmil_weights"] is not None:
                # (1, N) -> drop batch dim and padding
                abmil_weights = info["abmil_weights"][0, :n_ars].cpu().numpy()
            if info["self_attn_qk"] is not None:
                # each layer: (1, H, N', N') with CLS at index 0 -> take CLS row, drop CLS column and padding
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
                "self_attn_cls_qk": self_attn_cls_qk,
            }

            if (i + 1) % 50 == 0 or (i + 1) == n:
                print(f"  {i + 1}/{n} timestamps processed", flush=True)

    if n_skipped_unconfirmed:
        print(
            f"Skipped {n_skipped_unconfirmed} pre-2018 timestamp(s) with no per-AR-confirmed "
            f"label in {CONFIRMED_LABELS_CSV}."
        )

    if args.output_name is not None:
        out_name = args.output_name
    elif len(results) == 1:
        (only_timestamp,) = results.keys()
        out_name = f"{only_timestamp}_{args.mode}_attention.pt"
    elif args.index_dir is not None:
        out_name = f"{args.mode}_attention_{Path(args.index_dir).name}.pt"
    else:
        out_name = f"{args.mode}_attention.pt"
    out_path = out_dir / out_name
    torch.save(results, out_path)
    print(f"Saved attention for {len(results)} timestamps to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

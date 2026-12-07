"""Render one evaluation/plot_attention.py-style frame per row of a timestamp CSV.

The CSV must have a `ts_str` column (yyyymmdd_hhmm, minutes assumed 00), e.g. the
output of sampling data/index_files/aggregate_flare_24h_lookahead_per_AR_confirmed/*.csv.
Any other columns (e.g. `label`) are ignored -- the ground-truth label used in each
plot title comes from the attention entry itself, not the CSV.

Each row's PNG is saved to <run_dir>/attention/<timestamp>_<channel>_attention.png,
the same default location evaluation/plot_attention.py uses for a single timestamp.
Rows that fail to load (missing attention entry, missing AR/image files, ...) are
skipped and logged rather than aborting the whole batch.

Example
-------
    uv run python evaluation/plot_attention_from_csv.py \\
        --run_dir $BZ_EXPERIMENTS_ROOT/.../flare_MIL_.../ \\
        --csv evaluation/sample_2017_timestamps.csv --channel hmi_m
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.plot_attention import (  # noqa: E402
    DEFAULT_FLARE_CATALOG,
    FLARE_CATALOG_CUTOFF,
    RAW_PER_AR_CATALOG,
    _find_attention_entry,
    _load_flare_catalog,
    _load_raw_per_ar_catalog,
    load_attention,
    load_frame_inputs,
    render_attention_plot,
)
from surya.utils.visualization_utils import str_to_datetime  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="Run dir containing attention/val_attention.pt and train_settings.yaml")
    parser.add_argument("--csv", required=True, help="CSV with a ts_str column (yyyymmdd_hhmm)")
    parser.add_argument("--channel", default="hmi_m")
    parser.add_argument("--layer", type=int, default=None, help="Self-attn layer index to show (default: mean over all layers)")
    parser.add_argument("--head", type=int, default=None, help="Self-attn head index to show (default: mean over all heads)")
    parser.add_argument(
        "--flare_catalog", default=str(DEFAULT_FLARE_CATALOG),
        help="CSV of pre-2018 M+ class per-AR flares CONFIRMED against the global catalog, "
             "used to label each AR box with its next-24h flare outcome.",
    )
    parser.add_argument("--output_dir", default=None, help="Where PNGs are written (default: <run_dir>/attention)")
    parser.add_argument("--sanity_check", action="store_true", help="Re-derive AR order via AggregateARDataset for every frame (slow)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "attention"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamps = pd.read_csv(args.csv)["ts_str"].astype(str).tolist()

    attention = load_attention(run_dir)
    flare_catalog_df = _load_flare_catalog(Path(args.flare_catalog))
    raw_flare_catalog_df = _load_raw_per_ar_catalog(RAW_PER_AR_CATALOG)

    n_ok, n_skipped = 0, 0
    for ts_str in timestamps:
        try:
            if pd.Timestamp(str_to_datetime(ts_str)) >= FLARE_CATALOG_CUTOFF:
                print(f"[{ts_str}] on/after {FLARE_CATALOG_CUTOFF.date()} — flare-outcome annotations skipped.")

            timestamp_key, entry = _find_attention_entry(attention, ts_str)
            frame = load_frame_inputs(
                run_dir=run_dir,
                timestamp_key=timestamp_key,
                entry=entry,
                timestamp_str=ts_str,
                channel=args.channel,
                layer=args.layer,
                head=args.head,
                flare_catalog_df=flare_catalog_df,
                run_sanity_check=args.sanity_check,
                raw_flare_catalog_df=raw_flare_catalog_df,
            )
            out_path = output_dir / f"{ts_str}_{args.channel}_attention_fixed_norm.png"
            render_attention_plot(
                image_data=frame["image_data"],
                channel=args.channel,
                boxes=frame["boxes"],
                values=frame["values"],
                value_label=frame["value_label"],
                entry=frame["entry"],
                flare_labels=frame["flare_labels"],
                timestamp_key=frame["timestamp_key"],
                out_path=out_path,
                norm_mode = "fixed_factor"
            )
            print(f"[{ts_str}] saved -> {out_path}")
            out_path = output_dir / f"{ts_str}_{args.channel}_attention_sequence_max.png"
            render_attention_plot(
                image_data=frame["image_data"],
                channel=args.channel,
                boxes=frame["boxes"],
                values=frame["values"],
                value_label=frame["value_label"],
                entry=frame["entry"],
                flare_labels=frame["flare_labels"],
                timestamp_key=frame["timestamp_key"],
                out_path=out_path,
                norm_mode = "sequence_max",
            )
            print(f"[{ts_str}] saved -> {out_path}")
            n_ok += 1
        except Exception as exc:  # noqa: BLE001 - report and skip this row, don't kill the batch
            print(f"[{ts_str}] SKIPPED: {exc}")
            n_skipped += 1

    print(f"Done: {n_ok} saved, {n_skipped} skipped (of {len(timestamps)}).")
    return 0 if n_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

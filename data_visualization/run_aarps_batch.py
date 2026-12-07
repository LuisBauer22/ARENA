"""
run_aarps_batch.py  –  Batch AARP extraction over a month range
----------------------------------------------------------------
Iterates over every hourly SDO timestamp between a start and end month,
calls get_aarps_opt.extract_aarps_for_timestamp() for each, and
parallelises across timestamps using a multiprocessing pool.

Worker processes are completely silent — all their stdout/stderr is
suppressed. Only the main process prints progress updates. Workers print
a single done/fail line after their timestamp completes (written directly
to the original stdout so it doesn't get suppressed).

Usage
-----
    uv run python AARPs/run_aarps_batch.py --start 201406 --end 201406
    uv run python AARPs/run_aarps_batch.py --start 201001 --end 202412 -j 8
    uv run python AARPs/run_aarps_batch.py --start 201406 --end 201406 \\
        --sharp_nums 4186 4187 -o /scratch/aarps

Arguments
---------
  --start   YYYYMM    First month to process (inclusive, min 201005)
  --end     YYYYMM    Last  month to process (inclusive, max 202412)
  -j, --workers       Number of parallel worker processes (default: CPU count)
  -o, --output        Root output directory
  --sharp_nums        Optional list of HARP numbers to restrict extraction
  --max_sharps        Safety cap on SHARPs per timestamp (default: 50)
  --skip_existing     Skip timestamps whose output directory already exists
"""

import argparse
import contextlib
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

# from datetime import datetime
from pathlib import Path

from surya.utils.visualization_utils import (
    SDO_BASE,
    # nc_path_for_dt,
    str_to_datetime,
)
from AARPs.get_aarps_opt import DEFAULT_OUTPUT_DIR, extract_aarps_for_timestamp


# ---------------------------------------------------------------------------
# Month / timestamp enumeration
# ---------------------------------------------------------------------------


def _iter_months(start_ym: str, end_ym: str):
    """Yield (year, month) int pairs from start_ym to end_ym inclusive."""
    sy, sm = int(start_ym[:4]), int(start_ym[4:])
    ey, em = int(end_ym[:4]), int(end_ym[4:])
    y, m = sy, sm
    while (y, m) <= (ey, em):
        yield y, m
        m += 1
        if m > 12:
            m, y = 1, y + 1


def _find_timestamps_in_month(year: int, month: int) -> list[str]:
    """Return sorted list of '%Y%m%d_%H%M' strings for existing NC files."""
    month_dir = Path(SDO_BASE) / f"{year:04d}" / f"{month:02d}"
    if not month_dir.exists():
        return []
    timestamps = []
    for nc_file in sorted(month_dir.glob("*.nc")):
        stem = nc_file.stem  # e.g. "20140611_0000"
        try:
            str_to_datetime(stem)  # validate format
            timestamps.append(stem)
        except ValueError:
            pass
    return timestamps


def _output_exists(timestamp_str: str, output_dir: Path) -> bool:
    """True if the per-year/month output sub-directory already has any .h5 files."""
    dt = str_to_datetime(timestamp_str)
    sub = output_dir / dt.strftime("%Y") / dt.strftime("%m")
    return sub.exists() and any(sub.rglob(f"*_{timestamp_str}.h5"))


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


def _worker_init() -> None:
    """Pool initializer: disable HDF5 file locking before h5py is first used.

    Multiple workers writing different .h5 files in the same directory can
    trigger POSIX advisory-lock conflicts on some filesystems. Setting this
    env-var tells the HDF5 library to skip locking entirely.
    """
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


def _worker(args: tuple) -> tuple[str, bool, int, str]:
    """Run extraction for one timestamp, swallowing all output.

    Returns (timestamp_str, success, n_saved, error_or_empty).
    The final status line is printed directly to fd-1 (original stdout)
    so it is always visible regardless of redirects.
    """
    timestamp_str, sharp_nums, output_dir, max_sharps = args

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            n = extract_aarps_for_timestamp(
                timestamp_str=timestamp_str,
                sharp_nums=sharp_nums,
                output_dir=output_dir,
                max_sharps=max_sharps,
            )
        return timestamp_str, True, n, ""
    except Exception as exc:
        return timestamp_str, False, 0, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch AARP extraction over a range of months.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  uv run python AARPs/run_aarps_batch.py --start 201406 --end 201406\n"
            "  uv run python AARPs/run_aarps_batch.py --start 201001 --end 202412 -j 16\n"
        ),
    )
    parser.add_argument(
        "--start",
        "-s",
        required=True,
        metavar="YYYYMM",
        help="First month to process (e.g. 201406)",
    )
    parser.add_argument(
        "--end",
        "-e",
        required=True,
        metavar="YYYYMM",
        help="Last month to process  (e.g. 202412)",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=os.cpu_count(),
        help="Parallel worker processes (default: all CPUs)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Root output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--sharp_nums",
        "-sn",
        nargs="+",
        type=int,
        default=None,
        metavar="HARP",
        help="Restrict to these HARP numbers",
    )
    parser.add_argument(
        "--max_sharps",
        type=int,
        default=50,
        help="Max SHARPs per timestamp (default: 50)",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip timestamps that already have output .h5 files",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    # ── Validate month range ──────────────────────────────────────────────
    for label, val in [("--start", args.start), ("--end", args.end)]:
        if len(val) != 6 or not val.isdigit():
            print(f"Error: {label} must be YYYYMM (e.g. 201406), got '{val}'")
            sys.exit(1)
    if args.start > args.end:
        print("Error: --start must be ≤ --end")
        sys.exit(1)

    output_dir = Path(args.output)
    workers = max(1, args.workers)

    # ── Collect all timestamps ────────────────────────────────────────────
    print(f"Scanning SDO directory for timestamps from {args.start} to {args.end} …")
    all_timestamps: list[str] = []
    for y, m in _iter_months(args.start, args.end):
        ts_list = _find_timestamps_in_month(y, m)
        if args.skip_existing:
            ts_list = [ts for ts in ts_list if not _output_exists(ts, output_dir)]
        all_timestamps.extend(ts_list)
        print(f"  {y:04d}-{m:02d}: {len(ts_list)} timestamp(s)")

    total = len(all_timestamps)
    if total == 0:
        print("No timestamps found — nothing to do.")
        return

    print(f"\nTotal: {total} timestamp(s) to process with {workers} worker(s).\n")

    # ── Submit all to pool ────────────────────────────────────────────────
    worker_args = [
        (ts, args.sharp_nums, str(output_dir), args.max_sharps) for ts in all_timestamps
    ]

    n_done = n_ok = n_fail = n_sharps_total = 0

    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
            futures = {pool.submit(_worker, a): a[0] for a in worker_args}
            for fut in as_completed(futures):
                ts, ok, n_saved, err = fut.result()
                n_done += 1
                if ok:
                    n_ok += 1
                    n_sharps_total += n_saved
                    print(
                        f"[{n_done:>{len(str(total))}}/{total}] OK   {ts}  "
                        f"({n_saved} SHARP(s) saved)"
                    )
                else:
                    n_fail += 1
                    print(f"[{n_done:>{len(str(total))}}/{total}] FAIL {ts}  {err}")
    except KeyboardInterrupt:
        print("\nInterrupted — shutting down pool.")

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(
        f"Finished: {n_ok} OK, {n_fail} failed, {n_sharps_total} SHARP cutouts saved."
    )
    print(f"Output root: {output_dir}")


if __name__ == "__main__":
    main()

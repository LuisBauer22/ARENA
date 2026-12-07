"""
consolidate_aarps.py  –  Merge per-SHARP AARP files into per-timestamp files
-----------------------------------------------------------------------------
Reads the per-SHARP layout produced by get_aarps_opt / run_aarps_batch and
rewrites it so that one output file contains all SHARPs active at that moment.

Input layout:
    <input_dir>/<year>/<month>/<sharp_id>/SHARP_<sharp_id>_<timestamp>.h5
        datasets: aia131, aia171, aia304, hmi_bx, hmi_by, hmi_bz, hmi_m
        file attrs: all SHARP metadata (HARPNUM, T_REC, centroid_x/y,
                    x1/x2/y1/y2, x1_pad/x2_pad/y1_pad/y2_pad, ...)

Output layout:
    <output_dir>/<year>/<month>/<timestamp>.h5
        attrs:    timestamp (str), n_sharps (int)
        sharp_<id>/        (one group per SHARP, sorted by id)
            datasets: aia131, aia171, ... (gzip-4, copied from source)
            attrs:    all metadata from the source file

Two-phase execution
-------------------
  Phase 1 – SCAN:  Walk the input tree month-by-month and write one index CSV
                   per month to <index_dir>/YYYYMM.csv.  Already-written index
                   files are reused on re-runs (use --rescan to force refresh).
  Phase 2 – MERGE: Read each month's index CSV and submit work to the process
                   pool.  Memory is bounded to roughly one month at a time.

Usage
-----
    uv run python data_visualization/consolidate_aarps.py --start 201406 --end 201406
    uv run python data_visualization/consolidate_aarps.py --start 201001 --end 202412 -j 64
    uv run python data_visualization/consolidate_aarps.py --start 201001 --end 202412 \\
        -i $BZ_DATA_ROOT/AARPs -o $BZ_DATA_ROOT/AARPs_by_timestamp

    # Only build index files, don't merge yet:
    uv run python data_visualization/consolidate_aarps.py --start 201001 --end 202412 --scan-only

    # Re-scan a month even if its index already exists:
    uv run python data_visualization/consolidate_aarps.py --start 201406 --end 201406 --rescan

Arguments
---------
  --start   YYYYMM    First month to process (inclusive)
  --end     YYYYMM    Last  month to process  (inclusive)
  -i        Root input  directory  (default: $BZ_DATA_ROOT/AARPs)
  -o        Root output directory  (default: $BZ_DATA_ROOT/AARPs_by_timestamp)
  --index-dir          Where to store per-month index CSVs
                       (default: <output_dir>/_index)
  -j        Parallel worker processes (default: CPU count - 1)
  --skip-existing      Skip timestamps whose output .h5 already exists
  --scan-only          Only build index CSVs, do not merge
  --rescan             Re-scan months even if their index CSV already exists
"""

import argparse
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
from dataloader.paths import DATA_ROOT

DEFAULT_INPUT_DIR  = str(DATA_ROOT / "AARPs")
DEFAULT_OUTPUT_DIR = str(DATA_ROOT / "AARPs_by_timestamp")

# SHARP_<sharp_id>_<YYYYMMDD_HHMM>.h5
_FILE_RE = re.compile(r"^SHARP_(\d+)_(\d{8}_\d{4})\.h5$")

# Index CSV format (tab-separated):  timestamp_str \t path1|path2|...
_SEP_COL = "\t"
_SEP_PATH = "|"


# ---------------------------------------------------------------------------
# Month / timestamp enumeration
# ---------------------------------------------------------------------------

def _iter_months(start_ym: str, end_ym: str):
    sy, sm = int(start_ym[:4]), int(start_ym[4:])
    ey, em = int(end_ym[:4]), int(end_ym[4:])
    y, m = sy, sm
    while (y, m) <= (ey, em):
        yield y, m
        m += 1
        if m > 12:
            m, y = 1, y + 1


def _collect_timestamps(root: Path, year: int, month: int) -> dict[str, list[str]]:
    """
    Scan one month directory using os.scandir (fewer syscalls than glob on Lustre).
    Returns {timestamp_str: [abs_path_str, ...]} sorted by sharp_id within each ts.
    """
    month_dir = root / f"{year:04d}" / f"{month:02d}"
    if not month_dir.exists():
        return {}

    groups: dict[str, list[tuple[int, str]]] = defaultdict(list)

    try:
        sharp_entries = sorted(os.scandir(month_dir), key=lambda e: e.name)
    except PermissionError:
        return {}

    for sharp_entry in sharp_entries:
        if not sharp_entry.is_dir():
            continue
        try:
            file_entries = os.scandir(sharp_entry.path)
        except PermissionError:
            continue
        for fe in file_entries:
            if not fe.is_file():
                continue
            m = _FILE_RE.match(fe.name)
            if m:
                sharp_id = int(m.group(1))
                ts       = m.group(2)
                groups[ts].append((sharp_id, fe.path))

    # Sort by sharp_id for reproducibility; return plain strings
    return {
        ts: [p for _, p in sorted(entries)]
        for ts, entries in groups.items()
    }


def _output_path(timestamp_str: str, output_dir: Path) -> str:
    year  = timestamp_str[:4]
    month = timestamp_str[4:6]
    return str(output_dir / year / month / f"{timestamp_str}.h5")


# ---------------------------------------------------------------------------
# Per-month index CSV  (scan phase)
# ---------------------------------------------------------------------------

def _index_path(index_dir: Path, year: int, month: int) -> Path:
    return index_dir / f"{year:04d}{month:02d}.csv"


def _write_index(index_file: Path, ts_map: dict[str, list[str]]) -> int:
    """Write {timestamp: [paths]} to a tab/pipe-delimited CSV. Returns row count."""
    index_file.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with open(index_file, "w") as fh:
        for ts, paths in sorted(ts_map.items()):
            fh.write(ts + _SEP_COL + _SEP_PATH.join(paths) + "\n")
            rows += 1
    return rows


def _read_index(index_file: Path) -> list[tuple[str, list[str]]]:
    """Read index CSV; return [(timestamp_str, [path, ...]), ...]."""
    rows = []
    with open(index_file) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            ts, paths_str = line.split(_SEP_COL, 1)
            rows.append((ts, paths_str.split(_SEP_PATH)))
    return rows


# ---------------------------------------------------------------------------
# Worker (merge phase)
# ---------------------------------------------------------------------------

def _worker_init() -> None:
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


def _consolidate_timestamp(args: tuple) -> tuple[str, bool, int, str]:
    """
    Read all per-SHARP h5 files for one timestamp and write a single output file.
    Returns (timestamp_str, success, n_sharps_written, error_message).
    """
    timestamp_str, src_paths, out_path_str = args
    out_path = Path(out_path_str)

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)

        n_written = 0
        with h5py.File(out_path, "w") as dst:
            dst.attrs["timestamp"] = timestamp_str

            for src_path_str in src_paths:
                src_path = Path(src_path_str)
                m = _FILE_RE.match(src_path.name)
                if m is None:
                    continue
                sharp_id = int(m.group(1))

                try:
                    with h5py.File(src_path, "r") as src:
                        grp = dst.create_group(f"sharp_{sharp_id}")

                        for ds_name in src.keys():
                            src.copy(ds_name, grp, name=ds_name)

                        for key, val in src.attrs.items():
                            try:
                                grp.attrs[key] = val
                            except (TypeError, ValueError):
                                grp.attrs[key] = str(val)

                        n_written += 1

                except Exception as exc:
                    sys.stderr.write(
                        f"  WARN  {src_path.name}: {type(exc).__name__}: {exc}\n"
                    )

            dst.attrs["n_sharps"] = n_written

        if n_written == 0:
            out_path.unlink(missing_ok=True)
            return timestamp_str, False, 0, "no valid SHARPs written"

        return timestamp_str, True, n_written, ""

    except Exception as exc:
        out_path.unlink(missing_ok=True)
        return timestamp_str, False, 0, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Merge one month from its index file
# ---------------------------------------------------------------------------

def _merge_month(
    index_file: Path,
    output_dir: Path,
    pool: ProcessPoolExecutor,
    skip_existing: bool,
    year: int,
    month: int,
    global_done: list,      # mutable counter [n_done, n_ok, n_fail, n_sharps]
    global_total: int,
) -> None:
    rows = _read_index(index_file)

    work_items = []
    n_skipped = 0
    for ts, paths in rows:
        out = _output_path(ts, output_dir)
        if skip_existing and Path(out).exists():
            n_skipped += 1
            continue
        work_items.append((ts, paths, out))

    n_queued = len(work_items)
    print(f"  {year:04d}-{month:02d}: {n_queued} queued"
          + (f"  ({n_skipped} skipped)" if n_skipped else ""))

    if not work_items:
        return

    futures = {pool.submit(_consolidate_timestamp, item): item[0]
               for item in work_items}
    width = len(str(global_total))

    for fut in as_completed(futures):
        ts, ok, n_sharps, err = fut.result()
        global_done[0] += 1
        if ok:
            global_done[1] += 1
            global_done[3] += n_sharps
            print(f"  [{global_done[0]:>{width}}/{global_total}] OK   {ts}  ({n_sharps} SHARPs)")
        else:
            global_done[2] += 1
            print(f"  [{global_done[0]:>{width}}/{global_total}] FAIL {ts}  {err}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Consolidate per-SHARP AARP files into per-timestamp files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  uv run python data_visualization/consolidate_aarps.py "
            "--start 201406 --end 201406\n"
            "  uv run python data_visualization/consolidate_aarps.py "
            "--start 201001 --end 202412 -j 64\n"
        ),
    )
    p.add_argument("--start", "-s", default = "201001", metavar="YYYYMM")
    p.add_argument("--end",   "-e", default = "202412", metavar="YYYYMM")
    p.add_argument("-i", "--input",  default=DEFAULT_INPUT_DIR,
                   help=f"Root input directory  (default: {DEFAULT_INPUT_DIR})")
    p.add_argument("-o", "--output", default=DEFAULT_OUTPUT_DIR,
                   help=f"Root output directory (default: {DEFAULT_OUTPUT_DIR})")
    p.add_argument("--index-dir", default=None,
                   help="Directory for per-month index CSVs "
                        "(default: <output_dir>/_index)")
    p.add_argument("-j", "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="Parallel worker processes (default: CPU count - 1)")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip timestamps whose output .h5 already exists")
    p.add_argument("--scan-only", action="store_true",
                   help="Only build index CSVs, do not merge HDF5 files")
    p.add_argument("--rescan", action="store_true",
                   help="Re-scan months even if their index CSV already exists")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    for label, val in [("--start", args.start), ("--end", args.end)]:
        if len(val) != 6 or not val.isdigit():
            print(f"Error: {label} must be YYYYMM, got '{val}'")
            sys.exit(1)
    if args.start > args.end:
        print("Error: --start must be ≤ --end")
        sys.exit(1)

    input_dir  = Path(args.input)
    output_dir = Path(args.output)
    index_dir  = Path(args.index_dir) if args.index_dir else output_dir / "_index"
    workers    = max(1, args.workers)

    months = list(_iter_months(args.start, args.end))

    # ── Phase 1: Scan ────────────────────────────────────────────────────────
    print(f"\n=== PHASE 1: SCAN  ({len(months)} months) ===")
    print(f"Index directory: {index_dir}\n")

    index_files: list[tuple[int, int, Path]] = []   # (year, month, path)
    for y, m in months:
        idx = _index_path(index_dir, y, m)
        if idx.exists() and not args.rescan:
            # Count rows without loading paths into memory
            n_rows = sum(1 for line in open(idx) if line.strip())
            print(f"  {y:04d}-{m:02d}: index already exists  ({n_rows} timestamps)")
            index_files.append((y, m, idx))
            continue

        print(f"  {y:04d}-{m:02d}: scanning … ", end="", flush=True)
        ts_map = _collect_timestamps(input_dir, y, m)

        if not ts_map:
            print("(empty, skipped)")
            continue

        n = _write_index(idx, ts_map)
        print(f"{n} timestamps → {idx.name}")
        del ts_map          # free memory immediately
        index_files.append((y, m, idx))

    if args.scan_only:
        print("\nScan complete (--scan-only). Exiting.")
        return

    # ── Phase 2: Count total work items (cheap: just count CSV lines) ────────
    print(f"\n=== PHASE 2: COUNT ===")
    grand_total = 0
    for y, m, idx in index_files:
        month_total = sum(1 for line in open(idx) if line.strip())
        grand_total += month_total

    if grand_total == 0:
        print("Nothing to do.")
        return

    # If skip_existing, subtract already-done outputs (quick check)
    if args.skip_existing:
        n_already = 0
        for y, m, idx in index_files:
            for ts, _ in _read_index(idx):
                if Path(_output_path(ts, output_dir)).exists():
                    n_already += 1
        grand_total_queue = grand_total - n_already
        print(f"Total timestamps: {grand_total}  "
              f"({n_already} already done, {grand_total_queue} to process)")
        grand_total = grand_total_queue
    else:
        print(f"Total timestamps to process: {grand_total}")

    if grand_total == 0:
        print("Nothing to do (all outputs already exist).")
        return

    # ── Phase 3: Merge ───────────────────────────────────────────────────────
    print(f"\n=== PHASE 3: MERGE  ({workers} workers) ===\n")

    # [n_done, n_ok, n_fail, n_sharps_total]
    counters = [0, 0, 0, 0]

    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
            for y, m, idx in index_files:
                _merge_month(
                    index_file=idx,
                    output_dir=output_dir,
                    pool=pool,
                    skip_existing=args.skip_existing,
                    year=y,
                    month=m,
                    global_done=counters,
                    global_total=grand_total,
                )
    except KeyboardInterrupt:
        print("\nInterrupted.")

    # ── Summary ───────────────────────────────────────────────────────────────
    n_done, n_ok, n_fail, n_sharps = counters
    print(f"\n{'='*60}")
    print(f"Finished: {n_ok} OK, {n_fail} failed, {n_sharps} total SHARPs merged.")
    print(f"Output root: {output_dir}")
    print(f"Index  root: {index_dir}")


if __name__ == "__main__":
    main()

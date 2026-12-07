"""
count_sharp_files.py
--------------------
Count SHARP .h5 files inside an AARP database over a monthly time range.

Expected directory structure (recursive within each month):
    <root>/<YYYY>/<MM>/.../SHARP_<harp_num>_<timestamp>.h5

Examples
--------
    uv run python data_visualization/count_sharp_files.py \
        --start 05/2010 --end 12/2018 --root $BZ_DATA_ROOT/AARPs

    uv run python data_visualization/count_sharp_files.py \
        --range 05/2010-12/2018 --root $BZ_DATA_ROOT/AARPs --details
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from dataloader.paths import DATA_ROOT


DEFAULT_ROOT = str(DATA_ROOT / "AARPs")


@dataclass(frozen=True, order=True)
class YearMonth:
    year: int
    month: int

    def __str__(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    def to_dir_parts(self) -> tuple[str, str]:
        return f"{self.year:04d}", f"{self.month:02d}"


def parse_year_month(value: str) -> YearMonth:
    """Parse month strings: MM/YYYY, YYYY-MM, YYYY/MM, YYYYMM."""
    raw = value.strip()

    m = re.fullmatch(r"(\d{2})/(\d{4})", raw)
    if m:
        month, year = int(m.group(1)), int(m.group(2))
    else:
        m = re.fullmatch(r"(\d{4})[-/]?(\d{2})", raw)
        if not m:
            raise argparse.ArgumentTypeError(
                f"Invalid month format '{value}'. Use MM/YYYY, YYYY-MM, YYYY/MM, or YYYYMM."
            )
        year, month = int(m.group(1)), int(m.group(2))

    if not 1 <= month <= 12:
        raise argparse.ArgumentTypeError(
            f"Invalid month in '{value}': {month}. Must be 01-12."
        )

    return YearMonth(year=year, month=month)


def parse_range(value: str) -> tuple[YearMonth, YearMonth]:
    """Parse a range like MM/YYYY-MM/YYYY or YYYYMM-YYYYMM."""
    parts = value.split("-")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            "Range must be '<start>-<end>', e.g. 05/2010-12/2018 or 201005-201812."
        )

    start = parse_year_month(parts[0])
    end = parse_year_month(parts[1])
    if start > end:
        raise argparse.ArgumentTypeError(
            f"Start month {start} is after end month {end}."
        )

    return start, end


def iter_months(start: YearMonth, end: YearMonth):
    """Yield YearMonth from start to end (inclusive)."""
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield YearMonth(y, m)
        m += 1
        if m > 12:
            m = 1
            y += 1


def _extract_harp_number(file_name: str) -> int | None:
    """Extract HARP number from SHARP_<harp>_<timestamp>.h5 file names."""
    m = re.match(r"^SHARP_(\d+)_\d{8}_\d{4}\.h5$", file_name)
    if m:
        return int(m.group(1))

    m = re.match(r"^SHARP_(\d+)_", file_name)
    if m:
        return int(m.group(1))

    return None


def count_month(root: Path, ym: YearMonth) -> tuple[int, int, Path, bool]:
    """Count SHARP files for one month.

    Returns (file_count, unique_harp_count, month_dir, month_dir_exists).
    """
    year_str, month_str = ym.to_dir_parts()
    month_dir = root / year_str / month_str

    if not month_dir.exists() or not month_dir.is_dir():
        return 0, 0, month_dir, False

    files = sorted(month_dir.rglob("SHARP_*.h5"))
    harp_ids: set[int] = set()
    for fp in files:
        hid = _extract_harp_number(fp.name)
        if hid is not None:
            harp_ids.add(hid)

    return len(files), len(harp_ids), month_dir, True


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Count SHARP .h5 files across a monthly range in an AARP directory tree.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  uv run python data_visualization/count_sharp_files.py "
            "--start 05/2010 --end 12/2018 --root $BZ_DATA_ROOT/AARPs\n"
            "  uv run python data_visualization/count_sharp_files.py "
            "--range 201005-201812 --root $BZ_DATA_ROOT/AARPs --details\n"
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(DEFAULT_ROOT),
        help=f"AARP root directory (default: {DEFAULT_ROOT})",
    )

    parser.add_argument(
        "--range",
        dest="range_str",
        type=str,
        default=None,
        help="Range as <start>-<end>, e.g. 05/2010-12/2018 or 201005-201812.",
    )
    parser.add_argument(
        "--start", type=str, default=None, help="Start month, e.g. 05/2010 or 201005."
    )
    parser.add_argument(
        "--end", type=str, default=None, help="End month, e.g. 12/2018 or 201812."
    )
    parser.add_argument(
        "--details",
        action="store_true",
        help="Show existing month directory path and unique HARP counts for each month.",
    )
    return parser


def _resolve_range(args: argparse.Namespace) -> tuple[YearMonth, YearMonth]:
    if args.range_str:
        if args.start or args.end:
            raise ValueError("Use either --range or --start/--end, not both.")
        return parse_range(args.range_str)

    if not args.start or not args.end:
        raise ValueError("Provide either --range or both --start and --end.")

    start = parse_year_month(args.start)
    end = parse_year_month(args.end)
    if start > end:
        raise ValueError(f"Start month {start} is after end month {end}.")
    return start, end


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    try:
        start, end = _resolve_range(args)
    except ValueError as exc:
        parser.error(str(exc))

    root = args.root
    if not root.exists() or not root.is_dir():
        parser.error(f"Root directory does not exist or is not a directory: {root}")

    total_files = 0
    total_existing_month_dirs = 0
    months = list(iter_months(start, end))

    print(f"Scanning root: {root}")
    print(f"Range: {start} -> {end} ({len(months)} month(s))\n")

    print("Per-month SHARP file counts")
    print("---------------------------")
    for ym in months:
        file_count, unique_harps, month_dir, exists = count_month(root, ym)
        total_files += file_count
        total_existing_month_dirs += int(exists)

        line = f"{ym}: {file_count} file(s)"
        if args.details:
            line += f" | unique HARP IDs: {unique_harps}"
            if exists:
                line += f" | dir: {month_dir}"
            else:
                line += " | dir: <missing>"
        print(line)

    print("\nSummary")
    print("-------")
    print(f"Total SHARP files: {total_files}")
    print(f"Months requested: {len(months)}")
    print(f"Existing month directories: {total_existing_month_dirs}")


if __name__ == "__main__":
    main()

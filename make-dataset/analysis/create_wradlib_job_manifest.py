#!/usr/bin/env python3
"""Generate a job manifest covering all regions and dates for wradlib corrections.

The manifest is a CSV-like text file without header where each line contains::

    REGION_CODE,START_ISO,END_ISO

By default the script scans ``xrain_data`` for ``composite_cx_*`` directories,
infers the region code (``<AREA>001``), and splits the requested time-span
into daily chunks (start inclusive, end exclusive).

Example::

    python3 analysis/create_wradlib_job_manifest.py \
        --start-date 2025-06-01 \
        --end-date 2025-09-10 \
        --output analysis/wradlib_job_manifest.csv
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Iterable, List, Tuple


def daterange(start: date, end: date) -> Iterable[date]:
    cur = start
    while cur <= end:
        yield cur
        cur += timedelta(days=1)


def discover_regions(xrain_root: Path) -> List[Tuple[str, Path]]:
    regions: List[Tuple[str, Path]] = []
    for subdir in sorted(xrain_root.glob("composite_cx_*")):
        if not subdir.is_dir():
            continue
        area = subdir.name.split("composite_cx_")[-1]
        region_code = f"{area}001"
        regions.append((region_code, subdir))
    if not regions:
        raise RuntimeError(f"No composite_cx_* directories found under {xrain_root}")
    return regions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xrain-root", type=Path, default=Path("xrain_data"), help="Root directory containing composite_cx_* folders")
    parser.add_argument("--start-date", type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(), required=True)
    parser.add_argument("--end-date", type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(), required=True)
    parser.add_argument("--output", type=Path, default=Path("analysis/wradlib_job_manifest.csv"))
    parser.add_argument("--start-minute", type=int, default=10, help="Minute offset for the start of each 10-minute accumulation")
    parser.add_argument("--chunk-days", type=int, default=1, help="Number of days per chunk")

    args = parser.parse_args()

    if args.end_date < args.start_date:
        raise ValueError("end-date must be greater than or equal to start-date")

    regions = discover_regions(args.xrain_root)

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    start_offset = timedelta(minutes=args.start_minute)
    chunk_span = timedelta(days=args.chunk_days)

    lines: List[str] = []

    for region_code, _ in regions:
        current_start = args.start_date
        while current_start <= args.end_date:
            chunk_start_date = current_start
            chunk_end_date = min(args.end_date + timedelta(days=1), current_start + chunk_span)

            start_dt = datetime.combine(chunk_start_date, time(hour=0, minute=0)) + start_offset
            end_dt_base = datetime.combine(chunk_end_date, time(hour=0, minute=0))
            end_dt = end_dt_base  # already the exclusive bound for daterange

            lines.append(
                ",".join(
                    [
                        region_code,
                        start_dt.isoformat(timespec="minutes"),
                        end_dt.isoformat(timespec="minutes"),
                    ]
                )
            )

            current_start += chunk_span

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} job entries to {output_path}")


if __name__ == "__main__":
    main()

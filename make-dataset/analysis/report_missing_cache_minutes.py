#!/usr/bin/env python3
"""Scan the XRAIN cache and list minute composites missing for manifest entries."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, Tuple

CACHE_SUBDIR = Path("XRAIN/composite_cx")
FILENAME_TEMPLATE = "{region}-{timestamp}-G000-EL000000.gz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("analysis/wradlib_job_manifest.csv"),
        help="CSV manifest with region,start,end columns.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("analysis/xrain_cache"),
        help="Root directory containing the cached XRAIN composites.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis/missing_xrain_minutes.csv"),
        help="Destination CSV for missing minute entries.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("analysis/missing_xrain_minutes_summary.csv"),
        help="Destination CSV for per-region summary.",
    )
    return parser.parse_args()


def iter_manifest(manifest_path: Path) -> Iterable[Tuple[str, datetime, datetime]]:
    with manifest_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row:
                continue
            try:
                region, start_iso, end_iso = row
            except ValueError:
                continue
            yield region.strip(), datetime.fromisoformat(start_iso.strip()), datetime.fromisoformat(end_iso.strip())


def minute_path(cache_root: Path, region: str, dt: datetime) -> Path:
    subdir = dt.strftime("%Y/%m/%d/%H")
    filename = FILENAME_TEMPLATE.format(region=region, timestamp=dt.strftime("%Y%m%d-%H%M"))
    return cache_root / CACHE_SUBDIR / region / subdir / filename


def main() -> None:
    args = parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")
    if not args.cache_dir.exists():
        raise FileNotFoundError(f"Cache directory not found: {args.cache_dir}")

    seen: Dict[Tuple[str, datetime], bool] = {}
    missing: Dict[str, list[datetime]] = defaultdict(list)

    ten_minutes = timedelta(minutes=10)
    one_minute = timedelta(minutes=1)

    for region, start, end in iter_manifest(args.manifest):
        current = start
        while current < end:
            for offset in range(9, -1, -1):
                minute_dt = current - offset * one_minute
                key = (region, minute_dt)
                if key in seen:
                    continue
                path = minute_path(args.cache_dir, region, minute_dt)
                exists = path.exists()
                seen[key] = exists
                if not exists:
                    missing[region].append(minute_dt)
            current += ten_minutes

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["region", "minute", "cache_path"])
        total = 0
        for region in sorted(missing):
            for dt in sorted(missing[region]):
                path = minute_path(args.cache_dir, region, dt)
                writer.writerow([region, dt.isoformat(timespec="minutes"), path.as_posix()])
                total += 1

    with args.summary_output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["region", "missing_count", "first_missing", "last_missing"])
        for region in sorted(missing):
            if missing[region]:
                sorted_minutes = sorted(missing[region])
                writer.writerow(
                    [
                        region,
                        len(sorted_minutes),
                        sorted_minutes[0].isoformat(timespec="minutes"),
                        sorted_minutes[-1].isoformat(timespec="minutes"),
                    ]
                )
            else:
                writer.writerow([region, 0, "", ""])

    print(
        "Identified {total} missing minute composites across {regions} regions. "
        "Detailed list: {detail} | Summary: {summary}".format(
            total=sum(len(v) for v in missing.values()),
            regions=len(missing),
            detail=args.output,
            summary=args.summary_output,
        )
    )


if __name__ == "__main__":
    main()

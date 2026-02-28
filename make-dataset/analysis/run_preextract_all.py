#!/usr/bin/env python3
"""Pre-extract XRAIN minute composites for all regions in parallel.

This helper script distributes the work of
:mod:`analysis.preextract_xrain_cache` across multiple workers so that each
region is processed concurrently.  Typical usage::

    python3 analysis/run_preextract_all.py \
        --xrain-root xrain_data \
        --cache-dir analysis/xrain_cache \
        --workers 6

The script prints per-region summaries once extraction is complete.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from preextract_xrain_cache import preextract_region


@dataclass
class RegionJob:
    region: str
    source_dir: Path


def discover_regions(xrain_root: Path) -> List[RegionJob]:
    jobs: List[RegionJob] = []
    for subdir in sorted(xrain_root.glob("composite_cx_*")):
        if not subdir.is_dir():
            continue
        area = subdir.name.split("composite_cx_")[-1]
        region_code = f"{area}001"
        jobs.append(RegionJob(region=region_code, source_dir=subdir))
    if not jobs:
        raise RuntimeError(f"No composite_cx_* directories found under {xrain_root}")
    return jobs


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xrain-root", type=Path, default=Path("xrain_data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("analysis/xrain_cache"))
    parser.add_argument("--tar-pattern", default="data_part_*.tar")
    parser.add_argument("--matching-date", default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--regions",
        default=None,
        help="Comma-separated list of region codes to process (defaults to all detected regions)",
    )
    return parser.parse_args(argv)


def run_job(job: RegionJob, cache_dir: Path, tar_pattern: str, match_prefix: Optional[str]) -> tuple[str, int, int, int]:
    archive_count, extracted, skipped = preextract_region(
        region=job.region,
        root=job.source_dir,
        cache_dir=cache_dir,
        tar_pattern=tar_pattern,
        match_prefix=match_prefix,
        progress=None,
    )
    return job.region, archive_count, extracted, skipped


def main() -> None:
    args = parse_args()
    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    match_prefix = args.matching_date.replace("-", "/") if args.matching_date else None

    jobs = discover_regions(args.xrain_root)
    if args.regions:
        wanted = {region.strip() for region in args.regions.split(",") if region.strip()}
        jobs = [job for job in jobs if job.region in wanted]
        if not jobs:
            raise RuntimeError(f"No matching regions found for filter: {wanted}")
    print(f"Discovered {len(jobs)} regions: {[job.region for job in jobs]}")

    results: List[tuple[str, int, int, int]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        future_map = {
            executor.submit(run_job, job, cache_dir, args.tar_pattern, match_prefix): job.region for job in jobs
        }
        for future in concurrent.futures.as_completed(future_map):
            region = future_map[future]
            try:
                result = future.result()
            except Exception as exc:  # pragma: no cover - logging only
                print(f"[ERROR] Region {region} failed: {exc}")
                continue
            results.append(result)
            print(
                f"[OK] {result[0]}: archives={result[1]} new_files={result[2]} already_cached={result[3]}"
            )

    print("\nSummary:")
    for region, archives, extracted, skipped in sorted(results):
        print(f"  {region}: archives={archives} new_files={extracted} already_cached={skipped}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Rebuild XRAIN minute cache by extracting all *.gz from tar archives.

This script scans all regional XRAIN tar archives under ``xrain_data/composite_cx_*``
and extracts every minute composite (``*.gz``) into the standardized cache layout
at ``analysis/xrain_cache/XRAIN/composite_cx/<REGION>/<YYYY>/<MM>/<DD>/<HH>/<filename>.gz``.

After running this script, ``XrainAggregator._ensure_minute_file`` will always find
composites in the cache without needing to fall back to tar extraction at runtime.

Usage::

    python3 analysis/rebuild_xrain_cache.py \
        --xrain-root xrain_data \
        --cache-dir analysis/xrain_cache \
        --regions HOKAIDO001 TOHOKU0001 KANTO00001 CYUGOKU001 KYUSYU0001 OKINAWA001
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import tarfile
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

_XRAIN_REGION_NORMALIZATION: Dict[str, str] = {
    "HOKAIDO001": "HOKAIDO001",
    "TOHOKU0001": "TOHOKU0001",
    "KANTO00001": "KANTO00001",
    "CYUGOKU001": "CYUGOKU001",
    "KYUSYU0001": "KYUSYU0001",
    "OKINAWA001": "OKINAWA001",
}

_XRAIN_DIR_NAME: Dict[str, str] = {
    "HOKAIDO001": "HOKAIDO",
    "TOHOKU0001": "TOHOKU",
    "KANTO00001": "KANTO",
    "CYUGOKU001": "CYUGOKU",
    "KYUSYU0001": "KYUSYU",
    "OKINAWA001": "OKINAWA",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild XRAIN minute cache from tar archives"
    )
    parser.add_argument(
        "--xrain-root",
        type=Path,
        default=Path("xrain_data"),
        help="Root directory containing composite_cx_<REGION> subdirectories (default: xrain_data)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("analysis/xrain_cache"),
        help="Output cache directory (default: analysis/xrain_cache)",
    )
    parser.add_argument(
        "--regions",
        nargs="+",
        default=list(_XRAIN_REGION_NORMALIZATION.keys()),
        help="List of region codes to process (default: all six)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List tar members without extracting",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers for tar extraction (default: 1)",
    )
    return parser.parse_args(argv)


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_minute_from_tar(
    tar_path: Path,
    cache_base: Path,
    region: str,
    dry_run: bool = False,
) -> Tuple[int, str]:
    """Extract all composite_cx minute files from a single tar archive.

    Returns a tuple of (number of files extracted, tar filename).
    """
    pattern = re.compile(
        rf"^XRAIN/composite_cx/{re.escape(region)}/(\d{{4}})/(\d{{2}})/(\d{{2}})/(\d{{2}})/"
        rf"({re.escape(region)}-\d{{8}}-\d{{4}}-G\d{{3}}-EL\d{{6}}\.gz)$"
    )

    extracted = 0
    try:
        with tarfile.open(tar_path, "r") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                match = pattern.match(member.name)
                if not match:
                    continue

                year, month, day, hour, filename = match.groups()
                target_dir = (
                    cache_base
                    / "XRAIN"
                    / "composite_cx"
                    / region
                    / year
                    / month
                    / day
                    / hour
                )
                target_path = target_dir / filename

                if dry_run:
                    extracted += 1
                    continue

                if target_path.exists():
                    # Already cached
                    continue

                ensure_directory(target_dir)

                # Extract to temp, then rename atomically
                with tar.extractfile(member) as src:
                    if src is None:
                        warnings.warn(f"Failed to extract {member.name}", RuntimeWarning)
                        continue
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        delete=False,
                        dir=target_dir,
                        prefix=filename + ".tmp.",
                    ) as tmp:
                        shutil.copyfileobj(src, tmp)
                        tmp.flush()
                        os.fsync(tmp.fileno())
                        tmp_path = Path(tmp.name)

                if target_path.exists():
                    tmp_path.unlink(missing_ok=True)
                else:
                    os.replace(tmp_path, target_path)

                extracted += 1

    except Exception as exc:
        warnings.warn(f"Error processing {tar_path}: {exc}", RuntimeWarning)

    return extracted, tar_path.name


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    print("=" * 70)
    print("XRAIN Minute Cache Rebuild")
    print("=" * 70)
    print(f"XRAIN root: {args.xrain_root}")
    print(f"Cache dir:  {args.cache_dir}")
    print(f"Regions:    {', '.join(args.regions)}")
    print(f"Dry run:    {args.dry_run}")
    print("=" * 70)
    print()

    if not args.xrain_root.exists():
        raise SystemExit(f"XRAIN root not found: {args.xrain_root}")

    total_extracted = 0

    for region in args.regions:
        normalized = _XRAIN_REGION_NORMALIZATION.get(region.upper(), region)
        dir_name = _XRAIN_DIR_NAME.get(normalized, normalized)
        region_dir = args.xrain_root / f"composite_cx_{dir_name}"

        if not region_dir.exists():
            print(f"⚠️  Region directory not found: {region_dir}")
            continue

        tar_files = sorted(region_dir.glob("data_part_*.tar"))
        if not tar_files:
            print(f"⚠️  No tar files found in {region_dir}")
            continue

        print(f"📦 Processing region {normalized}: {len(tar_files)} tar archives")

        # Use parallel extraction across tar files when requested
        if args.workers is None or args.workers <= 1:
            for idx, tar_path in enumerate(tar_files, start=1):
                extracted, tarname = extract_minute_from_tar(
                    tar_path,
                    args.cache_dir,
                    normalized,
                    dry_run=args.dry_run,
                )
                total_extracted += extracted
                if idx % 10 == 0 or idx == len(tar_files):
                    print(
                        f"   [{region}] {idx}/{len(tar_files)} tars processed, "
                        f"{total_extracted} files {'listed' if args.dry_run else 'extracted'} so far"
                    )
        else:
            print(f"   Launching parallel extraction with {args.workers} workers")
            with ProcessPoolExecutor(max_workers=args.workers) as exe:
                futures = {exe.submit(extract_minute_from_tar, tar_path, args.cache_dir, normalized, args.dry_run): tar_path for tar_path in tar_files}
                for i, fut in enumerate(as_completed(futures), start=1):
                    tar_path = futures[fut]
                    try:
                        extracted, tarname = fut.result()
                    except Exception as exc:
                        warnings.warn(f"Error extracting {tar_path}: {exc}", RuntimeWarning)
                        extracted = 0
                    total_extracted += extracted
                    if i % 10 == 0 or i == len(tar_files):
                        print(
                            f"   [{region}] {i}/{len(tar_files)} tars processed, "
                            f"{total_extracted} files {'listed' if args.dry_run else 'extracted'} so far"
                        )

    print()
    print("=" * 70)
    if args.dry_run:
        print(f"✅ Dry run complete: {total_extracted} minute files identified")
    else:
        print(f"✅ Cache rebuild complete: {total_extracted} minute files extracted")
    print("=" * 70)


if __name__ == "__main__":
    main()

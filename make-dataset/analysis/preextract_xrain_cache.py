#!/usr/bin/env python3
"""Pre-extract XRAIN composite minute files into the local cache.

This utility walks through ``data_part_*.tar`` archives under an XRAIN
region directory and materialises all (or a subset of) minute composites
into the cache directory used by ``run_wradlib_correction.py``.  The
layout of the extracted files matches the paths expected by the
aggregator, i.e. ``<cache_dir>/XRAIN/composite_cx/<REGION>/<YYYY>/<MM>/<DD>/<HH>/...``.

Typical usage::

    python3 analysis/preextract_xrain_cache.py \
        --region CYUGOKU001 \
        --xrain-root xrain_data/composite_cx_CYUGOKU \
        --cache-dir analysis/xrain_cache

The script skips files that already exist in the cache and prints
progress information as it goes.  Extraction is performed sequentially to
avoid overwhelming the filesystem; if you wish to parallelise, consider
running multiple instances filtered by ``--matching-date``.
"""

from __future__ import annotations

import argparse
import os
import tarfile
import tempfile
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Tuple


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def iter_archives(root: Path, pattern: str) -> Iterator[Path]:
    yield from sorted(root.glob(pattern))


def should_extract(member: tarfile.TarInfo) -> bool:
    if not member.isreg():
        return False
    if ".." in member.name:
        return False
    return True


def matches_filter(member: tarfile.TarInfo, required_prefix: str, match_prefix: str | None) -> bool:
    if not member.name.startswith(required_prefix):
        return False
    if match_prefix and match_prefix not in member.name:
        return False
    return True


def extract_member(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> None:
    ensure_directory(target.parent)
    with tar.extractfile(member) as src:
        if src is None:
            raise RuntimeError(f"Failed to extract {member.name} from {tar.name}")
        with tempfile.NamedTemporaryFile(
            "wb",
            delete=False,
            dir=target.parent,
            prefix=target.name + ".tmp.",
        ) as tmp:
            tmp.write(src.read())
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)
    if target.exists():
        tmp_path.unlink(missing_ok=True)
    else:
        os.replace(tmp_path, target)


def process_archive(
    tar_path: Path,
    required_prefix: str,
    cache_dir: Path,
    match_prefix: Optional[str],
) -> Tuple[int, int]:
    extracted = 0
    skipped = 0
    with tarfile.open(tar_path, "r") as tar:
        members = [m for m in tar.getmembers() if should_extract(m) and matches_filter(m, required_prefix, match_prefix)]
        if not members:
            return extracted, skipped
        for member in members:
            relative = Path(member.name)
            target = cache_dir / relative
            if target.exists():
                skipped += 1
                continue
            extract_member(tar, member, target)
            extracted += 1
    return extracted, skipped


ProgressHook = Callable[[int, int, Path, int, int, int, int], None]


def preextract_region(
    region: str,
    root: Path,
    cache_dir: Path,
    tar_pattern: str = "data_part_*.tar",
    match_prefix: Optional[str] = None,
    progress: Optional[ProgressHook] = None,
) -> Tuple[int, int, int]:
    """Materialise all minute composites for *region* into *cache_dir*.

    Returns a tuple ``(archives_processed, files_extracted, files_skipped)``.
    """

    if not root.exists():
        raise FileNotFoundError(f"XRAIN root not found: {root}")

    ensure_directory(cache_dir)

    archives = list(iter_archives(root, tar_pattern))
    if not archives:
        raise FileNotFoundError(f"No archives matching {tar_pattern!r} under {root}")

    total_extracted = 0
    total_skipped = 0

    required_prefix = determine_member_prefix(archives, region)

    for idx, tar_path in enumerate(archives, start=1):
        extracted, skipped = process_archive(tar_path, required_prefix, cache_dir, match_prefix)
        total_extracted += extracted
        total_skipped += skipped
        if progress is not None:
            progress(idx, len(archives), tar_path, extracted, skipped, total_extracted, total_skipped)

    return len(archives), total_extracted, total_skipped


def determine_member_prefix(archives: Iterable[Path], region_hint: str) -> str:
    for tar_path in archives:
        with tarfile.open(tar_path, "r") as tar:
            for member in tar.getmembers():
                if not should_extract(member):
                    continue
                parts = Path(member.name).parts
                if len(parts) >= 3 and parts[0] == "XRAIN" and parts[1] == "composite_cx":
                    folder = parts[2]
                    return f"XRAIN/composite_cx/{folder}/"
    raise RuntimeError(f"Unable to determine archive member prefix for region hint {region_hint}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True, help="XRAIN region code (e.g. CYUGOKU001)")
    parser.add_argument(
        "--xrain-root",
        type=Path,
        required=True,
        help="Directory containing data_part_*.tar archives",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("analysis/xrain_cache"),
        help="Destination cache directory (default: analysis/xrain_cache)",
    )
    parser.add_argument(
        "--tar-pattern",
        default="data_part_*.tar",
        help="Glob pattern for tar archives under the region root",
    )
    parser.add_argument(
        "--matching-date",
        default=None,
        help="Optional substring filter (e.g. 2025/06/21) to restrict extraction",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()

    region = args.region
    root = args.xrain_root
    cache_dir = args.cache_dir
    tar_pattern = args.tar_pattern
    match_prefix = args.matching_date.replace("-", "/") if args.matching_date else None

    def _progress(idx: int, total: int, tar_path: Path, extracted: int, skipped: int, cumulative_extracted: int, cumulative_skipped: int) -> None:
        print(
            f"[{idx}/{total}] {tar_path.name}: extracted {extracted}, skipped {skipped}, "
            f"totals extracted={cumulative_extracted}, skipped={cumulative_skipped}"
        )

    archive_count, extracted, skipped = preextract_region(
        region=region,
        root=root,
        cache_dir=cache_dir,
        tar_pattern=tar_pattern,
        match_prefix=match_prefix,
        progress=_progress,
    )

    print("Extraction complete.")
    print(f"Archives scanned: {archive_count}")
    print(f"Total new files: {extracted}")
    print(f"Already cached: {skipped}")


if __name__ == "__main__":
    main()

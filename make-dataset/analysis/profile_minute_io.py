#!/usr/bin/env python3
"""Benchmark the cost of decompressing cached XRAIN minute composites.

This utility reuses the existing ``XrainAggregator`` download/cache logic to
resolve one hour of minute-level composite files for a given region. It then
repeatedly decompresses those ``*.gz`` payloads with different worker counts
and records runtime, approximate disk bandwidth, CPU utilisation, and memory
pressure while the workload is executing. The goal is to assess the I/O
bottlenecks observed during full production runs.

Example usage (inside the Singularity container):

.. code-block:: bash

    python3 analysis/profile_minute_io.py \
        --region HOKAIDO001 \
        --xrain-root /workspace/xrain_data/composite_cx_HOKAIDO \
        --cache-dir /workspace/analysis/xrain_cache \
        --start "2025-06-16T04:00:00" \
        --duration 60 \
        --workers 4 8 16 32
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import threading
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

try:
    import psutil  # type: ignore
except ImportError as exc:  # pragma: no cover - runtime dependency check
    raise SystemExit(
        "psutil is required for profiling – install it inside the runtime environment."
    ) from exc

from analysis.run_wradlib_correction import XrainAggregator


@dataclass
class Sample:
    timestamp: float
    cpu_percent: float
    mem_percent: float
    read_bytes: int
    write_bytes: int


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile XRAIN minute decompression workload")
    parser.add_argument("--region", required=True, help="XRAIN region code (e.g. HOKAIDO001)")
    parser.add_argument(
        "--cache-dir",
        required=True,
        type=Path,
        help="Existing cache directory used by the production pipeline (e.g. analysis/xrain_cache)",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="Start timestamp (ISO-8601, naive) for the first minute to benchmark",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=60,
        help="Number of consecutive minutes to process (default: 60)",
    )
    parser.add_argument(
        "--workers",
        nargs="+",
        type=int,
        required=True,
        help="List of worker counts to benchmark (e.g. --workers 4 8 16 32)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=12,
        help="Grid stride forwarded to XrainAggregator (default: 12)",
    )
    parser.add_argument(
        "--min-minutes",
        type=int,
        default=6,
        help="Minimum valid minutes (XrainAggregator parameter, default: 6)",
    )
    parser.add_argument(
        "--report-interval",
        type=float,
        default=1.0,
        help="Sampling interval (seconds) for system metrics (default: 1.0)",
    )
    return parser.parse_args(argv)


def minute_range(start: datetime, duration: int) -> List[datetime]:
    return [start + timedelta(minutes=offset) for offset in range(duration)]


def resolve_minute_paths(aggregator: XrainAggregator, minutes: Iterable[datetime]) -> List[Path]:
    paths: List[Path] = []
    for minute in minutes:
        try:
            path = aggregator._ensure_minute_file(minute)
        except FileNotFoundError:
            continue
        paths.append(path)
    return paths


def worker_task(path: Path) -> tuple[int, int, float]:
    import gzip

    t0 = time.perf_counter()
    with gzip.open(path, "rb") as fh:
        payload = fh.read()
    arr = np.frombuffer(payload, dtype=np.float32).copy()  # Make writable copy
    arr[arr < 0] = np.nan
    elapsed = time.perf_counter() - t0
    return arr.size, arr.nbytes, elapsed


def sampler(stop_event: threading.Event, interval: float, sink: list[Sample]) -> None:
    psutil.cpu_percent(interval=None)
    while not stop_event.is_set():
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory().percent
        io = psutil.disk_io_counters()
        sink.append(Sample(time.time(), cpu, mem, io.read_bytes, io.write_bytes))
        stop_event.wait(interval)


def summarise_samples(samples: list[Sample]) -> dict[str, float]:
    if not samples:
        return {
            "avg_cpu_percent": 0.0,
            "max_cpu_percent": 0.0,
            "avg_mem_percent": 0.0,
            "max_mem_percent": 0.0,
        }
    cpu_vals = [s.cpu_percent for s in samples]
    mem_vals = [s.mem_percent for s in samples]
    return {
        "avg_cpu_percent": statistics.fmean(cpu_vals),
        "max_cpu_percent": max(cpu_vals),
        "avg_mem_percent": statistics.fmean(mem_vals),
        "max_mem_percent": max(mem_vals),
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    start_dt = datetime.fromisoformat(args.start)
    minutes = minute_range(start_dt, args.duration)

    # Dummy root path (no longer used for tar extraction)
    aggregator = XrainAggregator(
        root=Path("/dev/null"),
        region_code=args.region,
        cache_dir=args.cache_dir,
        stride=args.stride,
        min_minutes=args.min_minutes,
    )

    print(f"Preparing minute cache for {len(minutes)} samples…", flush=True)
    minute_paths = resolve_minute_paths(aggregator, minutes)
    if not minute_paths:
        raise SystemExit("No minute composites found for the requested window.")

    total_compressed_bytes = sum(path.stat().st_size for path in minute_paths)
    print(f"Resolved {len(minute_paths)} minute files ({total_compressed_bytes/1e6:.1f} MB compressed).")

    process = psutil.Process()

    for workers in args.workers:
        print("\n=== Benchmarking with", workers, "workers ===")
        samples: list[Sample] = []
        stop_event = threading.Event()
        sampling_thread = threading.Thread(
            target=sampler,
            args=(stop_event, max(args.report_interval, 0.1), samples),
            daemon=True,
        )

        io_before = psutil.disk_io_counters()
        cpu_times_before = process.cpu_times()
        rss_before = process.memory_info().rss
        t_start = time.perf_counter()

        sampling_thread.start()

        results: list[tuple[int, int, float]] = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for output in executor.map(worker_task, minute_paths, chunksize=1):
                results.append(output)

        elapsed = time.perf_counter() - t_start
        stop_event.set()
        sampling_thread.join(timeout=5.0)

        io_after = psutil.disk_io_counters()
        cpu_times_after = process.cpu_times()
        rss_after = process.memory_info().rss

        metrics = summarise_samples(samples)

        total_read = io_after.read_bytes - io_before.read_bytes
        total_write = io_after.write_bytes - io_before.write_bytes
        cpu_user = cpu_times_after.user - cpu_times_before.user
        cpu_system = cpu_times_after.system - cpu_times_before.system
        rss_peak = max(rss_before, rss_after)

        total_elements = sum(count for count, _, _ in results)
        total_uncompressed = sum(nbytes for _, nbytes, _ in results)
        per_file_times = [duration for _, _, duration in results]

        print(f"Wall time: {elapsed:.2f} s")
        print(f"Per-minute average: {elapsed / len(minute_paths):.2f} s")
        print(f"User CPU time (main proc): {cpu_user:.2f} s, system: {cpu_system:.2f} s")
        print(
            f"Disk read: {total_read / (1024**3):.3f} GiB, write: {total_write / (1024**3):.3f} GiB"
            f" (throughput {total_read / elapsed / (1024**2):.1f} MiB/s)"
        )
        print(f"RSS before: {rss_before / (1024**3):.3f} GiB, after: {rss_after / (1024**3):.3f} GiB, peak≈{rss_peak / (1024**3):.3f} GiB")
        print(
            f"Uncompressed payload: {total_uncompressed / (1024**3):.3f} GiB ({total_elements:,} float32 elements)"
        )
        if per_file_times:
            print(
                f"Worker-side per-minute: mean {statistics.fmean(per_file_times):.2f}s, "
                f"median {statistics.median(per_file_times):.2f}s, max {max(per_file_times):.2f}s"
            )
        print(
            "Sampler statistics: avg CPU {avg_cpu_percent:.1f}%, max CPU {max_cpu_percent:.1f}%, "
            "avg mem {avg_mem_percent:.1f}%, max mem {max_mem_percent:.1f}%".format(**metrics)
        )


def entrypoint() -> None:  # pragma: no cover - script entry
    main()


if __name__ == "__main__":  # pragma: no cover - script entry
    entrypoint()

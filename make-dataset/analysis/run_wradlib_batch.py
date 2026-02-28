#!/usr/bin/env python3
"""Run wradlib corrections concurrently inside one SLURM task.

This script reads the manifest produced by ``create_wradlib_job_manifest.py``
(column order: ``REGION,START_ISO,END_ISO``) and processes the entries using a
thread pool that launches ``run_wradlib_correction.py`` for each entry.

Concurrency defaults to ``SLURM_CPUS_PER_TASK`` so that it matches the CPU
allocation requested via ``#SBATCH --cpus-per-task``.

Progress information (completed count, percentage, elapsed time, ETA) is
printed after every task to aid monitoring from the aggregated job log.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, List, Sequence, Tuple

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - runtime fallback
    psutil = None


@dataclass(frozen=True)
class ManifestEntry:
    index: int
    region: str
    start: str
    end: str

    @property
    def prefix(self) -> str:
        return self.region[:-3]

    @property
    def output_dir(self) -> Path:
        start_safe = self.start.replace(":", "-")
        end_safe = self.end.replace(":", "-")
        return Path("analysis/wradlib_pipeline") / self.region / f"{start_safe}_{end_safe}"

    @property
    def xrain_root(self) -> Path:
        return Path(f"xrain_data/composite_cx_{self.prefix}")


@dataclass
class TaskResult:
    entry: ManifestEntry
    returncode: int
    stdout: str
    stderr: str
    duration: float

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0


def read_manifest(path: Path, limit: int | None = None, offset: int = 0) -> List[ManifestEntry]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    entries: List[ManifestEntry] = []
    with path.open(encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx < offset:
                continue
            stripped = line.strip()
            if not stripped:
                continue
            bits = stripped.split(",")
            if len(bits) != 3:
                raise ValueError(f"Malformed manifest line {idx + 1}: {line!r}")
            region, start, end = (part.strip() for part in bits)
            entries.append(ManifestEntry(index=len(entries), region=region, start=start, end=end))
            if limit is not None and len(entries) >= limit:
                break
    if not entries:
        raise ValueError("No manifest entries to process.")
    return entries


def build_command(entry: ManifestEntry, base_args: Sequence[str]) -> List[str]:
    cmd: List[str] = [
        "python3",
        "analysis/run_wradlib_correction.py",
        "--region",
        entry.region,
        "--xrain-root",
        str(entry.xrain_root),
        "--jma-dir",
        "JMA/tenmin_all_fixed",
        "--stations-json",
        "JMA/legacy_parsed/stations_legacy_normalized_20250914_094552.json",
        "--start",
        entry.start,
        "--end",
        entry.end,
        "--cache-dir",
        "analysis/xrain_cache",
        "--grid-stride",
        "8",
        "--min-minutes",
        "6",
        "--mingages",
        "3",
        "--nnear",
        "6",
        "--max-stations",
        "0",
        "--output-dir",
        str(entry.output_dir),
    ]
    cmd.extend(base_args)
    return cmd


class CpuPinManager:
    def __init__(self, cpus: Sequence[int] | None) -> None:
        self._enabled = bool(cpus)
        self._total = len(cpus or [])
        self._pool: "queue.SimpleQueue[int]" = queue.SimpleQueue()
        if cpus:
            for cpu in cpus:
                self._pool.put(cpu)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def total_slots(self) -> int:
        return self._total

    @contextmanager
    def claim(self) -> Generator[int, None, None]:
        cpu = self._pool.get()
        try:
            yield cpu
        finally:
            self._pool.put(cpu)


def run_task(entry: ManifestEntry, base_args: Sequence[str], workdir: Path, cpu_pinner: CpuPinManager | None) -> TaskResult:
    cmd = build_command(entry, base_args)
    logical_ids = []
    physical_id = None
    assigned_cpu = None
    if cpu_pinner and cpu_pinner.enabled and hasattr(os, "sched_setaffinity"):
        # Reserve a dedicated CPU core for this subprocess.
        claim = cpu_pinner.claim()
        context = claim.__enter__()
        assigned_cpu = context
    else:
        claim = None
    if psutil is not None:
        try:
            proc = psutil.Process()
            with proc.oneshot():
                if hasattr(proc, "cpu_affinity"):
                    logical_ids = proc.cpu_affinity()  # type: ignore[assignment]
                if hasattr(proc, "cpu_num"):
                    physical_id = proc.cpu_num()
        except Exception:
            logical_ids = []
            physical_id = None
    else:
        try:
            physical_id = os.sched_getcpu()
        except AttributeError:
            physical_id = None
        try:
            logical_ids = sorted(os.sched_getaffinity(0))  # type: ignore[attr-defined]
        except (AttributeError, TypeError):
            logical_ids = []
    worker_label = threading.current_thread().name
    cpu_info = ""
    if logical_ids:
        cpu_info = f"affinity={logical_ids}"
    if assigned_cpu is not None:
        cpu_info = f"pin={assigned_cpu} {cpu_info}".strip()
    if physical_id is not None:
        cpu_info = f"cpu={physical_id} {cpu_info}".strip()
    print(
        "[batch] START",
        worker_label,
        f"index={entry.index}",
        entry.region,
        entry.start,
        "->",
        entry.end,
        cpu_info,
    )
    sys.stdout.flush()

    start_time = time.perf_counter()
    def _preexec() -> None:
        if assigned_cpu is not None:
            try:
                os.sched_setaffinity(0, {assigned_cpu})  # type: ignore[attr-defined]
            except Exception:
                pass

    try:
        completed = subprocess.run(
            cmd,
            cwd=workdir,
            text=True,
            capture_output=True,
            check=False,
            preexec_fn=_preexec if assigned_cpu is not None else None,
        )
    finally:
        if claim is not None:
            claim.__exit__(None, None, None)
    duration = time.perf_counter() - start_time
    return TaskResult(
        entry=entry,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        duration=duration,
    )


def format_timedelta(seconds: float) -> str:
    if math.isinf(seconds) or math.isnan(seconds):
        return "--:--:--"
    seconds = max(0.0, seconds)
    hrs, rem = divmod(int(seconds), 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def handle_interrupt(executor: concurrent.futures.Executor) -> None:
    try:
        executor.shutdown(cancel_futures=True, wait=False)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("analysis/wradlib_job_manifest.csv"))
    parser.add_argument("--workers", type=int, default=None, help="Number of concurrent tasks (defaults to SLURM_CPUS_PER_TASK or 1)")
    parser.add_argument("--extra-arg", dest="extra_args", action="append", default=[], help="Additional arguments forwarded to run_wradlib_correction.py (one per flag)")
    parser.add_argument("--limit", type=int, default=None, help="Process at most this many entries (for testing)")
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N entries in the manifest")

    args = parser.parse_args()

    workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    workers = max(1, workers)

    entries = read_manifest(args.manifest, limit=args.limit, offset=args.offset)
    total = len(entries)

    base_args: List[str] = []
    if args.extra_args:
        for value in args.extra_args:
            if value:
                base_args.append(value)

    workdir = Path.cwd()

    print(f"[batch] Processing {total} entries with {workers} workers")
    print(f"[batch] Manifest: {args.manifest}")
    sys.stdout.flush()

    start_time = time.perf_counter()
    completed_count = 0
    failure_count = 0

    # Ensure Ctrl+C from interactive runs stops workers
    interrupted = False

    def signal_handler(signum, frame):
        nonlocal interrupted
        interrupted = True
        print(f"[batch] Received signal {signum}, shutting down...", file=sys.stderr)
        sys.stderr.flush()

    original_sigint = signal.signal(signal.SIGINT, signal_handler)
    original_sigterm = signal.signal(signal.SIGTERM, signal_handler)

    try:
        available_cpus: Sequence[int] | None = None
        cpu_pinner: CpuPinManager | None = None
        if hasattr(os, "sched_getaffinity"):
            try:
                affinity = sorted(os.sched_getaffinity(0))  # type: ignore[attr-defined]
                if affinity:
                    available_cpus = affinity
            except Exception:
                available_cpus = None
        if available_cpus is None and os.cpu_count():
            available_cpus = list(range(os.cpu_count() or 0))
        if available_cpus:
            cpu_subset = available_cpus[:workers]
            cpu_pinner = CpuPinManager(cpu_subset)
            if cpu_pinner.enabled:
                print(f"[batch] CPU pinning enabled for {cpu_pinner.total_slots} cores: {cpu_subset}")
            if len(available_cpus) < workers:
                print(
                    f"[batch] WARNING Only {len(available_cpus)} CPUs visible, but {workers} workers requested. Some workers will share cores.",
                    file=sys.stderr,
                )
        else:
            cpu_pinner = CpuPinManager(None)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="worker") as executor:
            future_map = {
                executor.submit(run_task, entry, base_args, workdir, cpu_pinner): entry for entry in entries
            }
            for future in concurrent.futures.as_completed(future_map):
                entry = future_map[future]
                try:
                    result = future.result()
                except Exception as exc:  # pragma: no cover
                    duration = time.perf_counter() - start_time
                    completed_count += 1
                    failure_count += 1
                    print(
                        f"[batch] ERROR {completed_count}/{total} ({completed_count/total*100:.1f}%) "
                        f"{entry.region} {entry.start} -> {entry.end}: exception {exc}",
                        file=sys.stderr,
                    )
                    print(f"[batch]  elapsed={format_timedelta(duration)}", file=sys.stderr)
                    sys.stderr.flush()
                    continue

                completed_count += 1
                percent = completed_count / total * 100
                elapsed = time.perf_counter() - start_time
                remaining = (elapsed / completed_count) * (total - completed_count) if completed_count else float("nan")

                status = "OK" if result.succeeded else f"FAIL({result.returncode})"
                prefix = f"[batch] {status} {completed_count}/{total} ({percent:.1f}%)"
                detail = f"{entry.region} {entry.start} -> {entry.end} took {format_timedelta(result.duration)}"
                print(f"{prefix} | {detail}")
                print(f"[batch]  elapsed={format_timedelta(elapsed)} ETA={format_timedelta(remaining)}")
                if result.stderr.strip():
                    print(f"[batch]  stderr:\n{result.stderr.strip()}")
                if not result.succeeded:
                    failure_count += 1
                    if result.stdout.strip():
                        print(f"[batch]  stdout:\n{result.stdout.strip()}")
                sys.stdout.flush()

                if interrupted:
                    break
    finally:
        signal.signal(signal.SIGINT, original_sigint)
        signal.signal(signal.SIGTERM, original_sigterm)

    elapsed_total = time.perf_counter() - start_time
    print(f"[batch] Completed {completed_count}/{total} entries in {format_timedelta(elapsed_total)}")
    if failure_count:
        print(f"[batch] FAILURES: {failure_count}")
        sys.exit(1)


if __name__ == "__main__":
    main()

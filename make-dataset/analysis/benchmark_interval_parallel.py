#!/usr/bin/env python3
"""Benchmark 10-minute interval parallelization.

Tests parallel processing at the 10-minute interval level:
- Each worker processes one 10-minute interval
- Measures how worker count affects throughput

For 3 hours = 18 intervals:
- 1 worker:  18 intervals sequentially
- 2 workers: 9 intervals sequentially (each worker does 9)
- 4 workers: 4.5 intervals sequentially (each worker does 4-5)
- 8 workers: 2.25 intervals sequentially
- 18 workers: 1 interval each (maximum parallelism)
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PyXRAIN import composite


def find_minute_files(cache_dir: Path, region: str, start: datetime, n_minutes: int):
    """Find consecutive minute files."""
    files = []
    for i in range(n_minutes):
        dt = start + timedelta(minutes=i)
        pattern = f"{region}-{dt.strftime('%Y%m%d-%H%M')}*-G000-EL000000.gz"
        region_dir = cache_dir / "XRAIN/composite_cx" / region
        year_dir = region_dir / dt.strftime("%Y")
        month_dir = year_dir / dt.strftime("%m")
        day_dir = month_dir / dt.strftime("%d")
        hour_dir = day_dir / dt.strftime("%H")
        
        matches = list(hour_dir.glob(pattern)) if hour_dir.exists() else []
        if matches:
            files.append(matches[0])
    return files


def load_single_minute(gz_path: Path) -> np.ndarray:
    """Load a single minute composite."""
    radar = composite(str(gz_path), switch=False)
    field = np.asarray(radar.comp, dtype=np.float32)
    field[field < 0] = np.nan
    return field / 60.0


def process_10min_interval(args):
    """Worker function: process one 10-minute interval."""
    interval_idx, interval_time, cache_dir, region, stride, nnear, n_cameras = args
    
    # Load 10 minute files
    minute_files = find_minute_files(cache_dir, region, interval_time, 10)
    if len(minute_files) < 10:
        return interval_idx, None, 0.0, f"Only {len(minute_files)}/10 files"
    
    t0 = time.perf_counter()
    
    # Stage 1: Load and aggregate
    grids = []
    for f in minute_files:
        grid = load_single_minute(f)
        grids.append(grid)
    
    stacked = np.stack(grids, axis=0)
    total_10min = np.nansum(stacked, axis=0)
    subsampled = total_10min[::stride, ::stride]
    
    # Stage 2: Simulate camera processing
    # (Simplified - just measure the loading time which is 87% of work)
    ny, nx = subsampled.shape
    
    # Simulate wradlib (minimal work since it's only 1% in production)
    from scipy.interpolate import RegularGridInterpolator
    lons = np.linspace(130.0, 145.0, nx)
    lats = np.linspace(30.0, 45.0, ny)
    interp = RegularGridInterpolator(
        (lats, lons), subsampled, method="linear", bounds_error=False, fill_value=np.nan
    )
    
    # Random camera locations
    np.random.seed(42 + interval_idx)
    camera_lons = np.random.uniform(130.0, 145.0, n_cameras)
    camera_lats = np.random.uniform(30.0, 45.0, n_cameras)
    camera_coords = np.column_stack([camera_lats, camera_lons])
    
    camera_rainfall = interp(camera_coords)
    
    elapsed = time.perf_counter() - t0
    
    return interval_idx, camera_rainfall, elapsed, "OK"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path("analysis/xrain_cache"))
    parser.add_argument("--region", default="HOKAIDO001")
    parser.add_argument("--start", default="2025-09-11T05:00")
    parser.add_argument("--duration-hours", type=int, default=3, help="Duration in hours (default: 3)")
    parser.add_argument("--stride", type=int, default=12)
    parser.add_argument("--nnear", type=int, default=7)
    parser.add_argument("--n-cameras", type=int, default=100)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    
    n_intervals = args.duration_hours * 6  # 6 intervals per hour
    
    print(f"{'='*70}")
    print(f"10-Minute Interval Parallelization Benchmark")
    print(f"{'='*70}")
    print(f"Region: {args.region}")
    print(f"Start: {args.start}")
    print(f"Duration: {args.duration_hours} hours ({n_intervals} intervals)")
    print(f"Stride: {args.stride}")
    print(f"Nnear: {args.nnear}")
    print(f"Cameras: {args.n_cameras}")
    print(f"Workers: {args.workers}")
    print(f"{'-'*70}")
    
    start_dt = datetime.fromisoformat(args.start)
    
    # Create tasks for each 10-min interval
    tasks = []
    for i in range(n_intervals):
        interval_time = start_dt + timedelta(minutes=10 * i)
        tasks.append((
            i,
            interval_time,
            args.cache_dir,
            args.region,
            args.stride,
            args.nnear,
            args.n_cameras,
        ))
    
    # Process with worker pool
    t_start = time.perf_counter()
    
    completed = 0
    failed = 0
    interval_times = []
    
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_10min_interval, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            interval_idx, result, elapsed, status = future.result()
            
            if result is not None:
                completed += 1
                interval_times.append(elapsed)
                if completed % 6 == 0:  # Progress every hour
                    print(f"  Completed {completed}/{n_intervals} intervals "
                          f"({completed/6:.1f} hours)")
            else:
                failed += 1
                print(f"  [FAIL] Interval {interval_idx}: {status}")
    
    t_total = time.perf_counter() - t_start
    
    # Results
    print(f"{'-'*70}")
    print(f"RESULTS")
    print(f"{'-'*70}")
    print(f"Total wall time:      {t_total:.1f}s ({t_total/60:.2f} min)")
    print(f"Completed intervals:  {completed}/{n_intervals}")
    print(f"Failed intervals:     {failed}")
    
    if interval_times:
        avg_interval = np.mean(interval_times)
        std_interval = np.std(interval_times)
        print(f"Per-interval time:    avg={avg_interval:.2f}s, std={std_interval:.2f}s")
        print(f"{'-'*70}")
        print(f"Throughput:           {completed / t_total * 3600:.1f} intervals/hour")
        print(f"Speedup factor:       {completed * avg_interval / t_total:.2f}x")
        
        # Extrapolate to full dataset
        print(f"{'-'*70}")
        print(f"EXTRAPOLATION TO FULL DATASET")
        print(f"{'-'*70}")
        
        # Full dataset: 6 regions × 142 days × 17 hours/day = 14,484 hours
        total_intervals = 6 * 142 * 17 * 6  # 86,904 intervals
        
        # Sequential time (1 worker)
        sequential_time = total_intervals * avg_interval
        print(f"Sequential (1 worker):     {sequential_time/3600:.1f} hours")
        
        # With this worker count
        parallel_time = (total_intervals / args.workers) * avg_interval
        print(f"With {args.workers} workers:         {parallel_time/3600:.1f} hours")
        print(f"Speedup:                   {sequential_time / parallel_time:.1f}x")
        
        # Theoretical maximum (if we had infinite workers)
        print(f"{'-'*70}")
        print(f"Note: Wall time ({t_total:.1f}s) vs computed time "
              f"({completed * avg_interval / args.workers:.1f}s)")
        print(f"Overhead: {(t_total - completed * avg_interval / args.workers) / t_total * 100:.1f}%")


if __name__ == "__main__":
    main()

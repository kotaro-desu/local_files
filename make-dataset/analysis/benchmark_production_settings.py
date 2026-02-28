#!/usr/bin/env python3
"""Benchmark production pipeline settings with varying worker counts.

Uses actual production parameters:
- stride=12 (3km grid spacing)
- nnear=7 (K-nearest neighbors for wradlib)

Tests 1 hour of processing (6 × 10min intervals) with different core counts.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PyXRAIN import composite


def find_minute_files(cache_dir: Path, region: str, start: datetime, n_minutes: int):
    """Find consecutive minute files in cache."""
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
    return field / 60.0  # mm/h → mm per minute


def aggregate_10min(files: list[Path], stride: int) -> tuple[float, float, float, np.ndarray]:
    """Load and aggregate 10 minute files, return timing breakdown."""
    # Stage 1: Load composites
    t0 = time.perf_counter()
    grids = []
    for f in files:
        grid = load_single_minute(f)
        grids.append(grid)
    t_load = time.perf_counter() - t0
    
    # Stage 2: Aggregate to 10-min
    t0 = time.perf_counter()
    stacked = np.stack(grids, axis=0)
    total_10min = np.nansum(stacked, axis=0)
    t_aggregate = time.perf_counter() - t0
    
    # Stage 3: Subsample grid
    t0 = time.perf_counter()
    subsampled = total_10min[::stride, ::stride]
    t_subsample = time.perf_counter() - t0
    
    return t_load, t_aggregate, t_subsample, subsampled


def wradlib_worker_chunk(args):
    """Worker function for parallel wradlib adjustment."""
    from wradlib.adjust import AdjustMixed
    
    chunk_idx, radar_coords, radar_values, obs_coords, obs_vals, nnear = args
    
    adjuster = AdjustMixed(
        obs_coords=obs_coords,
        raw_coords=radar_coords,
        nnear_raws=nnear,
        mingages=5,
    )
    adjusted = adjuster(obs_vals, radar_values)
    return chunk_idx, adjusted


def apply_wradlib(radar_grid: np.ndarray, camera_coords: np.ndarray, obs_vals: np.ndarray, 
                  nnear: int, n_workers: int) -> tuple[float, np.ndarray]:
    """Apply wradlib correction with optional parallelization."""
    from wradlib.adjust import AdjustMixed
    
    ny, nx = radar_grid.shape
    
    # Create coordinate grids (simplified, not accurate lat/lon)
    lons = np.linspace(130.0, 145.0, nx)
    lats = np.linspace(30.0, 45.0, ny)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    
    # Prepare radar data
    flat_lons = lon_grid.ravel()
    flat_lats = lat_grid.ravel()
    flat_radar = radar_grid.ravel()
    valid_mask = np.isfinite(flat_radar)
    radar_coords = np.column_stack([flat_lons[valid_mask], flat_lats[valid_mask]])
    radar_values = flat_radar[valid_mask]
    
    # Apply wradlib adjustment
    t0 = time.perf_counter()
    if n_workers == 1:
        # Sequential
        adjuster = AdjustMixed(
            obs_coords=camera_coords,
            raw_coords=radar_coords,
            nnear_raws=nnear,
            mingages=5,
        )
        adjusted_values = adjuster(obs_vals, radar_values)
    else:
        # Parallel (split radar grid into chunks)
        chunk_size = max(1, len(radar_values) // n_workers)
        tasks = []
        for i in range(n_workers):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, len(radar_values))
            if start_idx >= len(radar_values):
                break
            chunk_coords = radar_coords[start_idx:end_idx]
            chunk_values = radar_values[start_idx:end_idx]
            tasks.append((i, chunk_coords, chunk_values, camera_coords, obs_vals, nnear))
        
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as executor:
            futures = [executor.submit(wradlib_worker_chunk, task) for task in tasks]
            results = [f.result() for f in as_completed(futures)]
        
        # Merge results
        results.sort(key=lambda x: x[0])
        adjusted_values = np.concatenate([r[1] for r in results])
    
    t_wradlib = time.perf_counter() - t0
    
    # Reconstruct adjusted grid
    adjusted_grid = np.full(radar_grid.shape, np.nan)
    adjusted_grid.ravel()[valid_mask] = adjusted_values
    
    return t_wradlib, adjusted_grid


def extract_camera_rainfall(adjusted_grid: np.ndarray, camera_coords: np.ndarray) -> tuple[float, np.ndarray]:
    """Extract rainfall at camera locations."""
    from scipy.interpolate import RegularGridInterpolator
    
    ny, nx = adjusted_grid.shape
    lons = np.linspace(130.0, 145.0, nx)
    lats = np.linspace(30.0, 45.0, ny)
    
    t0 = time.perf_counter()
    interp = RegularGridInterpolator(
        (lats, lons),
        adjusted_grid,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    camera_rainfall = interp(camera_coords[:, ::-1])  # lat, lon order
    t_extract = time.perf_counter() - t0
    
    return t_extract, camera_rainfall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--region", default="HOKAIDO001")
    parser.add_argument("--start", required=True)
    parser.add_argument("--n-intervals", type=int, default=6)
    parser.add_argument("--stride", type=int, required=True)
    parser.add_argument("--nnear", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    
    print(f"Region: {args.region}")
    print(f"Start: {args.start}")
    print(f"Intervals: {args.n_intervals}")
    print(f"Stride: {args.stride}")
    print(f"Nnear: {args.nnear}")
    print(f"Workers: {args.workers}")
    print("-" * 60)
    
    start_dt = datetime.fromisoformat(args.start)
    
    # Simulate camera locations (use consistent seed for reproducibility)
    np.random.seed(42)
    n_cameras = 100
    camera_lons = np.random.uniform(130.0, 145.0, n_cameras)
    camera_lats = np.random.uniform(30.0, 45.0, n_cameras)
    camera_coords = np.column_stack([camera_lons, camera_lats])
    
    # Timing accumulators
    total_load = 0.0
    total_aggregate = 0.0
    total_subsample = 0.0
    total_wradlib = 0.0
    total_extract = 0.0
    processed_intervals = 0
    
    # Process each 10-min interval
    for i in range(args.n_intervals):
        interval_start = start_dt + timedelta(minutes=10 * i)
        
        # Find minute files
        minute_files = find_minute_files(args.cache_dir, args.region, interval_start, 10)
        if len(minute_files) < 10:
            print(f"[SKIP] Interval {i+1}: Only {len(minute_files)}/10 files")
            continue
        
        # Stage 1: Load and aggregate
        t_load, t_agg, t_sub, radar_10min = aggregate_10min(minute_files, args.stride)
        total_load += t_load
        total_aggregate += t_agg
        total_subsample += t_sub
        
        # Interpolate to get raw camera values (for simulated observations)
        from scipy.interpolate import RegularGridInterpolator
        ny, nx = radar_10min.shape
        lons = np.linspace(130.0, 145.0, nx)
        lats = np.linspace(30.0, 45.0, ny)
        interp_raw = RegularGridInterpolator(
            (lats, lons), radar_10min, method="linear", bounds_error=False, fill_value=np.nan
        )
        camera_vals_raw = interp_raw(camera_coords[:, ::-1])
        obs_vals = np.maximum(camera_vals_raw + np.random.normal(0, 0.3, n_cameras), 0)
        
        # Stage 2: Wradlib correction
        t_wrad, adjusted_grid = apply_wradlib(radar_10min, camera_coords, obs_vals, args.nnear, args.workers)
        total_wradlib += t_wrad
        
        # Stage 3: Extract camera rainfall
        t_ext, camera_rainfall = extract_camera_rainfall(adjusted_grid, camera_coords)
        total_extract += t_ext
        
        processed_intervals += 1
        
        print(f"Interval {i+1}: load={t_load:.3f}s, agg={t_agg:.3f}s, sub={t_sub:.3f}s, "
              f"wrad={t_wrad:.3f}s, ext={t_ext:.3f}s")
    
    # Summary
    if processed_intervals > 0:
        total_time = total_load + total_aggregate + total_subsample + total_wradlib + total_extract
        print("-" * 60)
        print(f"SUMMARY ({processed_intervals} intervals processed)")
        print(f"  Load composites:     {total_load:7.3f}s ({100*total_load/total_time:5.1f}%)")
        print(f"  Aggregate 10-min:    {total_aggregate:7.3f}s ({100*total_aggregate/total_time:5.1f}%)")
        print(f"  Subsample grid:      {total_subsample:7.3f}s ({100*total_subsample/total_time:5.1f}%)")
        print(f"  Wradlib adjust:      {total_wradlib:7.3f}s ({100*total_wradlib/total_time:5.1f}%)")
        print(f"  Extract cameras:     {total_extract:7.3f}s ({100*total_extract/total_time:5.1f}%)")
        print(f"  TOTAL:               {total_time:7.3f}s")
        print(f"  Per interval avg:    {total_time/processed_intervals:7.3f}s")


if __name__ == "__main__":
    main()

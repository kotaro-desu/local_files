#!/usr/bin/env python3
"""Detailed profiling of the complete camera rainfall pipeline with parallelization options.

Measures:
1. Loading 10×1-minute XRAIN files (gz decompression + PyXRAIN composite parsing)
2. Grid subsampling to camera ROI
3. Wradlib AdjustMixed correction (with varying worker counts)
4. Camera location rainfall extraction

Usage:
    singularity exec --bind $PWD:/workspace transformers-pytorch-gpu_latest.sif \
        python3 /workspace/analysis/profile_detailed_pipeline.py \
        --workers 1 4 8 16 24 32
"""

import argparse
import gzip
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


def profile_stage_loading(files: list[Path], stride: int = 1):
    """Profile: Load 10 minute files and aggregate to 10-min total."""
    t0 = time.perf_counter()
    
    # Stage 1a: Load composites
    grids = []
    for f in files:
        grid = load_single_minute(f)
        grids.append(grid)
    t_load = time.perf_counter() - t0
    
    # Stage 1b: Aggregate to 10-min
    t0 = time.perf_counter()
    stacked = np.stack(grids, axis=0)
    total_10min = np.nansum(stacked, axis=0)
    t_aggregate = time.perf_counter() - t0
    
    # Stage 1c: Subsample grid (simulate ROI extraction)
    t0 = time.perf_counter()
    subsampled = total_10min[::stride, ::stride]
    t_subsample = time.perf_counter() - t0
    
    return {
        "load_composites": t_load,
        "aggregate_10min": t_aggregate,
        "subsample_grid": t_subsample,
        "total_loading": t_load + t_aggregate + t_subsample,
        "grid_shape": total_10min.shape,
        "subsampled_shape": subsampled.shape,
    }, subsampled


def wradlib_worker(args):
    """Worker function for parallel wradlib adjustment on grid chunks."""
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


def profile_stage_wradlib(radar_grid: np.ndarray, n_cameras: int, n_workers: int = 1):
    """Profile: Wradlib AdjustMixed correction with optional parallelization."""
    from wradlib.adjust import AdjustMixed
    
    ny, nx = radar_grid.shape
    
    # Create coordinate grids
    lons = np.linspace(130.0, 145.0, nx)
    lats = np.linspace(30.0, 45.0, ny)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    
    # Simulate camera locations
    flat_indices = np.random.choice(ny * nx, size=n_cameras, replace=False)
    camera_lons = lon_grid.ravel()[flat_indices]
    camera_lats = lat_grid.ravel()[flat_indices]
    camera_coords = np.column_stack([camera_lons, camera_lats])
    
    # Interpolate radar values at camera locations
    from scipy.interpolate import RegularGridInterpolator
    t0 = time.perf_counter()
    interp = RegularGridInterpolator(
        (lats, lons),
        radar_grid,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    camera_vals_raw = interp(camera_coords[:, ::-1])
    t_interp_cameras = time.perf_counter() - t0
    
    # Simulate gauge observations
    obs_vals = camera_vals_raw + np.random.normal(0, 0.3, size=camera_vals_raw.shape)
    obs_vals = np.maximum(obs_vals, 0)
    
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
            nnear_raws=9,
            mingages=5,
        )
        adjusted_values = adjuster(obs_vals, radar_values)
    else:
        # Parallel (split radar grid into chunks)
        chunk_size = len(radar_values) // n_workers
        tasks = []
        for i in range(n_workers):
            start_idx = i * chunk_size
            end_idx = (i + 1) * chunk_size if i < n_workers - 1 else len(radar_values)
            chunk_coords = radar_coords[start_idx:end_idx]
            chunk_values = radar_values[start_idx:end_idx]
            tasks.append((i, chunk_coords, chunk_values, camera_coords, obs_vals, 9))
        
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(wradlib_worker, task) for task in tasks]
            results = [f.result() for f in as_completed(futures)]
        
        # Merge results
        results.sort(key=lambda x: x[0])
        adjusted_values = np.concatenate([r[1] for r in results])
    
    t_wradlib = time.perf_counter() - t0
    
    # Stage 3b: Interpolate adjusted grid back to camera locations
    t0 = time.perf_counter()
    adjusted_grid = np.full(radar_grid.shape, np.nan)
    adjusted_grid.ravel()[valid_mask] = adjusted_values
    interp_adj = RegularGridInterpolator(
        (lats, lons),
        adjusted_grid,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    camera_vals_adjusted = interp_adj(camera_coords[:, ::-1])
    t_extract_cameras = time.perf_counter() - t0
    
    return {
        "interpolate_to_cameras": t_interp_cameras,
        "wradlib_adjustment": t_wradlib,
        "extract_adjusted_cameras": t_extract_cameras,
        "total_wradlib_stage": t_interp_cameras + t_wradlib + t_extract_cameras,
        "n_radar_points": len(radar_values),
        "n_cameras": n_cameras,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path("analysis/xrain_cache"))
    parser.add_argument("--region", default="HOKAIDO001")
    parser.add_argument("--start", default="2025-09-11T05:00")
    parser.add_argument("--n-intervals", type=int, default=6, help="Number of 10-min intervals")
    parser.add_argument("--n-cameras", type=int, default=100)
    parser.add_argument("--stride", type=int, default=6, help="Grid subsampling stride")
    parser.add_argument("--workers", type=int, nargs="+", default=[1], help="Worker counts to test")
    args = parser.parse_args()
    
    print("=" * 80)
    print("Detailed Pipeline Profiling with Parallelization")
    print("=" * 80)
    print(f"Region: {args.region}")
    print(f"Cache: {args.cache_dir}")
    print(f"Start: {args.start}")
    print(f"Intervals: {args.n_intervals} × 10min")
    print(f"Cameras: {args.n_cameras}")
    print(f"Grid stride: {args.stride}")
    print(f"Worker counts to test: {args.workers}")
    print("=" * 80)
    
    start_dt = datetime.fromisoformat(args.start)
    
    # First, measure loading stage (same for all worker counts)
    print("\n### STAGE 1: Loading and Preprocessing ###")
    interval_start = start_dt
    minute_files = find_minute_files(args.cache_dir, args.region, interval_start, 10)
    
    if len(minute_files) < 10:
        print(f"ERROR: Only found {len(minute_files)}/10 files")
        return
    
    loading_stats, subsampled_grid = profile_stage_loading(minute_files, stride=args.stride)
    print(f"  Load 10×1-min files:  {loading_stats['load_composites']:.3f}s")
    print(f"  Aggregate to 10-min:  {loading_stats['aggregate_10min']:.3f}s")
    print(f"  Subsample grid:       {loading_stats['subsample_grid']:.3f}s")
    print(f"  Grid shape: {loading_stats['grid_shape']} → {loading_stats['subsampled_shape']}")
    print(f"  TOTAL LOADING:        {loading_stats['total_loading']:.3f}s")
    
    # Test wradlib stage with different worker counts
    print("\n### STAGE 2: Wradlib Correction (varying workers) ###")
    
    wradlib_results = {}
    for n_workers in args.workers:
        print(f"\n--- Testing with {n_workers} worker(s) ---")
        wradlib_stats = profile_stage_wradlib(subsampled_grid, args.n_cameras, n_workers)
        wradlib_results[n_workers] = wradlib_stats
        
        print(f"  Interpolate to cameras:    {wradlib_stats['interpolate_to_cameras']:.3f}s")
        print(f"  Wradlib AdjustMixed:       {wradlib_stats['wradlib_adjustment']:.3f}s")
        print(f"  Extract adjusted cameras:  {wradlib_stats['extract_adjusted_cameras']:.3f}s")
        print(f"  TOTAL WRADLIB STAGE:       {wradlib_stats['total_wradlib_stage']:.3f}s")
        print(f"  (Radar points: {wradlib_stats['n_radar_points']}, Cameras: {wradlib_stats['n_cameras']})")
    
    # Summary comparison
    print("\n" + "=" * 80)
    print("Summary: Worker Count Comparison")
    print("=" * 80)
    print(f"{'Workers':<10} {'Wradlib (s)':<15} {'Total Pipeline (s)':<20} {'Speedup':<10}")
    print("-" * 80)
    
    baseline_total = None
    for n_workers in sorted(wradlib_results.keys()):
        wrad_time = wradlib_results[n_workers]['wradlib_adjustment']
        total_time = loading_stats['total_loading'] + wradlib_results[n_workers]['total_wradlib_stage']
        
        if baseline_total is None:
            baseline_total = total_time
            speedup = "1.00x"
        else:
            speedup = f"{baseline_total / total_time:.2f}x"
        
        print(f"{n_workers:<10} {wrad_time:<15.3f} {total_time:<20.3f} {speedup:<10}")
    
    # Breakdown percentages (for workers=1)
    if 1 in wradlib_results:
        total_1worker = loading_stats['total_loading'] + wradlib_results[1]['total_wradlib_stage']
        print("\n" + "=" * 80)
        print("Time Breakdown (1 worker)")
        print("=" * 80)
        print(f"  Load composites:           {100 * loading_stats['load_composites'] / total_1worker:5.1f}%")
        print(f"  Aggregate 10-min:          {100 * loading_stats['aggregate_10min'] / total_1worker:5.1f}%")
        print(f"  Subsample grid:            {100 * loading_stats['subsample_grid'] / total_1worker:5.1f}%")
        print(f"  Interpolate to cameras:    {100 * wradlib_results[1]['interpolate_to_cameras'] / total_1worker:5.1f}%")
        print(f"  Wradlib adjustment:        {100 * wradlib_results[1]['wradlib_adjustment'] / total_1worker:5.1f}%")
        print(f"  Extract adjusted cameras:  {100 * wradlib_results[1]['extract_adjusted_cameras'] / total_1worker:5.1f}%")


if __name__ == "__main__":
    main()

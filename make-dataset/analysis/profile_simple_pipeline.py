#!/usr/bin/env python3
"""Simple profiling to identify bottlenecks in the camera rainfall pipeline.

Measures:
1. Time to load 10×1-minute XRAIN files (gz decompression + composite reading)
2. Time for wradlib adjustment per 10-min interval
3. Overall throughput

Usage:
    singularity exec --bind $PWD:/workspace transformers-pytorch-gpu_latest.sif \
        python3 /workspace/analysis/profile_simple_pipeline.py
"""

import gzip
import time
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
        else:
            print(f"[WARN] Missing: {pattern}")
    return files


def load_minute_composite(gz_path: Path) -> np.ndarray:
    """Load a single minute composite, return rainfall rate grid."""
    radar = composite(str(gz_path), switch=False)
    field = np.asarray(radar.comp, dtype=np.float32)
    field[field < 0] = np.nan
    return field


def profile_10min_loading(files: list[Path]):
    """Profile time to load 10 minute files."""
    t0 = time.perf_counter()
    grids = []
    for f in files:
        grid = load_minute_composite(f)
        grids.append(grid)
    elapsed = time.perf_counter() - t0
    
    # Aggregate to 10-min total
    stacked = np.stack(grids, axis=0)
    total_10min = np.nansum(stacked, axis=0) / 60.0  # mm/h → mm (10 min)
    
    return elapsed, total_10min, grids[0].shape


def profile_wradlib_adjustment(radar_grid: np.ndarray, n_cameras: int):
    """Profile wradlib AdjustMixed on a radar grid with simulated cameras."""
    from wradlib.adjust import AdjustMixed
    from scipy.interpolate import RegularGridInterpolator
    
    ny, nx = radar_grid.shape
    
    # Create coordinate grids (simplified lat/lon, not accurate)
    lons = np.linspace(130.0, 145.0, nx)
    lats = np.linspace(30.0, 45.0, ny)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    
    # Simulate camera locations (random subset)
    flat_indices = np.random.choice(ny * nx, size=n_cameras, replace=False)
    camera_lons = lon_grid.ravel()[flat_indices]
    camera_lats = lat_grid.ravel()[flat_indices]
    camera_coords = np.column_stack([camera_lons, camera_lats])
    
    # Interpolate radar values at camera locations (raw obs)
    interp = RegularGridInterpolator(
        (lats, lons),
        radar_grid,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    camera_vals_raw = interp(camera_coords[:, ::-1])  # lat, lon order
    
    # Simulate gauge observations (add noise)
    obs_vals = camera_vals_raw + np.random.normal(0, 0.3, size=camera_vals_raw.shape)
    obs_vals = np.maximum(obs_vals, 0)
    
    # Flatten radar grid (only valid points)
    flat_lons = lon_grid.ravel()
    flat_lats = lat_grid.ravel()
    flat_radar = radar_grid.ravel()
    valid_mask = np.isfinite(flat_radar)
    radar_coords = np.column_stack([flat_lons[valid_mask], flat_lats[valid_mask]])
    radar_values = flat_radar[valid_mask]
    
    # Apply wradlib adjustment
    t0 = time.perf_counter()
    adjuster = AdjustMixed(
        obs_coords=camera_coords,
        raw_coords=radar_coords,
        nnear_raws=9,
        mingages=5,
    )
    adjusted_values = adjuster(obs_vals, radar_values)
    elapsed = time.perf_counter() - t0
    
    return elapsed, len(radar_values), n_cameras


def main():
    print("=" * 70)
    print("Simple Pipeline Profiling")
    print("=" * 70)
    
    cache_dir = Path("analysis/xrain_cache")
    region = "HOKAIDO001"
    start_dt = datetime(2025, 9, 11, 5, 0)  # 2025-09-11 05:00
    n_intervals = 6  # 6 × 10min = 1 hour
    n_cameras = 100
    
    print(f"Region: {region}")
    print(f"Cache: {cache_dir}")
    print(f"Start: {start_dt.isoformat()}")
    print(f"Intervals: {n_intervals} × 10min")
    print(f"Simulated cameras: {n_cameras}")
    print("=" * 70)
    
    loading_times = []
    wradlib_times = []
    grid_sizes = []
    
    for i in range(n_intervals):
        interval_start = start_dt + timedelta(minutes=10 * i)
        print(f"\n--- Interval {i+1}/{n_intervals}: {interval_start.isoformat()} ---")
        
        # Find 10 minute files
        minute_files = find_minute_files(cache_dir, region, interval_start, 10)
        if len(minute_files) < 10:
            print(f"  [SKIP] Only found {len(minute_files)}/10 files")
            continue
        
        print(f"  Found {len(minute_files)} minute files")
        
        # Profile loading
        t_load, radar_10min, grid_shape = profile_10min_loading(minute_files)
        loading_times.append(t_load)
        grid_sizes.append(grid_shape[0] * grid_shape[1])
        print(f"  Loading 10×1-min files: {t_load:.3f}s (grid {grid_shape})")
        
        # Profile wradlib adjustment
        t_wradlib, n_radar, n_gauge = profile_wradlib_adjustment(radar_10min, n_cameras)
        wradlib_times.append(t_wradlib)
        print(f"  Wradlib AdjustMixed: {t_wradlib:.3f}s ({n_radar} radar pts, {n_gauge} gauges)")
        
        total = t_load + t_wradlib
        print(f"  TOTAL: {total:.3f}s")
    
    # Summary
    print("\n" + "=" * 70)
    print("Summary Statistics")
    print("=" * 70)
    
    if loading_times:
        print(f"Loading (10×1-min):  avg={np.mean(loading_times):.3f}s, "
              f"std={np.std(loading_times):.3f}s, total={np.sum(loading_times):.3f}s")
    
    if wradlib_times:
        print(f"Wradlib adjustment:  avg={np.mean(wradlib_times):.3f}s, "
              f"std={np.std(wradlib_times):.3f}s, total={np.sum(wradlib_times):.3f}s")
    
    if loading_times and wradlib_times:
        total_time = sum(loading_times) + sum(wradlib_times)
        load_pct = 100 * sum(loading_times) / total_time
        wrad_pct = 100 * sum(wradlib_times) / total_time
        print(f"\nTime breakdown:")
        print(f"  Loading:    {load_pct:5.1f}%")
        print(f"  Wradlib:    {wrad_pct:5.1f}%")
        print(f"\nAverage grid size: {int(np.mean(grid_sizes))} points")


if __name__ == "__main__":
    main()

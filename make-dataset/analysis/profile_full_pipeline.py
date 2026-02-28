#!/usr/bin/env python3
"""Profile the full camera rainfall correction pipeline to identify bottlenecks.

This script measures wall-clock time for each stage:
1. Loading 10-minute XRAIN composites (10 x 1-minute files)
2. Subsampling to camera locations
3. Wradlib bias correction (AdjustMixed)
4. Per-camera rainfall extraction

Usage:
    python3 analysis/profile_full_pipeline.py \
        --region CYUGOKU001 \
        --cache-dir analysis/xrain_cache \
        --start "2025-09-11T05:00" \
        --n-intervals 6
"""

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis.run_wradlib_correction import XrainAggregator


def parse_args():
    parser = argparse.ArgumentParser(description="Profile full pipeline stages")
    parser.add_argument("--region", default="CYUGOKU001", help="XRAIN region")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("analysis/xrain_cache"),
        help="XRAIN cache directory",
    )
    parser.add_argument(
        "--start",
        default="2025-09-11T05:00",
        help="Start time (10-min interval end)",
    )
    parser.add_argument(
        "--n-intervals",
        type=int,
        default=6,
        help="Number of 10-min intervals to process (default: 6 = 1 hour)",
    )
    parser.add_argument(
        "--grid-stride",
        type=int,
        default=6,
        help="Subsampling stride for radar grid",
    )
    parser.add_argument(
        "--n-cameras",
        type=int,
        default=50,
        help="Number of camera locations to simulate",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("Full Pipeline Profiling")
    print("=" * 60)
    print(f"Region: {args.region}")
    print(f"Cache: {args.cache_dir}")
    print(f"Start: {args.start}")
    print(f"Intervals: {args.n_intervals} × 10min")
    print(f"Grid stride: {args.grid_stride}")
    print(f"Simulated cameras: {args.n_cameras}")
    print("=" * 60)
    
    # Initialize aggregator
    start_dt = datetime.fromisoformat(args.start)
    aggregator = XrainAggregator(
        root=Path("xrain_data"),
        region_code=args.region,
        cache_dir=args.cache_dir,
        stride=args.grid_stride,
        min_minutes=7,
    )
    
    # Define a small radar subset (to simulate camera ROI)
    aggregator.set_subset(lon_range=(133.0, 134.0), lat_range=(34.0, 35.0))
    lon_grid, lat_grid = aggregator.subset_grids()
    
    # Simulate camera locations (random sampling from grid)
    ny, nx = lon_grid.shape
    camera_indices = np.random.choice(ny * nx, size=args.n_cameras, replace=False)
    camera_lons = lon_grid.ravel()[camera_indices]
    camera_lats = lat_grid.ravel()[camera_indices]
    camera_coords = np.column_stack([camera_lons, camera_lats])
    
    print(f"\nRadar grid shape: {lon_grid.shape} ({ny * nx} points)")
    print(f"Camera coords shape: {camera_coords.shape}")
    
    # Timings storage
    stage_times = {
        "load_10min": [],
        "subsample": [],
        "wradlib_adjust": [],
        "extract_cameras": [],
    }
    
    for i in range(args.n_intervals):
        end_time = start_dt + timedelta(minutes=10 * i)
        print(f"\n--- Interval {i+1}/{args.n_intervals}: {end_time.isoformat()} ---")
        
        # Stage 1: Load 10-minute composite (10 × 1-minute files)
        t0 = time.perf_counter()
        composite_10min, lon_sub, lat_sub = aggregator.aggregate_10min(end_time)
        t_load = time.perf_counter() - t0
        stage_times["load_10min"].append(t_load)
        print(f"  Load 10-min (10×1-min files): {t_load:.3f}s")
        
        if np.all(np.isnan(composite_10min)):
            print("  [WARN] All NaN composite, skipping further stages")
            continue
        
        # Stage 2: Subsample to camera locations (bilinear interpolation)
        t0 = time.perf_counter()
        from scipy.interpolate import RegularGridInterpolator
        interp = RegularGridInterpolator(
            (lat_sub[:, 0], lon_sub[0, :]),
            composite_10min,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        camera_vals_raw = interp(camera_coords[:, ::-1])  # lat, lon order
        t_subsample = time.perf_counter() - t0
        stage_times["subsample"].append(t_subsample)
        print(f"  Subsample to {args.n_cameras} cameras: {t_subsample:.3f}s")
        
        # Stage 3: Wradlib bias correction
        # Simulate gauge observations (add random noise to raw values)
        t0 = time.perf_counter()
        obs_vals = camera_vals_raw + np.random.normal(0, 0.5, size=camera_vals_raw.shape)
        obs_vals = np.maximum(obs_vals, 0)  # clip negative
        
        # Flatten grids for wradlib
        flat_lons = lon_sub.ravel()
        flat_lats = lat_sub.ravel()
        flat_radar = composite_10min.ravel()
        
        # Only keep valid radar points
        valid_mask = np.isfinite(flat_radar)
        radar_coords = np.column_stack([flat_lons[valid_mask], flat_lats[valid_mask]])
        radar_values = flat_radar[valid_mask]
        
        # Apply AdjustMixed (simplified)
        from wradlib.adjust import AdjustMixed
        adjuster = AdjustMixed(
            obs_coords=camera_coords,
            raw_coords=radar_coords,
            nnear_raws=9,
            mingages=5,
        )
        adjusted_flat = adjuster(obs_vals, radar_values)
        t_wradlib = time.perf_counter() - t0
        stage_times["wradlib_adjust"].append(t_wradlib)
        print(f"  Wradlib AdjustMixed ({len(radar_values)} radar points, {args.n_cameras} gauges): {t_wradlib:.3f}s")
        
        # Stage 4: Extract adjusted values at camera locations
        t0 = time.perf_counter()
        # Re-interpolate adjusted grid back to camera locations
        adjusted_grid = np.full(composite_10min.shape, np.nan)
        adjusted_grid.ravel()[valid_mask] = adjusted_flat
        interp_adj = RegularGridInterpolator(
            (lat_sub[:, 0], lon_sub[0, :]),
            adjusted_grid,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        camera_vals_adjusted = interp_adj(camera_coords[:, ::-1])
        t_extract = time.perf_counter() - t0
        stage_times["extract_cameras"].append(t_extract)
        print(f"  Extract corrected values at cameras: {t_extract:.3f}s")
        
        total = t_load + t_subsample + t_wradlib + t_extract
        print(f"  TOTAL for this interval: {total:.3f}s")
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("Summary Statistics (per 10-min interval)")
    print("=" * 60)
    for stage, times in stage_times.items():
        if not times:
            continue
        avg = np.mean(times)
        std = np.std(times)
        total_stage = np.sum(times)
        print(f"{stage:20s}: avg={avg:.3f}s, std={std:.3f}s, total={total_stage:.3f}s")
    
    all_times = [sum(stage_times[s]) for s in stage_times if stage_times[s]]
    if all_times:
        total_wall = sum(all_times)
        print(f"\n{'TOTAL (all stages)':20s}: {total_wall:.3f}s")
        print(f"{'Per interval average':20s}: {total_wall / args.n_intervals:.3f}s")
        
        # Breakdown percentages
        print("\nTime breakdown:")
        for stage in ["load_10min", "subsample", "wradlib_adjust", "extract_cameras"]:
            times = stage_times[stage]
            if times:
                pct = 100 * sum(times) / total_wall
                print(f"  {stage:20s}: {pct:5.1f}%")


if __name__ == "__main__":
    main()

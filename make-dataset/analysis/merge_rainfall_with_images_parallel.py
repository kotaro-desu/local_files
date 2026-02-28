#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Merge rainfall intensity data with image paths - Parallel version
Uses multiprocessing to process cameras in parallel
"""

import csv
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import multiprocessing as mp
from functools import partial
from collections import defaultdict

# Paths
IMAGE_CSV = Path("/home/student/e20/e205748/eff/analysis/wni_all_image_paths.csv")
CAMERA_CSV = Path("/home/student/e20/e205748/eff/xrain/livecam_with_amedas_onehot_regions.csv")
RAINFALL_DIR = Path("/home/student/e20/e205748/eff/analysis/camera_wradlib_corrected_production/camera_timeseries")
OUTPUT_CSV = Path("/home/student/e20/e205748/eff/analysis/wni_image_with_rainfall.csv")

# Rainfall columns (9 points + center average)
RAINFALL_COLS = [
    'rain_T_left', 'rain_T_center', 'rain_T_right',
    'rain_M_left', 'rain_M_center', 'rain_M_right',
    'rain_B_left', 'rain_B_center', 'rain_B_right',
    'rain_avg'
]


def load_camera_mapping() -> Dict[str, List[str]]:
    """Load mapping from location name to camera ID(s)
    
    Returns dict with location -> list of camera IDs
    (some locations have multiple cameras)
    """
    df = pd.read_csv(CAMERA_CSV)
    # Create mapping: location -> [camera_ids]
    from collections import defaultdict
    mapping = defaultdict(list)
    for _, row in df.iterrows():
        location = str(row.get('Location', '')).strip()
        camera_id = str(row.get('CameraID', '')).strip()
        if location and camera_id:
            mapping[location].append(camera_id)
    # Convert defaultdict to regular dict
    return dict(mapping)


def load_rainfall_data_for_camera(camera_id: str) -> pd.DataFrame:
    """Load rainfall data for a specific camera"""
    rainfall_file = RAINFALL_DIR / f"camera_{camera_id}.csv"
    if not rainfall_file.exists():
        return pd.DataFrame()
    
    df = pd.read_csv(rainfall_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Pivot to get one row per timestamp with columns for each point
    pivot = df.pivot_table(
        index='timestamp',
        columns='point_id',
        values='corrected_mmh',
        aggfunc='first'
    )
    
    # Calculate average across all 9 points
    point_cols = ['T_left', 'T_center', 'T_right', 
                  'M_left', 'M_center', 'M_right',
                  'B_left', 'B_center', 'B_right']
    available_cols = [col for col in point_cols if col in pivot.columns]
    if available_cols:
        pivot['avg'] = pivot[available_cols].mean(axis=1)
    else:
        pivot['avg'] = None
    
    return pivot


def parse_timestamp_from_path(path: str) -> datetime:
    """Extract timestamp from image path like '20250601051000.webp'"""
    filename = Path(path).stem
    # Format: YYYYMMDDHHmmss
    return datetime.strptime(filename, '%Y%m%d%H%M%S')


def process_camera_chunk(args: Tuple[str, List[Tuple[str, str, datetime]], Dict[str, List[str]]]) -> List[Tuple]:
    """Process a chunk of images for one camera in parallel"""
    location, image_rows, loc_to_ids = args
    
    camera_ids = loc_to_ids.get(location, [])
    if not camera_ids:
        # No camera ID found - return rows with NaN
        return [(path, compressed, timestamp, *([None] * 10)) 
                for path, compressed, timestamp in image_rows]
    
    # Load rainfall data for all cameras at this location and merge
    all_rainfall_dfs = []
    for camera_id in camera_ids:
        rainfall_df = load_rainfall_data_for_camera(camera_id)
        if not rainfall_df.empty:
            all_rainfall_dfs.append(rainfall_df)
    
    if not all_rainfall_dfs:
        # No rainfall data - return rows with NaN
        return [(path, compressed, timestamp, *([None] * 10)) 
                for path, compressed, timestamp in image_rows]
    
    # Merge all rainfall dataframes (average if multiple cameras at same location)
    if len(all_rainfall_dfs) == 1:
        rainfall_df = all_rainfall_dfs[0]
    else:
        # Average across multiple cameras at the same location
        combined = pd.concat(all_rainfall_dfs)
        rainfall_df = combined.groupby(combined.index).mean()
    
    # Build quick index set for fast membership tests
    idx = rainfall_df.index

    def get_nearby_row(ts: datetime):
        """Return Series at exact ts, or within +/- 1 minute if available.
        Preference order: exact, ts-1min, ts+1min.
        """
        if ts in idx:
            return rainfall_df.loc[ts]
        ts_m1 = ts - timedelta(minutes=1)
        if ts_m1 in idx:
            return rainfall_df.loc[ts_m1]
        ts_p1 = ts + timedelta(minutes=1)
        if ts_p1 in idx:
            return rainfall_df.loc[ts_p1]
        return None

    results = []
    for path, compressed, timestamp in image_rows:
        # Find matching rainfall data (exact timestamp match, else +/-1 minute)
        row = get_nearby_row(timestamp)
        if row is not None:
            rainfall_values = [
                row.get('T_left'), row.get('T_center'), row.get('T_right'),
                row.get('M_left'), row.get('M_center'), row.get('M_right'),
                row.get('B_left'), row.get('B_center'), row.get('B_right'),
                row.get('avg')
            ]
        else:
            rainfall_values = [None] * 10
        
        results.append((path, compressed, timestamp, *rainfall_values))
    
    return results


def process_images_parallel(num_workers: int = 50) -> None:
    """Main processing function with parallel execution"""
    print("=" * 80, flush=True)
    print("Merging Rainfall Data with Image Paths (PARALLEL)", flush=True)
    print("=" * 80, flush=True)
    
    # Step 1: Load camera mapping
    print("\n[1/4] Loading camera mapping...", flush=True)
    loc_to_ids = load_camera_mapping()
    total_cameras = sum(len(ids) for ids in loc_to_ids.values())
    print(f"  Loaded {len(loc_to_ids)} locations with {total_cameras} cameras total", flush=True)
    multi_camera_locs = [loc for loc, ids in loc_to_ids.items() if len(ids) > 1]
    if multi_camera_locs:
        print(f"  {len(multi_camera_locs)} locations have multiple cameras", flush=True)
    
    # Step 2: Load image paths and parse timestamps
    print("\n[2/4] Loading image paths...", flush=True)
    df_images = pd.read_csv(IMAGE_CSV)
    print(f"  Total images: {len(df_images):,}", flush=True)
    
    # Parse timestamps and extract locations
    print("\n[3/4] Parsing timestamps and grouping by location...", flush=True)
    image_data = []
    for _, row in df_images.iterrows():
        path = row['path']
        compressed = row['compressed']
        try:
            timestamp = parse_timestamp_from_path(path)
            # Extract location from path (second directory level)
            parts = Path(path).parts
            if len(parts) >= 2:
                location = parts[1]  # e.g., "JR阪和線 堺市駅 上空"
                image_data.append((location, path, compressed, timestamp))
        except:
            continue
    
    print(f"  Successfully parsed {len(image_data):,} images", flush=True)
    
    # Group by location
    location_groups = defaultdict(list)
    for location, path, compressed, timestamp in image_data:
        location_groups[location].append((path, compressed, timestamp))
    
    print(f"  Grouped into {len(location_groups)} locations", flush=True)
    
    # Step 3: Process in parallel
    print(f"\n[4/4] Processing with {num_workers} workers...", flush=True)
    
    # Prepare chunks for parallel processing
    chunks = [(loc, rows, loc_to_ids) for loc, rows in location_groups.items()]
    
    # Process in parallel
    with mp.Pool(processes=num_workers) as pool:
        results_list = []
        for i, result in enumerate(pool.imap_unordered(process_camera_chunk, chunks, chunksize=1)):
            results_list.extend(result)
            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(chunks)} locations ({len(results_list):,} images so far)...", flush=True)
    
    print(f"\n  Total processed images: {len(results_list):,}", flush=True)
    
    # Step 4: Write output
    print("\n[5/5] Writing output CSV...", flush=True)
    with OUTPUT_CSV.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'compressed', 'timestamp'] + RAINFALL_COLS)
        for row in sorted(results_list, key=lambda x: x[0]):  # Sort by path
            writer.writerow(row)
    
    print(f"\n✅ Output written to: {OUTPUT_CSV}", flush=True)
    print(f"   Total rows: {len(results_list):,}", flush=True)
    
    # Statistics
    non_null_count = sum(1 for row in results_list if row[3] is not None)
    print(f"   Rows with rainfall data: {non_null_count:,} ({non_null_count/len(results_list)*100:.1f}%)", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    import time
    start_time = time.time()
    
    process_images_parallel(num_workers=50)
    
    elapsed = time.time() - start_time
    print(f"\n⏱️  Total execution time: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")

#!/usr/bin/env python3
"""Assign XRAIN regions to cameras based on their coordinates.

This script assigns each camera to the appropriate XRAIN region(s) based on
actual radar coverage. Cameras may be assigned to multiple regions if they
fall within overlapping coverage areas.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


# XRAIN region bounds (from actual radar data)
XRAIN_REGIONS = {
    'HOKAIDO001': {
        'name': '北海道',
        'lat_range': (40.667, 48.000),
        'lon_range': (136.000, 148.000),
    },
    'TOHOKU0001': {
        'name': '東北',
        'lat_range': (36.000, 42.000),
        'lon_range': (135.000, 148.000),
    },
    'KANTO00001': {
        'name': '関東',
        'lat_range': (30.667, 37.333),
        'lon_range': (134.000, 144.000),
    },
    'CYUGOKU001': {
        'name': '中国',
        'lat_range': (28.667, 39.333),
        'lon_range': (130.000, 136.000),
    },
    'KYUSYU0001': {
        'name': '九州',
        'lat_range': (28.000, 36.667),
        'lon_range': (125.000, 133.000),
    },
    'OKINAWA001': {
        'name': '沖縄',
        'lat_range': (23.333, 29.333),
        'lon_range': (123.000, 131.000),
    }
}


def point_in_region(lat: float, lon: float, region_code: str, margin: float = 0.1) -> bool:
    """Check if a point falls within a region's bounds with margin.
    
    Args:
        lat: Latitude in degrees
        lon: Longitude in degrees
        region_code: XRAIN region code
        margin: Margin to add to bounds in degrees (default 0.1°)
    
    Returns:
        True if point is within region bounds (with margin)
    """
    region = XRAIN_REGIONS[region_code]
    lat_min, lat_max = region['lat_range']
    lon_min, lon_max = region['lon_range']
    
    return (
        (lat_min - margin) <= lat <= (lat_max + margin) and
        (lon_min - margin) <= lon <= (lon_max + margin)
    )


def assign_regions_to_camera(lat: float, lon: float, margin: float = 0.1) -> List[str]:
    """Assign XRAIN regions to a camera based on its coordinates.
    
    Args:
        lat: Camera latitude in degrees
        lon: Camera longitude in degrees
        margin: Margin to add to bounds in degrees
    
    Returns:
        List of region codes that cover this camera
    """
    regions = []
    for region_code in XRAIN_REGIONS.keys():
        if point_in_region(lat, lon, region_code, margin):
            regions.append(region_code)
    return regions


def assign_regions_to_cameras(
    input_csv: Path,
    output_csv: Path,
    margin: float = 0.1,
) -> None:
    """Assign XRAIN regions to all cameras and save to new CSV.
    
    Args:
        input_csv: Path to input camera CSV
        output_csv: Path to output CSV with region assignments
        margin: Margin to add to region bounds in degrees
    """
    print(f"Loading cameras from {input_csv}")
    df = pd.read_csv(input_csv)
    
    print(f"Total cameras: {len(df)}")
    
    # Assign regions to each camera
    region_assignments = []
    for _, row in df.iterrows():
        lat = row['Latitude']
        lon = row['Longitude']
        regions = assign_regions_to_camera(lat, lon, margin)
        
        # Join multiple regions with comma
        region_str = ','.join(regions) if regions else 'NONE'
        region_assignments.append(region_str)
    
    # Add region column
    df['xrain_regions'] = region_assignments
    
    # Statistics
    print("\n=== 地域割り当て統計 ===")
    
    # Count cameras by region
    region_counts = {}
    no_region_count = 0
    multi_region_count = 0
    
    for regions_str in region_assignments:
        if regions_str == 'NONE':
            no_region_count += 1
            continue
        
        regions = regions_str.split(',')
        if len(regions) > 1:
            multi_region_count += 1
        
        for region in regions:
            region_counts[region] = region_counts.get(region, 0) + 1
    
    print(f"\n各地域のカメラ数:")
    for region_code in sorted(XRAIN_REGIONS.keys()):
        count = region_counts.get(region_code, 0)
        name = XRAIN_REGIONS[region_code]['name']
        print(f"  {region_code} ({name:6s}): {count:4d} cameras")
    
    print(f"\n地域なし: {no_region_count} cameras")
    print(f"複数地域: {multi_region_count} cameras")
    
    # Show samples
    print("\n=== サンプル（複数地域に該当するカメラ） ===")
    multi_region_df = df[df['xrain_regions'].str.contains(',')]
    if len(multi_region_df) > 0:
        for _, row in multi_region_df.head(10).iterrows():
            print(f"{row['Location']:20s} ({row['Latitude']:.2f}°N, {row['Longitude']:.2f}°E) -> {row['xrain_regions']}")
    else:
        print("複数地域のカメラなし")
    
    print("\n=== サンプル（地域なしカメラ） ===")
    no_region_df = df[df['xrain_regions'] == 'NONE']
    if len(no_region_df) > 0:
        for _, row in no_region_df.head(5).iterrows():
            print(f"{row['Location']:20s} ({row['Latitude']:.2f}°N, {row['Longitude']:.2f}°E)")
    else:
        print("地域なしのカメラなし")
    
    # Save
    print(f"\nSaving to {output_csv}")
    df.to_csv(output_csv, index=False)
    print("完了!")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Assign XRAIN regions to cameras')
    parser.add_argument(
        '--input',
        type=Path,
        default=Path('xrain/livecam_with_amedas_onehot.csv'),
        help='Input camera CSV path'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('xrain/livecam_with_amedas_onehot_regions.csv'),
        help='Output CSV path with region assignments'
    )
    parser.add_argument(
        '--margin',
        type=float,
        default=0.1,
        help='Margin to add to region bounds in degrees (default: 0.1)'
    )
    
    args = parser.parse_args()
    
    assign_regions_to_cameras(args.input, args.output, args.margin)

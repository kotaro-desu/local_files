#!/usr/bin/env python3
"""
Extract XRAIN data for all AMeDAS stations and cache as CSV
This avoids repeated tar/gzip decompression during evaluation

Output format:
  datetime,prec_no,block_no,station_name,lat,lon,pixel_x,pixel_y,rainfall_mm,qf,method

Where method is one of: n1, n4, n8, n4ring, n4corners
"""
import sys
import json
import tarfile
import gzip
import csv
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

# Import xrain modules
sys.path.insert(0, str(Path(__file__).parent.parent))
from xrain.geo import latlon_to_xy, neighborhood_values, GeoBounds


# Constants for XRAIN grid
XRAIN_WIDTH = 3712
XRAIN_HEIGHT = 4757
XRAIN_BOUNDS = GeoBounds()  # Default bounds


class Station:
    def __init__(self, data: dict):
        self.name = data.get('name', 'Unknown')
        self.prec_no = data.get('prec_no')
        self.block_no = data.get('block_no')
        
        # Convert lat/lon from degrees+minutes to decimal if needed
        if 'lat' in data and 'lon' in data:
            self.lat = float(data['lat'])
            self.lon = float(data['lon'])
        elif 'lat_deg' in data and 'lat_min' in data:
            self.lat = float(data['lat_deg']) + float(data['lat_min']) / 60.0
            self.lon = float(data['lon_deg']) + float(data['lon_min']) / 60.0
        else:
            self.lat = None
            self.lon = None
        
        # Pre-compute pixel coordinates
        if self.lat is not None and self.lon is not None:
            self.px, self.py = latlon_to_xy(self.lon, self.lat, XRAIN_WIDTH, XRAIN_HEIGHT, XRAIN_BOUNDS)
        else:
            self.px, self.py = -1, -1


def decode_cx16_frame(gz_bytes: bytes, width: int = 3712, height: int = 4757) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decode composite-cx 16-bit XRAIN data
    Returns: (rainfall_mm, qf)
    """
    body = gzip.decompress(gz_bytes)
    u16 = np.frombuffer(body, dtype='>u2').reshape(height, width)
    
    # Extract QF and rainfall
    qf = (u16 >> 12).astype(np.uint8)
    raw = (u16 & 0x0FFF).astype(np.int32)
    
    # Handle special values
    rain = raw.astype(np.float32) * 0.1
    rain[raw >= 0xFFB] = np.nan  # 0xFFB, 0xFFC, etc. = missing
    
    return rain, qf


def load_stations(json_path: str) -> List[Station]:
    """Load station list from JSON"""
    with open(json_path, 'r', encoding='utf-8') as f:
        content = json.load(f)
    
    # Handle different JSON formats
    if 'data' in content:
        data = content['data']
    else:
        data = content
    
    stations = []
    for item in data:
        try:
            s = Station(item)
            if s.lat is not None and s.lon is not None:
                stations.append(s)
        except Exception as e:
            print(f"Warning: Failed to load station: {e}")
    
    return stations


def find_xrain_files(xrain_dirs: List[str]) -> Dict[str, str]:
    """
    Find all XRAIN tar files and organize by datetime
    Returns: {datetime_str: tar_path}
    """
    files = defaultdict(list)
    
    for dir_path in xrain_dirs:
        p = Path(dir_path)
        if not p.exists():
            print(f"Warning: Directory not found: {dir_path}")
            continue
        
        for tar_path in p.glob("*.tar"):
            files[dir_path].append(tar_path)
    
    # Build datetime -> tar_path mapping
    datetime_map = {}
    for dir_path, tar_list in files.items():
        for tar_path in tar_list:
            # Parse datetime from filename
            # Example: composite_cx_20250601000000.tar
            stem = tar_path.stem
            if 'composite_cx_' in stem:
                dt_str = stem.split('composite_cx_')[1]
                datetime_map[dt_str] = str(tar_path)
    
    return datetime_map


def generate_datetimes(start: str, end: str) -> List[str]:
    """
    Generate all 10-minute interval datetime strings
    Format: YYYYMMDDHHmmss
    """
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    
    datetimes = []
    current = start_dt
    while current <= end_dt:
        datetimes.append(current.strftime("%Y%m%d%H%M%S"))
        current += timedelta(minutes=10)
    
    return datetimes


def find_member_in_tar(tar: tarfile.TarFile, datetime_str: str) -> Optional[tarfile.TarInfo]:
    """
    Find the .gz member in tar that matches the datetime string
    Expected format in tar: REGION-YYYYMMDD-HHMM-G###-EL######.gz
    """
    for member in tar.getmembers():
        if datetime_str in member.name and member.name.endswith('.gz'):
            return member
    return None


def extract_station_data(
    tar_path: str,
    datetime_str: str,
    stations: List[Station],
    qf_mask: int = 8
) -> List[Dict]:
    """
    Extract rainfall data for all stations from one XRAIN frame
    Returns list of records (one per station per sampling method)
    """
    records = []
    
    try:
        with tarfile.open(tar_path, 'r') as tar:
            member = find_member_in_tar(tar, datetime_str)
            if member is None:
                return records
            
            gz_bytes = tar.extractfile(member).read()
            rain, qf = decode_cx16_frame(gz_bytes)
            
            # Apply QF mask
            if qf_mask > 0:
                mask = (qf < qf_mask)
                rain_masked = rain.copy()
                rain_masked[~mask] = np.nan
            else:
                rain_masked = rain
            
            # Extract for each station
            for station in stations:
                if station.px < 0 or station.py < 0:
                    continue
                
                dt_iso = datetime.strptime(datetime_str, "%Y%m%d%H%M%S").isoformat()
                
                # Sample with different methods using neighborhood_values
                methods = {
                    'n1': neighborhood_values(rain_masked, station.px, station.py, mode='n1', nodata=None),
                    'n4': neighborhood_values(rain_masked, station.px, station.py, mode='n4', nodata=None),
                    'n8': neighborhood_values(rain_masked, station.px, station.py, mode='n8', nodata=None),
                    'n4ring': neighborhood_values(rain_masked, station.px, station.py, mode='n4ring', nodata=None),
                    'n4corners': neighborhood_values(rain_masked, station.px, station.py, mode='n4corners', nodata=None)
                }
                
                for method, value in methods.items():
                    qf_val = int(qf[station.py, station.px]) if 0 <= station.py < qf.shape[0] and 0 <= station.px < qf.shape[1] else 15
                    
                    records.append({
                        'datetime': dt_iso,
                        'prec_no': station.prec_no,
                        'block_no': station.block_no,
                        'station_name': station.name,
                        'lat': station.lat,
                        'lon': station.lon,
                        'pixel_x': station.px,
                        'pixel_y': station.py,
                        'rainfall_mm': float(value) if not np.isnan(value) else np.nan,
                        'qf': qf_val,
                        'method': method
                    })
    
    except Exception as e:
        print(f"Error processing {tar_path}: {e}")
    
    return records


def main():
    # Configuration
    STATIONS_JSON = "JMA/legacy_parsed/stations_legacy_normalized_20250914_094552.json"
    XRAIN_DIRS = [
        "xrain_data_segmented/composite_cx_HOKAIDO",
        "xrain_data_segmented/composite_cx_TOHOKU",
        "xrain_data_segmented/composite_cx_KANTO",
        "xrain_data_segmented/composite_cx_CYUGOKU",
        "xrain_data_segmented/composite_cx_KYUSYU",
        "xrain_data_segmented/composite_cx_OKINAWA"
    ]
    START_DATE = "2025-06-01"
    END_DATE = "2025-09-10"
    OUTPUT_CSV = "xrain/xrain_cache_all_stations.csv"
    QF_MASK = 8
    
    print("=" * 70)
    print("XRAIN Data CSV Cache Generation")
    print("=" * 70)
    print(f"Stations: {STATIONS_JSON}")
    print(f"XRAIN dirs: {len(XRAIN_DIRS)} regions")
    print(f"Period: {START_DATE} to {END_DATE}")
    print(f"QF mask: {QF_MASK}")
    print(f"Output: {OUTPUT_CSV}")
    print("=" * 70)
    print()
    
    # Load stations
    print("Loading stations...")
    stations = load_stations(STATIONS_JSON)
    print(f"Loaded {len(stations)} stations with valid coordinates")
    
    # Find XRAIN files
    print("\nScanning XRAIN directories...")
    datetime_map = find_xrain_files(XRAIN_DIRS)
    print(f"Found {len(datetime_map)} XRAIN tar files")
    
    # Generate target datetimes
    print("\nGenerating datetime list...")
    target_datetimes = generate_datetimes(START_DATE, END_DATE)
    print(f"Need data for {len(target_datetimes)} time slots (10-min intervals)")
    
    # Find available datetimes
    available = [dt for dt in target_datetimes if dt in datetime_map]
    print(f"Available: {len(available)} / {len(target_datetimes)} ({100*len(available)/len(target_datetimes):.1f}%)")
    
    if len(available) == 0:
        print("\n❌ No XRAIN data found!")
        return
    
    # Extract data
    print(f"\nExtracting data for {len(stations)} stations × {len(available)} times...")
    all_records = []
    
    for idx, dt_str in enumerate(available):
        if idx % 100 == 0:
            print(f"  Progress: {idx}/{len(available)} ({100*idx/len(available):.1f}%)")
        tar_path = datetime_map[dt_str]
        records = extract_station_data(tar_path, dt_str, stations, qf_mask=QF_MASK)
        all_records.extend(records)
    
    # Save to CSV
    print(f"\nTotal records: {len(all_records)}")
    print(f"Saving to {OUTPUT_CSV}...")
    Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    
    if all_records:
        with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['datetime', 'prec_no', 'block_no', 'station_name', 'lat', 'lon', 
                         'pixel_x', 'pixel_y', 'rainfall_mm', 'qf', 'method']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_records)
    
    print(f"\n✅ Cache created successfully!")
    file_size = Path(OUTPUT_CSV).stat().st_size / 1024 / 1024
    print(f"File size: {file_size:.1f} MB")
    print(f"\nSample data (first 10 records):")
    for i, rec in enumerate(all_records[:10]):
        print(f"  {rec}")
    
    # Summary statistics
    rainfall_values = [r['rainfall_mm'] for r in all_records if not np.isnan(r['rainfall_mm'])]
    if rainfall_values:
        print(f"\nRainfall statistics:")
        print(f"  Valid values: {len(rainfall_values)} / {len(all_records)} ({100*len(rainfall_values)/len(all_records):.1f}%)")
        print(f"  Min: {min(rainfall_values):.2f} mm")
        print(f"  Max: {max(rainfall_values):.2f} mm")
        print(f"  Mean: {sum(rainfall_values)/len(rainfall_values):.2f} mm")


if __name__ == "__main__":
    main()

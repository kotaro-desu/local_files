#!/usr/bin/env python3
"""
XRAINデータから各AMeDAS観測所の地点データを抽出してCSVに保存

目的：
- 評価時に毎回tar.gzを展開するのは遅いため、事前に必要な地点のデータを抽出
- 各観測所につき1つのCSVファイルを生成（prec{prec_no}_block{block_no:04d}.csv）
- 複数の近傍サンプリング手法のデータを同時に保存

出力形式：
datetime,rainfall_n1,rainfall_n4,rainfall_n8,rainfall_n4ring,rainfall_n4corners,pixel_x,pixel_y

注意：
- このコードは8ビットXRAINデータ用です（16ビット形式ではありません）
- シグネチャ0x8001があってもデータは8ビット/ピクセルです
"""

import tarfile
import gzip
import csv
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Optional, Dict
import numpy as np
import json

from geo import latlon_to_xy, neighborhood_values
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
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

# Import xrain modules
sys.path.insert(0, str(Path(__file__).parent.parent))
from xrain.geo import latlon_to_xy, neighborhood_values, GeoBounds

# Constants
XRAIN_WIDTH = 4757
XRAIN_HEIGHT = 3712
XRAIN_BOUNDS = GeoBounds()
HEADER_LEN = 4  # Header length in bytes
QF_MASK = 8  # Quality flag mask


class Station:
    """AMeDAS観測所情報とピクセル座標"""
    def __init__(self, name: str, lat: float, lon: float, prec_no: int, block_no: int):
        self.name = name
        self.lat = lat
        self.lon = lon
        self.prec_no = prec_no
        self.block_no = block_no
        # ピクセル座標を事前計算
        self.px, self.py = latlon_to_xy(lat, lon)


# XRAINデータ形式パラメータ（8ビット形式）
HEADER_LEN = 64  # 64バイト固定ヘッダー
HEIGHT = 3712
WIDTH = 4757
NODATA_VALUE = 128  # 8ビット形式での欠測値
    
    def csv_path(self, base_dir: Path) -> Path:
        """Generate CSV file path for this station"""
        try:
            block_int = int(self.block_no)
            block_fmt = f"{block_int:05d}"  # 5-digit zero padding
        except:
            block_fmt = str(self.block_no)
        
        return base_dir / f"xrain_prec{int(self.prec_no)}_block{block_fmt}.csv"


def infer_header_and_shape(tar_path: Path) -> Tuple[int, int, int]:
    """
    Infer header length and image dimensions from multiple frames in tar
    Returns: (header_len, height, width)
    """
    from collections import Counter
    
    prefer_hw = (3712, 4757)
    
    # Sample first 20 frames (more samples for better inference)
    samples = []
    with tarfile.open(tar_path, 'r') as tar:
        members = [m for m in tar.getmembers() if m.name.endswith('.gz')]
        for member in members[:20]:
            gz_bytes = tar.extractfile(member).read()
            body = gzip.decompress(gz_bytes)
            samples.append(body)
    
    if not samples:
        raise ValueError("No samples found in tar")
    
    # Try different header lengths and count how many samples match
    best = None
    best_score = (-10**9, -10**9, -10**9)
    
    for k in range(0, 4097, 4):
        dim_counts = Counter()
        ok = 0
        for s in samples:
            n = len(s) - k
            if n <= 0 or (n % 2) != 0:
                continue  # Skip invalid samples
            cells = n // 2
            # Check if it matches preferred dimensions
            h, w = prefer_hw
            if cells == h * w:
                dim_counts[(h, w)] += 1
                ok += 1
        
        if ok == 0:
            continue  # No matching samples for this header length
        
        if not dim_counts:
            continue
            
        (h, w), cnt = dim_counts.most_common(1)[0]
        prox = - (abs(h - prefer_hw[0]) + abs(w - prefer_hw[1]))
        score = (ok, cnt, prox)
        
        if score > best_score:
            best_score = score
            best = (k, h, w)
    
    if best is None:
        raise RuntimeError(
            f"Failed to infer header/shape from tar samples\n"
            f"Sample sizes: {[len(s) for s in samples[:5]]}\n"
            f"Expected (16-bit): {prefer_hw[0] * prefer_hw[1] * 2} bytes + header"
        )
    
    logging.info(f"Inferred: header={best[0]} bytes, dimensions={best[1]}x{best[2]} (matched {best_score[0]}/{len(samples)} samples)")
    return best


def decode_cx16_frame(gz_bytes: bytes, header_len: int, height: int, width: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Decode composite-cx 16-bit XRAIN data according to specification
    
    Args:
        gz_bytes: Compressed data bytes
        header_len: Header length in bytes (inferred from samples)
        height: Image height in pixels
        width: Image width in pixels
    
    Returns: (rainfall_mm_per_hour, quality_flag) or None if size mismatch
    """
    body = gzip.decompress(gz_bytes)
    
    # Skip header
    data = body[header_len:]
    expected_len = height * width * 2
    
    if len(data) != expected_len:
        # Size mismatch - skip this frame (same as evaluate_by_region_time.py)
        return None
    
    # Parse as 16-bit big-endian integers
    u16 = np.frombuffer(data, dtype='>u2').reshape(height, width)
    
    # Extract Quality Flag (upper 4 bits: bit 15-12)
    qf = ((u16 >> 12) & 0xF).astype(np.uint8)
    
    # Extract rainfall data (lower 12 bits: bit 11-0)
    raw = (u16 & 0x0FFF).astype(np.int32)
    
    # Convert to mm/h according to specification
    rain = raw.astype(np.float32) * 0.1
    
    # Handle special values
    rain[raw == 0xFFA] = 409.0  # 409.0 mm/h or higher
    rain[(raw == 0xFFB) | (raw == 0xFFC)] = np.nan  # Out of range or missing
    
    return rain, qf


def load_stations(json_path: str) -> List[Station]:
    """Load station list from JSON"""
    logging.info(f"Loading stations from {json_path}")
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
            logging.warning(f"Failed to load station: {e}")
    
    logging.info(f"Loaded {len(stations)} stations with valid coordinates")
    return stations


def find_tar_files(xrain_dirs: List[str]) -> List[Path]:
    """Find all XRAIN tar files"""
    tar_files = []
    
    for dir_path in xrain_dirs:
        p = Path(dir_path)
        if not p.exists():
            logging.warning(f"Directory not found: {dir_path}")
            continue
        
        tars = sorted(p.glob("*.tar"))
        logging.info(f"Found {len(tars)} tar files in {dir_path}")
        tar_files.extend(tars)
    
    return tar_files


def parse_datetime_from_filename(filename: str) -> Optional[str]:
    """
    Parse datetime from XRAIN filename
    Example: HOKAIDO001-20250601-0010-G000-EL000000.gz
    Returns: YYYYMMDDHHmm format for 10-minute interval
    """
    parts = filename.split('-')
    if len(parts) < 3:
        return None
    
    try:
        date_str = parts[1]  # 20250601
        time_str = parts[2]  # 0010 (minute since midnight)
        
        # Convert minute-of-day to HH:MM
        minutes = int(time_str)
        hours = minutes // 60
        mins = minutes % 60
        
        # Round to 10-minute intervals
        mins = (mins // 10) * 10
        
        datetime_str = f"{date_str}{hours:02d}{mins:02d}"
        return datetime_str
    except:
        return None


def extract_station_data_from_tar(
    tar_path: Path,
    stations: List[Station],
    header_len: int,
    height: int,
    width: int,
    qf_mask: int = QF_MASK
) -> Dict[int, List[Dict]]:
    """
    Extract XRAIN data for all stations from one tar file
    Args:
        tar_path: Path to tar file
        stations: List of Station objects
        header_len: Header length (pre-inferred)
        height: Image height (pre-inferred)
        width: Image width (pre-inferred)
        qf_mask: Quality flag mask
    Returns: {station_index: [records]}
    """
    station_records = defaultdict(list)
    processed_count = 0
    
    logging.info(f"Processing {tar_path.name}...")
    
    try:
        with tarfile.open(tar_path, 'r') as tar:
            members = [m for m in tar.getmembers() if m.name.endswith('.gz')]
            logging.info(f"  Found {len(members)} frames")
            
            for idx, member in enumerate(members):
                if idx % 100 == 0 and idx > 0:
                    logging.info(f"  Progress: {idx}/{len(members)} frames")
                
                # Parse datetime from filename
                filename = Path(member.name).name
                datetime_str = parse_datetime_from_filename(filename)
                if datetime_str is None:
                    continue
                
                try:
                    dt_iso = datetime.strptime(datetime_str, "%Y%m%d%H%M").isoformat()
                except:
                    continue
                
                # Decode frame
                try:
                    gz_bytes = tar.extractfile(member).read()
                    result = decode_cx16_frame(gz_bytes, header_len, height, width)
                    
                    if result is None:
                        # Size mismatch - skip this frame
                        continue
                    
                    rain, qf = result
                    
                    # Apply QF mask
                    if qf_mask > 0:
                        mask = (qf & qf_mask) != 0
                        rain_masked = rain.copy()
                        rain_masked[~mask] = np.nan
                    else:
                        rain_masked = rain
                    
                    # Extract for each station
                    for st_idx, station in enumerate(stations):
                        if station.px < 0 or station.py < 0:
                            continue
                        
                        # Check bounds
                        if not (0 <= station.px < width and 0 <= station.py < height):
                            continue
                        
                        # Sample with different methods
                        try:
                            n1_val = neighborhood_values(rain_masked, station.px, station.py, mode='n1', nodata=None)
                            n4_val = neighborhood_values(rain_masked, station.px, station.py, mode='n4', nodata=None)
                            n8_val = neighborhood_values(rain_masked, station.px, station.py, mode='n8', nodata=None)
                            n4ring_val = neighborhood_values(rain_masked, station.px, station.py, mode='n4ring', nodata=None)
                            n4corners_val = neighborhood_values(rain_masked, station.px, station.py, mode='n4corners', nodata=None)
                            
                            qf_val = int(qf[station.py, station.px])
                            
                            record = {
                                'datetime': dt_iso,
                                'rainfall_n1': float(n1_val) if not np.isnan(n1_val) else '',
                                'rainfall_n4': float(n4_val) if not np.isnan(n4_val) else '',
                                'rainfall_n8': float(n8_val) if not np.isnan(n8_val) else '',
                                'rainfall_n4ring': float(n4ring_val) if not np.isnan(n4ring_val) else '',
                                'rainfall_n4corners': float(n4corners_val) if not np.isnan(n4corners_val) else '',
                                'qf': qf_val,
                                'pixel_x': station.px,
                                'pixel_y': station.py
                            }
                            
                            station_records[st_idx].append(record)
                        except Exception as e:
                            logging.debug(f"Failed to sample station {station.name}: {e}")
                            continue
                    
                    processed_count += 1
                    
                except Exception as e:
                    logging.debug(f"Failed to decode frame {filename}: {e}")
                    continue
    
    except Exception as e:
        logging.error(f"Failed to process tar {tar_path}: {e}")
    
    logging.info(f"  Processed {processed_count} frames successfully")
    return station_records


def save_station_records(
    station: Station,
    records: List[Dict],
    output_dir: Path,
    append: bool = True
):
    """Save records for one station to CSV"""
    csv_path = station.csv_path(output_dir)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Sort by datetime
    records = sorted(records, key=lambda x: x['datetime'])
    
    mode = 'a' if append and csv_path.exists() else 'w'
    write_header = (mode == 'w')
    
    with open(csv_path, mode, newline='', encoding='utf-8') as f:
        fieldnames = ['datetime', 'rainfall_n1', 'rainfall_n4', 'rainfall_n8', 
                     'rainfall_n4ring', 'rainfall_n4corners', 'qf', 'pixel_x', 'pixel_y']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        if write_header:
            writer.writeheader()
        
        writer.writerows(records)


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
    OUTPUT_DIR = Path("xrain/station_data")
    
    print("=" * 70)
    print("XRAIN Data Extraction by Station")
    print("=" * 70)
    print(f"Stations: {STATIONS_JSON}")
    print(f"XRAIN dirs: {len(XRAIN_DIRS)} regions")
    print(f"Output: {OUTPUT_DIR}")
    print(f"QF mask: {QF_MASK}")
    print("=" * 70)
    print()
    
    # Load stations
    stations = load_stations(STATIONS_JSON)
    
    # Find tar files
    tar_files = find_tar_files(XRAIN_DIRS)
    logging.info(f"Total tar files: {len(tar_files)}")
    
    if len(tar_files) == 0:
        logging.error("No XRAIN tar files found!")
        return 1
    
    # Process each tar file
    for tar_idx, tar_path in enumerate(tar_files):
        logging.info(f"\n[{tar_idx+1}/{len(tar_files)}] Processing {tar_path.name}")
        
        # Infer header and dimensions from this tar file
        try:
            header_len, height, width = infer_header_and_shape(tar_path)
        except Exception as e:
            logging.error(f"Failed to infer format for {tar_path.name}: {e}")
            continue
        
        # Extract data
        station_records = extract_station_data_from_tar(
            tar_path, stations, header_len, height, width, qf_mask=QF_MASK
        )
        
        # Save each station's data
        saved_count = 0
        for st_idx, records in station_records.items():
            if records:
                station = stations[st_idx]
                save_station_records(station, records, OUTPUT_DIR, append=True)
                saved_count += 1
        
        logging.info(f"  Saved data for {saved_count} stations")
    
    # Summary
    print("\n" + "=" * 70)
    print("Extraction Complete!")
    print("=" * 70)
    
    # Count output files
    output_files = list(OUTPUT_DIR.glob("xrain_prec*.csv"))
    print(f"Total station files created: {len(output_files)}")
    
    if output_files:
        total_size = sum(f.stat().st_size for f in output_files)
        print(f"Total size: {total_size / 1024 / 1024:.1f} MB")
        
        # Show sample
        sample_file = output_files[0]
        print(f"\nSample file: {sample_file.name}")
        with open(sample_file, 'r') as f:
            for i, line in enumerate(f):
                if i >= 10:
                    break
                print(f"  {line.rstrip()}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Test XRAIN extraction on a single tar file
"""
import sys
import logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Set DEBUG logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(levelname)s %(message)s')

from xrain.extract_xrain_by_station import (
    load_stations, infer_header_and_shape, extract_station_data_from_tar, save_station_records
)

# Configuration
STATIONS_JSON = "JMA/legacy_parsed/stations_legacy_normalized_20250914_094552.json"
TEST_TAR = "xrain_data_segmented/composite_cx_HOKAIDO/cx_HOKAIDO_20250601_20250603.tar"
OUTPUT_DIR = Path("xrain/test_station_data")

print("=" * 70)
print("Test XRAIN Extraction")
print("=" * 70)
print(f"Test tar: {TEST_TAR}")
print(f"Output: {OUTPUT_DIR}")
print()

# Load stations
stations = load_stations(STATIONS_JSON)
print(f"Loaded {len(stations)} stations")

# Test extraction from one tar
tar_path = Path(TEST_TAR)
if not tar_path.exists():
    print(f"ERROR: Test tar not found: {tar_path}")
    sys.exit(1)

# Infer format
print("Inferring format...")
header_len, height, width = infer_header_and_shape(tar_path)
print(f"Format: header={header_len} bytes, dimensions={height}x{width}")

# Extract data
station_records = extract_station_data_from_tar(tar_path, stations, header_len, height, width)

print(f"\nExtracted data for {len(station_records)} stations")

# Save test results
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
saved_count = 0
for st_idx, records in list(station_records.items())[:5]:  # Save first 5 stations only
    if records:
        station = stations[st_idx]
        save_station_records(station, records, OUTPUT_DIR, append=False)
        saved_count += 1
        print(f"Saved {len(records)} records for {station.name} (prec={station.prec_no}, block={station.block_no})")

print(f"\n✅ Test complete! Saved {saved_count} test files to {OUTPUT_DIR}")

# Show sample
test_files = list(OUTPUT_DIR.glob("xrain_prec*.csv"))
if test_files:
    sample = test_files[0]
    print(f"\nSample: {sample.name}")
    with open(sample, 'r') as f:
        for i, line in enumerate(f):
            if i >= 10:
                break
            print(f"  {line.rstrip()}")

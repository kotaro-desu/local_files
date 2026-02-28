#!/usr/bin/env python3
"""Debug header/shape inference"""
import tarfile
import gzip
from pathlib import Path

tar_path = Path("xrain_data_segmented/composite_cx_HOKAIDO/cx_HOKAIDO_20250601_20250603.tar")

prefer_hw = (3712, 4757)

# Sample first 10 frames
samples = []
with tarfile.open(tar_path, 'r') as tar:
    members = [m for m in tar.getmembers() if m.name.endswith('.gz')]
    print(f"Total frames: {len(members)}")
    for member in members[:10]:
        gz_bytes = tar.extractfile(member).read()
        body = gzip.decompress(gz_bytes)
        samples.append(body)
        print(f"Sample {len(samples)}: {len(body)} bytes")

# Check if all same length
all_len = {len(s) for s in samples}
print(f"\nUnique lengths: {all_len}")

if len(all_len) == 1:
    L = next(iter(all_len))
    print(f"\nAll samples have same length: {L} bytes")
    
    # Calculate expected header for 16-bit format
    expected_data = prefer_hw[0] * prefer_hw[1] * 2
    header = L - expected_data
    
    print(f"Preferred dimensions: {prefer_hw}")
    print(f"Expected data size (16-bit): {expected_data} bytes")
    print(f"Calculated header: {header} bytes")
    
    if 0 <= header <= 4096:
        print(f"✅ Header length {header} is valid!")
        
        # Verify with first sample
        s = samples[0]
        data = s[header:]
        if len(data) == expected_data:
            print(f"✅ Data size matches: {len(data)} == {expected_data}")
        else:
            print(f"❌ Data size mismatch: {len(data)} != {expected_data}")
    else:
        print(f"❌ Header length {header} is out of range [0, 4096]")

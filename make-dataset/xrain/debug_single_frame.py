#!/usr/bin/env python3
"""Debug single frame decoding"""
import tarfile
import gzip
import numpy as np
from pathlib import Path

tar_path = Path("xrain_data_segmented/composite_cx_HOKAIDO/cx_HOKAIDO_20250601_20250603.tar")

H, W = 3712, 4757  # As defined in evaluate_by_region_time.py
HEADER = 4

with tarfile.open(tar_path, 'r') as tar:
    member = tar.getmembers()[0]
    print(f"Frame: {Path(member.name).name}")
    
    gz_bytes = tar.extractfile(member).read()
    body = gzip.decompress(gz_bytes)
    
    print(f"Decompressed size: {len(body)} bytes")
    print(f"Expected (16-bit): {H * W * 2} bytes")
    print(f"Expected (8-bit): {H * W} bytes")
    
    # Try 16-bit decoding with header=4
    data = body[HEADER:]
    expected_16bit = H * W * 2
    
    print(f"\nData after header: {len(data)} bytes")
    print(f"Match 16-bit: {len(data) == expected_16bit}")
    
    if len(data) == expected_16bit:
        print("\n✅ Decoding as 16-bit...")
        u16 = np.frombuffer(data, dtype='>u2').reshape(H, W)
        qf = ((u16 >> 12) & 0xF).astype(np.uint8)
        raw = (u16 & 0x0FFF).astype(np.int32)
        rain = raw.astype(np.float32) * 0.1
        
        # Handle special values
        rain[raw == 0xFFA] = 409.0
        rain[(raw == 0xFFB) | (raw == 0xFFC)] = np.nan
        
        print(f"QF range: {qf.min()} - {qf.max()}")
        print(f"QF unique values: {np.unique(qf)}")
        print(f"QF==8 or higher: {np.sum(qf >= 8)} pixels ({100*np.sum(qf >= 8)/qf.size:.1f}%)")
        
        # Check rainfall
        valid_rain = rain[(raw > 0) & (raw < 0xFFB)]
        if len(valid_rain) > 0:
            print(f"\nRainfall (excluding 0 and NaN):")
            print(f"  Count: {len(valid_rain)} pixels")
            print(f"  Range: {valid_rain.min():.2f} - {valid_rain.max():.2f} mm/h")
            print(f"  Mean: {valid_rain.mean():.2f} mm/h")
        else:
            print(f"\nNo rainfall detected (all zeros or NaN)")
        
        # Apply QF mask (bit 3)
        qf_mask = 8
        masked = (qf & qf_mask) != 0
        print(f"\nQF mask (bit 3):")
        print(f"  Masked pixels: {np.sum(masked)} ({100*np.sum(masked)/qf.size:.1f}%)")
        print(f"  Unmasked pixels: {np.sum(~masked)} ({100*np.sum(~masked)/qf.size:.1f}%)")
        
        rain_masked = rain.copy()
        rain_masked[~masked] = np.nan
        
        valid_masked = rain_masked[(raw > 0) & (raw < 0xFFB) & masked]
        print(f"  Valid rain after mask: {len(valid_masked)} pixels")
        
    else:
        print("\n❌ Size mismatch - cannot decode as 16-bit")

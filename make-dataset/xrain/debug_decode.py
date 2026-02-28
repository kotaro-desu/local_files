#!/usr/bin/env python3
"""Debug XRAIN frame decoding"""
import tarfile
import gzip
import numpy as np
from pathlib import Path

tar_path = Path("xrain_data_segmented/composite_cx_HOKAIDO/cx_HOKAIDO_20250601_20250603.tar")

print("Debugging XRAIN frame decoding...\n")

with tarfile.open(tar_path, 'r') as tar:
    members = [m for m in tar.getmembers() if m.name.endswith('.gz')]
    print(f"Total frames: {len(members)}")
    
    # Test first frame
    member = members[0]
    print(f"\nTest frame: {member.name}")
    print(f"Size: {member.size} bytes")
    
    gz_bytes = tar.extractfile(member).read()
    print(f"Compressed size: {len(gz_bytes)} bytes")
    
    body = gzip.decompress(gz_bytes)
    print(f"Decompressed size: {len(body)} bytes")
    
    # Try different header lengths
    width, height = 3712, 4757
    expected_8bit = width * height
    expected_16bit = width * height * 2
    
    print(f"\nExpected sizes:")
    print(f"  8-bit: {expected_8bit} bytes")
    print(f"  16-bit: {expected_16bit} bytes")
    
    print(f"\nTrying different header lengths:")
    for header_len in [0, 512, 1024, 2048]:
        data_len = len(body) - header_len
        print(f"  Header {header_len}: data = {data_len} bytes", end="")
        if data_len == expected_16bit:
            print(" ✅ MATCH (16-bit)")
            
            # Try to decode
            data = body[header_len:]
            u16 = np.frombuffer(data, dtype='>u2').reshape(height, width)
            qf = ((u16 >> 12) & 0xF).astype(np.uint8)
            raw = (u16 & 0x0FFF).astype(np.int32)
            rain = raw.astype(np.float32) * 0.1
            
            print(f"\n  Decoded successfully!")
            print(f"    QF range: {qf.min()} - {qf.max()}")
            print(f"    Rain range: {np.nanmin(rain[rain != 0]):.1f} - {np.nanmax(rain):.1f} mm/h")
            print(f"    Non-zero pixels: {np.sum(raw > 0 and raw < 0xFFB)}")
            break
        elif data_len == expected_8bit:
            print(" (8-bit match)")
        else:
            print()

#!/usr/bin/env python3
"""Test original xrain_data format"""
import tarfile
import gzip
import numpy as np
from pathlib import Path

tar_path = Path("xrain_data/composite_cx_HOKAIDO/data_part_1.tar")

H, W = 3712, 4757

with tarfile.open(tar_path, 'r') as tar:
    members = [m for m in tar.getmembers() if m.name.endswith('.gz')]
    print(f"Total frames: {len(members)}")
    
    if len(members) == 0:
        print("No .gz files found!")
        exit(1)
    
    member = members[0]
    print(f"\nTest frame: {Path(member.name).name}")
    
    gz_bytes = tar.extractfile(member).read()
    body = gzip.decompress(gz_bytes)
    
    print(f"Decompressed size: {len(body)} bytes")
    print(f"Expected (16-bit): {H * W * 2} = {H * W * 2} bytes")
    print(f"Expected (8-bit): {H * W} = {H * W} bytes")
    
    # Try to find correct header
    for header in [0, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        data_len = len(body) - header
        if data_len == H * W * 2:
            print(f"\n✅ MATCH with header={header} for 16-bit!")
            
            data = body[header:]
            u16 = np.frombuffer(data, dtype='>u2').reshape(H, W)
            qf = ((u16 >> 12) & 0xF).astype(np.uint8)
            raw = (u16 & 0x0FFF).astype(np.int32)
            rain = raw.astype(np.float32) * 0.1
            
            print(f"QF range: {qf.min()} - {qf.max()}")
            valid_rain = rain[(raw > 0) & (raw < 0xFFB)]
            if len(valid_rain) > 0:
                print(f"Rainfall pixels: {len(valid_rain)}")
                print(f"Rain range: {valid_rain.min():.2f} - {valid_rain.max():.2f} mm/h")
            break

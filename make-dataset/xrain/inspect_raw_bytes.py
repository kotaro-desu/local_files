#!/usr/bin/env python3
"""Inspect raw XRAIN data bytes"""
import tarfile
import gzip
from pathlib import Path

tar_path = Path("xrain_data_segmented/composite_cx_HOKAIDO/cx_HOKAIDO_20250601_20250603.tar")

with tarfile.open(tar_path, 'r') as tar:
    member = tar.getmembers()[0]
    print(f"Frame: {Path(member.name).name}\n")
    
    gz_bytes = tar.extractfile(member).read()
    body = gzip.decompress(gz_bytes)
    
    print(f"Decompressed size: {len(body)} bytes")
    print(f"\nFirst 100 bytes (hex):")
    for i in range(0, 100, 16):
        hex_str = ' '.join(f'{b:02x}' for b in body[i:i+16])
        ascii_str = ''.join(chr(b) if 32 <= b < 127 else '.' for b in body[i:i+16])
        print(f"{i:04d}: {hex_str:<48} {ascii_str}")
    
    # Check header signature
    if len(body) >= 4:
        print(f"\nFirst 4 bytes as uint16 BE: {body[0]:02x}{body[1]:02x} {body[2]:02x}{body[3]:02x}")
        signature = (body[2] << 8) | body[3]
        print(f"Signature at [2:4]: 0x{signature:04x}")
        if signature == 0x8001:
            print("  -> ✅ This looks like 16-bit composite-cx format!")
        else:
            print(f"  -> ❓ Unexpected signature (expected 0x8001)")

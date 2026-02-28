#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""List image locations that have no matched camera IDs and estimate blank-row impact."""
from __future__ import annotations
import pandas as pd
from pathlib import Path
from collections import Counter

IMAGE_CSV = Path('/home/student/e20/e205748/eff/analysis/wni_all_image_paths.csv')
CAMERA_CSV = Path('/home/student/e20/e205748/eff/xrain/livecam_with_amedas_onehot_regions.csv')
OUTPUT = Path('/home/student/e20/e205748/eff/analysis/unmatched_locations_summary.csv')

# Load camera mapping
cam_df = pd.read_csv(CAMERA_CSV)
cam_locs = set(cam_df['Location'].astype(str).str.strip())

# Load image paths
img_df = pd.read_csv(IMAGE_CSV)
loc_counts = Counter()
for p in img_df['path'].astype(str):
    parts = Path(p).parts
    if len(parts) >= 2:
        loc_counts[parts[1]] += 1

records = []
missing_total = 0
for loc, cnt in loc_counts.most_common():
    if loc not in cam_locs:
        missing_total += cnt
        records.append({'location': loc, 'image_rows': cnt})

out_df = pd.DataFrame(records)
out_df.to_csv(OUTPUT, index=False)
print(f"Unmatched locations: {len(out_df)} (rows affected={missing_total:,})")
print(out_df.head(20).to_string())

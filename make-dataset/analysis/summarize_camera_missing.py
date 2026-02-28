#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize per-camera missing minute ratios before merge.
A "missing" minute is defined when all nine sampling points have NaN corrected_mmh.
Assumes per-camera CSV schema containing columns: timestamp, point_id, raw_mmh, corrected_mmh, source.
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path
from collections import defaultdict

CAMERA_DIR = Path('/home/student/e20/e205748/eff/analysis/camera_wradlib_corrected_production/camera_timeseries')
OUTPUT = Path('/home/student/e20/e205748/eff/analysis/camera_missing_summary.csv')

# point id set expected
POINT_IDS = {
    'T_left','T_center','T_right',
    'M_left','M_center','M_right',
    'B_left','B_center','B_right'
}

records = []
for csv_path in sorted(CAMERA_DIR.glob('camera_*.csv')):
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        records.append({'camera_csv': csv_path.name, 'total_minutes': 0, 'missing_minutes': 0, 'ratio': 0.0, 'error': str(exc)})
        continue
    if df.empty:
        records.append({'camera_csv': csv_path.name, 'total_minutes': 0, 'missing_minutes': 0, 'ratio': 0.0, 'error': 'empty'})
        continue
    # pivot to timestamp -> point_id -> corrected_mmh
    pivot = df.pivot_table(index='timestamp', columns='point_id', values='corrected_mmh', aggfunc='first')
    present_cols = set(pivot.columns)
    # Mark minutes where all available point cols are NaN OR fewer than 5 point ids present
    # (fewer than 5 suggests mapping failure subset)
    missing_mask = pivot.isna().all(axis=1) | (pivot.count(axis=1) < 5)
    total = pivot.shape[0]
    missing = int(missing_mask.sum())
    ratio = missing / total if total else 0.0
    records.append({
        'camera_csv': csv_path.name,
        'total_minutes': total,
        'missing_minutes': missing,
        'ratio': ratio,
        'available_points': len(present_cols),
        'all_points_present': present_cols >= POINT_IDS
    })

out_df = pd.DataFrame.from_records(records)
out_df.sort_values('ratio', ascending=False, inplace=True)
out_df.to_csv(OUTPUT, index=False)
print(f"Wrote summary to {OUTPUT} ({len(out_df)} cameras)")
print(out_df.head(15).to_string())

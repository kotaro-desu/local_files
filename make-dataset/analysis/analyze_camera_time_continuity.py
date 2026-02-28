#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze per-camera timestamp continuity.
Outputs:
- per-camera first/last timestamp
- total minutes, expected minutes (naive full span, 1-min grid), gap count, largest gap
- windowed expected/actual for 1-minute cadence within [04:00, 21:00] each calendar day (JST naive)
- minutes covered by GPV substitution vs radar (if 'source' column present)
- fraction of minutes falling exactly on 5-min multiples
Aggregated summary printed and written to CSV.
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

CAMERA_DIR = Path('/home/student/e20/e205748/eff/analysis/camera_wradlib_corrected_production/camera_timeseries')
OUTPUT = Path('/home/student/e20/e205748/eff/analysis/camera_time_continuity_summary.csv')

WINDOW_START_HOUR = 4   # inclusive (04:00)
WINDOW_END_HOUR = 21    # inclusive (21:00)

def in_window(ts: pd.Timestamp) -> bool:
    h = ts.hour
    if h < WINDOW_START_HOUR or h > WINDOW_END_HOUR:
        return False
    # inclusive on 21:00:00 only
    if h == WINDOW_END_HOUR and (ts.minute != 0 or ts.second != 0):
        return False
    return True

records = []

for f in sorted(CAMERA_DIR.glob('camera_*.csv')):
    try:
        df = pd.read_csv(f, usecols=['timestamp','point_id','corrected_mmh','source'])
    except ValueError:
        # fallback if source not present
        try:
            df = pd.read_csv(f, usecols=['timestamp','point_id','corrected_mmh'])
            df['source'] = 'unknown'
        except Exception:
            continue
    if df.empty:
        continue
    # unique timestamps
    ts = pd.DatetimeIndex(pd.to_datetime(df['timestamp']).sort_values().unique())
    first = ts[0]
    last = ts[-1]
    # Build expected 1-min grid (naive full span)
    expected = int((last - first).total_seconds() / 60) + 1
    actual = len(ts)
    # Identify gaps (difference >1 minute)
    gaps = []
    prev = ts[0]
    for cur in ts[1:]:
        delta = int((cur - prev).total_seconds() / 60)
        if delta > 1:
            gaps.append(delta - 1)  # missing minutes count
        prev = cur
    gap_count = len(gaps)
    largest_gap = max(gaps) if gaps else 0
    missing_minutes_total = sum(gaps)
    continuity_ratio = actual / expected if expected else 0.0
    # Windowed continuity: only count minutes within [04:00, 21:00] per day
    # Expected windowed minutes = sum over present days (dates seen in ts) of window length in minutes
    dates_present = ts.normalize().unique()
    # 04:00..21:00 inclusive => 17 hours + 1 minute = 1021 minutes per day
    expected_window = len(dates_present) * (17 * 60 + 1)
    actual_window = sum(1 for t in ts if in_window(pd.Timestamp(t)))
    continuity_ratio_window = (actual_window / expected_window) if expected_window else 0.0

    # GPV usage (per minute if any point has source == 'gpv')
    df_ts_source = df[['timestamp','source']].drop_duplicates()
    df_ts_source['timestamp'] = pd.to_datetime(df_ts_source['timestamp'])
    gpv_minutes = df_ts_source[df_ts_source['source'] == 'gpv']['timestamp'].nunique()
    radar_minutes = df_ts_source[df_ts_source['source'] != 'gpv']['timestamp'].nunique()
    # minutes that are multiples of 5
    multiples5 = sum(1 for t in ts if t.minute % 5 == 0)
    records.append({
        'camera_csv': f.name,
        'first_ts': first,
        'last_ts': last,
        'actual_minutes': actual,
        'expected_minutes': expected,
        'missing_minutes': missing_minutes_total,
        'gap_events': gap_count,
        'largest_gap': largest_gap,
        'continuity_ratio': continuity_ratio,
        'expected_minutes_window_0400_2100': expected_window,
        'actual_minutes_window_0400_2100': actual_window,
        'continuity_ratio_window_0400_2100': continuity_ratio_window,
        'gpv_minutes': gpv_minutes,
        'radar_minutes': radar_minutes,
        'multiples5_minutes': multiples5,
    })

out = pd.DataFrame(records)
out.sort_values('continuity_ratio', inplace=True)
out.to_csv(OUTPUT, index=False)
print(f"Wrote summary: {OUTPUT} ({len(out)} cameras)")
print(out.head(10).to_string())
print('\nOverall continuity stats:')
print(out['continuity_ratio'].describe())

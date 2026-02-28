#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import pandas as pd
from pathlib import Path
import sys

CAMERA_CSV = Path('/home/student/e20/e205748/eff/xrain/livecam_with_amedas_onehot_regions.csv')

location = sys.argv[1] if len(sys.argv) > 1 else 'JR阪和線 堺市駅 上空'

df = pd.read_csv(CAMERA_CSV)
mask = df['Location'].astype(str).str.strip() == location
print(f"Query: {location}")
print(f"Matches: {mask.sum()}")
if mask.any():
    print(df.loc[mask, ['Location','CameraID']].to_string(index=False))
else:
    # try contains
    mask2 = df['Location'].astype(str).str.contains(location.replace(' ', ''), regex=False)
    print(f"Contains-no-space matches: {mask2.sum()}")
    if mask2.any():
        print(df.loc[mask2, ['Location','CameraID']].head(5).to_string(index=False))

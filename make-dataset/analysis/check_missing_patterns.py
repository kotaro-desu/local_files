#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

CSV_PATH = Path('/home/student/e20/e205748/eff/analysis/wni_image_with_rainfall.csv')

missing_total = 0
rows_total = 0
mod10 = Counter()
by_location_missing = Counter()
by_location_total = Counter()
example_missing = defaultdict(list)

with CSV_PATH.open('r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows_total += 1
        path = row['path']
        # location name between 'wni_all_image_final/' and next '/'
        try:
            after = path.split('wni_all_image_final/', 1)[1]
            location = after.split('/', 1)[0]
        except Exception:
            location = 'UNKNOWN'
        by_location_total[location] += 1

        # missing if all 9 rain fields empty
        rains = [row.get(c, '') for c in (
            'rain_T_left','rain_T_center','rain_T_right',
            'rain_M_left','rain_M_center','rain_M_right',
            'rain_B_left','rain_B_center','rain_B_right')]
        is_missing = all((x is None or x.strip() == '') for x in rains)
        if is_missing:
            missing_total += 1
            by_location_missing[location] += 1
            # timestamp minute mod 10
            ts = row['timestamp']
            try:
                dt = datetime.strptime(ts, '%Y-%m-%d %H:%M:%S')
                mod10[dt.minute % 10] += 1
            except Exception:
                mod10['parse_error'] += 1
            # save a few examples per location
            if len(example_missing[location]) < 3:
                example_missing[location].append(path)

print('Total rows:', rows_total)
print('Missing rows:', missing_total)
print('\nMinute%10 distribution of missing:')
for k in sorted(mod10, key=lambda x: (x=='parse_error', x)):
    print(f'  {k}: {mod10[k]:,}')

print('\nTop 15 locations by missing count:')
for loc, cnt in by_location_missing.most_common(15):
    total = by_location_total[loc]
    ratio = cnt / total * 100
    print(f'  {loc}: {cnt:,}/{total:,} ({ratio:4.1f}%)')
    for ex in example_missing[loc]:
        print('    -', ex)

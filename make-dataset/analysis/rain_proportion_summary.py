#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Summarize rainfall proportions from wni_image_with_rainfall.csv.
- Computes coverage (rows with any rainfall data present vs missing)
- Computes proportions of rain using 9-point max and 9-point average
- Thresholds: 0.1, 0.3, 0.5, 1.0, 2.0, 5.0 mm/h
This script streams the CSV to keep memory low.
"""
from __future__ import annotations
import csv
from pathlib import Path
from typing import List, Tuple
from statistics import mean

DATASET_DIR = Path("/home/student/e20/e205748/eff/analysis")
INPUT_CSV = DATASET_DIR / "wni_image_with_rainfall.csv"
RAIN_COLS: List[str] = [
    'rain_T_left','rain_T_center','rain_T_right',
    'rain_M_left','rain_M_center','rain_M_right',
    'rain_B_left','rain_B_center','rain_B_right'
]
THRESHOLDS = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0]


def parse_values(row: dict) -> Tuple[bool, List[float]]:
    """Return (is_missing, values[9]).
    is_missing=True if all 9 fields are missing/blank.
    """
    vals: List[float] = []
    missing_count = 0
    for c in RAIN_COLS:
        s = row.get(c, "")
        if s is None:
            missing_count += 1
            vals.append(0.0)
            continue
        s = s.strip()
        if s == "":
            missing_count += 1
            vals.append(0.0)
            continue
        try:
            vals.append(float(s))
        except ValueError:
            # Treat unparsable as missing
            missing_count += 1
            vals.append(0.0)
    return (missing_count == len(RAIN_COLS), vals)


def main():
    if not INPUT_CSV.exists():
        print(f"CSV not found: {INPUT_CSV}")
        return

    total = 0
    missing_rows = 0

    # Max metric
    max_ge = {thr: 0 for thr in THRESHOLDS}
    max_ge_allrows = {thr: 0 for thr in THRESHOLDS}
    max_zero = 0

    # Avg metric
    avg_ge = {thr: 0 for thr in THRESHOLDS}
    avg_ge_allrows = {thr: 0 for thr in THRESHOLDS}
    avg_zero = 0

    valid = 0

    with INPUT_CSV.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            total += 1
            is_missing, vals = parse_values(row)
            mx = max(vals)
            av = mean(vals)

            # For overall (including missing as zero)
            for thr in THRESHOLDS:
                if mx >= thr:
                    max_ge_allrows[thr] += 1
                if av >= thr:
                    avg_ge_allrows[thr] += 1
            if mx == 0.0:
                max_zero += 1
            if av == 0.0:
                avg_zero += 1

            if is_missing:
                missing_rows += 1
                continue

            valid += 1
            for thr in THRESHOLDS:
                if mx >= thr:
                    max_ge[thr] += 1
                if av >= thr:
                    avg_ge[thr] += 1

    def pct(x: int, y: int) -> str:
        return f"{(x / y * 100.0) if y else 0.0:5.1f}%"

    print("================ Summary ================")
    print(f"Total rows:           {total:,}")
    print(f"Rows with data:       {valid:,} ({pct(valid, total)})")
    print(f"Rows missing data:    {missing_rows:,} ({pct(missing_rows, total)})")
    print()

    print("-- Using 9-point MAX (overall, incl. missing as 0) --")
    print(f"Zero mm/h:            {max_zero:,} ({pct(max_zero, total)})")
    for thr in THRESHOLDS:
        print(f">= {thr:>4.1f} mm/h:       {max_ge_allrows[thr]:,} ({pct(max_ge_allrows[thr], total)})")
    print()

    print("-- Using 9-point MAX (valid rows only) --")
    for thr in THRESHOLDS:
        print(f">= {thr:>4.1f} mm/h:       {max_ge[thr]:,} ({pct(max_ge[thr], valid)})")
    print()

    print("-- Using 9-point AVG (overall, incl. missing as 0) --")
    print(f"Zero mm/h:            {avg_zero:,} ({pct(avg_zero, total)})")
    for thr in THRESHOLDS:
        print(f">= {thr:>4.1f} mm/h:       {avg_ge_allrows[thr]:,} ({pct(avg_ge_allrows[thr], total)})")
    print()

    print("-- Using 9-point AVG (valid rows only) --")
    for thr in THRESHOLDS:
        print(f">= {thr:>4.1f} mm/h:       {avg_ge[thr]:,} ({pct(avg_ge[thr], valid)})")


if __name__ == "__main__":
    main()

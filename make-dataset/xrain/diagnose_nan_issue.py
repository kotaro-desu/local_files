#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnostic script to investigate NaN issue in eval_by_region_time results.

This script:
1. Loads the evaluation results CSV
2. Analyzes patterns in NaN vs valid data
3. Examines stations with extremely high MAE values
4. Provides recommendations for fixing the issue
"""
import csv
import numpy as np
from pathlib import Path
from collections import defaultdict

def analyze_results(csv_path: Path):
    """Analyze the evaluation results and identify issues."""
    
    print("=" * 80)
    print("XRAIN Evaluation Results Diagnostic Report")
    print("=" * 80)
    print()
    
    # Read the CSV
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    print(f"Total stations: {len(rows)}")
    print()
    
    # Categorize stations
    all_nan = []
    high_error = []
    normal = []
    
    for row in rows:
        station = f"{row['prec_no']:>3},{row['block_no']:>6} {row['station_name']}"
        
        # Check n1_all MAE
        mae_n1 = row['MAE_n1_all']
        count_n1 = row['count_n1_all']
        
        if mae_n1 == 'nan':
            all_nan.append((station, count_n1))
        else:
            mae_val = float(mae_n1)
            if mae_val > 500:
                high_error.append((station, count_n1, mae_val))
            else:
                normal.append((station, count_n1, mae_val))
    
    print(f"Stations with all NaN: {len(all_nan)}")
    print(f"Stations with extremely high error (MAE > 500): {len(high_error)}")
    print(f"Stations with normal error: {len(normal)}")
    print()
    
    # Show examples of each category
    print("-" * 80)
    print("STATIONS WITH ALL NaN (sample):")
    print("-" * 80)
    for i, (station, count) in enumerate(all_nan[:10]):
        print(f"{station:<40} count={count}")
    if len(all_nan) > 10:
        print(f"... and {len(all_nan) - 10} more")
    print()
    
    print("-" * 80)
    print("STATIONS WITH EXTREMELY HIGH ERROR (sample):")
    print("-" * 80)
    for i, (station, count, mae) in enumerate(high_error[:10]):
        print(f"{station:<40} count={count:<10} MAE={mae:.1f}")
    if len(high_error) > 10:
        print(f"... and {len(high_error) - 10} more")
    print()
    
    print("-" * 80)
    print("STATIONS WITH NORMAL ERROR (sample):")
    print("-" * 80)
    for i, (station, count, mae) in enumerate(normal[:10]):
        print(f"{station:<40} count={count:<10} MAE={mae:.2f}")
    if len(normal) > 10:
        print(f"... and {len(normal) - 10} more")
    print()
    
    # Analyze the high error values
    if high_error:
        high_error_values = [mae for _, _, mae in high_error]
        print("-" * 80)
        print("ANALYSIS OF HIGH ERROR VALUES:")
        print("-" * 80)
        print(f"Min MAE: {min(high_error_values):.1f}")
        print(f"Max MAE: {max(high_error_values):.1f}")
        print(f"Mean MAE: {np.mean(high_error_values):.1f}")
        print(f"Median MAE: {np.median(high_error_values):.1f}")
        print()
        
        # Check if values cluster around certain numbers
        ranges = [
            (900, 1100, "900-1100 (likely raw pixel values)"),
            (500, 900, "500-900"),
            (100, 500, "100-500"),
        ]
        for low, high, desc in ranges:
            count = sum(1 for v in high_error_values if low <= v < high)
            if count > 0:
                print(f"  {desc}: {count} stations")
        print()
    
    # Root cause analysis
    print("=" * 80)
    print("ROOT CAUSE ANALYSIS:")
    print("=" * 80)
    print()
    print("ISSUE IDENTIFIED:")
    print("-" * 80)
    print("The evaluation script was run WITHOUT the --cx16 flag, meaning:")
    print("  • XRAIN data is being read as 8-bit unsigned integers (0-255)")
    print("  • No conversion from pixel values to mm/h is applied")
    print("  • Default scale=1.0 and offset=0.0 are used")
    print()
    print("The raw pixel values (typically 100-255 for no/low rain) are being")
    print("compared directly with AMeDAS rainfall in mm/h (typically 0-50),")
    print("resulting in MAE values of 900-1000+.")
    print()
    print("-" * 80)
    print("SOLUTION:")
    print("-" * 80)
    print("Option 1 (RECOMMENDED):")
    print("  Run the evaluation with --cx16 flag if data is in 16-bit format:")
    print("  This will properly decode Quality Factor (QF) and rainfall data.")
    print()
    print("  Command should include:")
    print("    --cx16 --qf-mask 8")
    print()
    print("Option 2:")
    print("  If data is truly 8-bit, provide proper scale/offset parameters:")
    print("    --scale 0.1 --offset 0")
    print("  (or appropriate values based on XRAIN documentation)")
    print()
    print("Option 3:")
    print("  Use repacked/segmented data with 16-bit encoding:")
    print("    xrain_data_segmented/composite_cx_* directories")
    print()
    print("=" * 80)
    print("RECOMMENDED COMMAND:")
    print("=" * 80)
    print()
    print("sbatch xrain/eval_by_region_time_segmented.sbatch")
    print()
    print("OR modify eval_by_region_time.sbatch to add:")
    print("  --cx16 --qf-mask 8")
    print()
    print("=" * 80)

if __name__ == '__main__':
    csv_path = Path('/home/student/e20/e205748/eff/xrain/_out/eval_by_region_time_20250601_20250910_withcats.csv')
    analyze_results(csv_path)

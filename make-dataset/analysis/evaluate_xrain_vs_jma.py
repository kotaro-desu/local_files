#!/usr/bin/env python3
"""Compare AMeDAS 10-min precipitation against XRAIN station extractions.

Outputs summary CSVs with MAE and categorical agreement across rainfall bins, taking
care to treat the JMA-specific distinction between "0" and "0.0".
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

JMA_DIR = Path("JMA/tenmin_all_fixed")
XRAIN_DIR = Path("xrain_extracted")
OUTPUT_DIR = Path("analysis")

RAIN_MODES = ["rainfall_n1", "rainfall_n4", "rainfall_n8", "rainfall_n4corners"]
CATEGORY_ORDER = ["0mm", "0~1mm", "1~3mm", "3~10mm", "10mm~"]


@dataclass
class MetricCell:
    count: int = 0
    abs_error_sum: float = 0.0
    match_count: int = 0

    def update(self, error: float, matched: bool) -> None:
        self.count += 1
        self.abs_error_sum += error
        if matched:
            self.match_count += 1

    @property
    def mae(self) -> Optional[float]:
        return self.abs_error_sum / self.count if self.count else None

    @property
    def match_ratio(self) -> Optional[float]:
        return self.match_count / self.count if self.count else None


def categorize_jma(raw: str) -> Optional[Tuple[str, float]]:
    raw = raw.strip()
    if not raw:
        return None
    if raw == "0":
        return "0mm", 0.0
    try:
        val = float(raw)
    except ValueError:
        return None
    if val < 0:
        return None
    if val < 1:
        return "0~1mm", val
    if val < 3:
        return "1~3mm", val
    if val < 10:
        return "3~10mm", val
    return "10mm~", val


def categorize_xrain(val: float) -> str:
    if val <= 0:
        return "0mm"
    if val < 1:
        return "0~1mm"
    if val < 3:
        return "1~3mm"
    if val < 10:
        return "3~10mm"
    return "10mm~"


def read_jma_series(path: Path) -> Dict[str, Tuple[str, float]]:
    """Return mapping datetime -> (category, numeric rainfall)."""
    data: Dict[str, Tuple[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        if not fieldnames:
            return data

        # Detect datetime column (prefer 'datetime', fallback to Japanese labels)
        datetime_columns = [
            name for name in fieldnames if name.lower().strip() in {"datetime", "timestamp"}
        ]
        if not datetime_columns:
            datetime_columns = [
                name
                for name in fieldnames
                if any(key in name for key in ("日時", "時刻", "時間"))
            ]
        if not datetime_columns:
            return data
        datetime_col = datetime_columns[0]

        # Detect rainfall column while respecting variations such as '降水量(mm)'
        rainfall_columns = [
            name for name in fieldnames if "降水" in name
        ]
        if not rainfall_columns:
            rainfall_columns = [
                name for name in fieldnames if "precip" in name.lower()
            ]
        if not rainfall_columns:
            return data
        rainfall_col = rainfall_columns[0]

        for row in reader:
            dt = row.get(datetime_col, "").strip()
            if not dt or dt in data:
                continue
            cat_val = categorize_jma(row.get(rainfall_col, ""))
            if not cat_val:
                continue
            data[dt] = cat_val
    return data


def read_xrain_series(path: Path) -> Dict[str, Dict[str, float]]:
    data: Dict[str, Dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            dt = row.get("datetime", "").strip()
            if not dt:
                continue
            mode_values: Dict[str, float] = {}
            for mode in RAIN_MODES:
                val = row.get(mode, "").strip()
                if not val:
                    continue
                try:
                    mode_values[mode] = float(val)
                except ValueError:
                    continue
            if mode_values:
                data[dt] = mode_values
    return data


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    jma_files = list(sorted(JMA_DIR.glob("10min_prec*_block*.csv")))
    stats: Dict[str, Dict[str, MetricCell]] = {
        mode: {cat: MetricCell() for cat in CATEGORY_ORDER}
        for mode in RAIN_MODES
    }
    confusion: Dict[str, Dict[str, Counter[str]]] = {
        mode: {cat: Counter() for cat in CATEGORY_ORDER}
        for mode in RAIN_MODES
    }

    total_pairs = 0
    missing_xrain = []

    for jma_path in jma_files:
        match = re.match(r"10min_prec(\d+)_block(\d+)\.csv", jma_path.name)
        if not match:
            continue
        prec_code, block_code = match.groups()
        xrain_name = f"xrain_prec{prec_code}_block{block_code.zfill(5)}.csv"
        xrain_path = XRAIN_DIR / xrain_name
        if not xrain_path.exists():
            missing_xrain.append(jma_path.name)
            continue

        jma_series = read_jma_series(jma_path)
        if not jma_series:
            continue
        xrain_series = read_xrain_series(xrain_path)
        if not xrain_series:
            continue

        for dt, (cat, jma_val) in jma_series.items():
            xr_row = xrain_series.get(dt)
            if not xr_row:
                continue
            total_pairs += 1
            for mode in RAIN_MODES:
                if mode not in xr_row:
                    continue
                x_val = xr_row[mode]
                x_cat = categorize_xrain(x_val)
                err = abs(x_val - jma_val)
                cell = stats[mode][cat]
                cell.update(err, x_cat == cat)
                confusion[mode][cat][x_cat] += 1

    print(f"Compared {total_pairs:,} time steps across {len(jma_files)} stations.")
    if missing_xrain:
        print(f"Warning: {len(missing_xrain)} JMA files missing matching XRAIN file.")

    # write summary CSV
    summary_path = OUTPUT_DIR / "xrain_vs_jma_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "mode", "category", "count", "mae", "category_match_ratio"
        ])
        for mode in RAIN_MODES:
            for cat in CATEGORY_ORDER:
                cell = stats[mode][cat]
                mae = f"{cell.mae:.3f}" if cell.mae is not None else ""
                match = (
                    f"{cell.match_ratio:.3f}" if cell.match_ratio is not None else ""
                )
                writer.writerow([mode, cat, cell.count, mae, match])

    # write confusion matrices per mode
    for mode in RAIN_MODES:
        conf_path = OUTPUT_DIR / f"xrain_vs_jma_confusion_{mode}.csv"
        with conf_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["actual\\predicted"] + CATEGORY_ORDER)
            for actual in CATEGORY_ORDER:
                row = [actual]
                row_counts = confusion[mode][actual]
                for predicted in CATEGORY_ORDER:
                    row.append(row_counts.get(predicted, 0))
                writer.writerow(row)

    print(f"Summary written to {summary_path}")
    print("Confusion matrices written under analysis/ directory.")


if __name__ == "__main__":
    main()

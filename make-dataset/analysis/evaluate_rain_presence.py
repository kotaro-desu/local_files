#!/usr/bin/env python3
"""Evaluate rainfall presence agreement between AMeDAS and XRAIN.

This script compares rain/no-rain classifications (with an intermediate ``trace``
state) derived from AMeDAS 10-minute precipitation records against the camera-
centric XRAIN extractions. Metrics are computed per rainfall aggregation mode
(`rainfall_n1`, `rainfall_n4`, etc.) to understand how well the radar-based
values align with ground truth observations.
"""
from __future__ import annotations

import argparse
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
CATEGORY_ORDER = ["no_rain", "trace", "rain"]
BINARY_ORDER = ["not_rain", "rain"]


@dataclass
class MetricTotals:
    total: int = 0
    correct: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def update(self, actual: str, predicted: str) -> None:
        self.total += 1
        if actual == predicted:
            self.correct += 1
        if predicted == "rain":
            if actual == "rain":
                self.tp += 1
            else:
                self.fp += 1
        elif actual == "rain":
            self.fn += 1

    @property
    def accuracy(self) -> Optional[float]:
        return self.correct / self.total if self.total else None

    @property
    def precision(self) -> Optional[float]:
        denom = self.tp + self.fp
        return self.tp / denom if denom else None

    @property
    def recall(self) -> Optional[float]:
        denom = self.tp + self.fn
        return self.tp / denom if denom else None

    @property
    def f1(self) -> Optional[float]:
        p = self.precision
        r = self.recall
        if not p or not r:
            return None
        denom = p + r
        return (2 * p * r / denom) if denom else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rain-threshold",
        type=float,
        default=0.5,
        help="Rainfall amount (mm) treated as the boundary between trace and rain."
        " Default: 0.5 mm",
    )
    parser.add_argument(
        "--jma-dir",
        type=Path,
        default=JMA_DIR,
        help="Directory containing AMeDAS 10-minute precipitation CSV files.",
    )
    parser.add_argument(
        "--xrain-dir",
        type=Path,
        default=XRAIN_DIR,
        help="Directory containing XRAIN extraction CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Where to write summary CSV outputs.",
    )
    return parser.parse_args()


def categorize_jma(raw: str, rain_threshold: float) -> Optional[Tuple[str, float]]:
    raw = raw.strip()
    if not raw:
        return None
    if raw == "--":
        return "no_rain", 0.0
    if raw in {"0", "0.0"}:
        return "trace", 0.0
    try:
        val = float(raw)
    except ValueError:
        return None
    if val < 0:
        return None
    if val < rain_threshold:
        return "trace", val
    return "rain", val


def categorize_xrain(val: float, rain_threshold: float) -> str:
    if val >= rain_threshold:
        return "rain"
    if val <= 0:
        return "no_rain"
    return "trace"


def detect_column(fieldnames: Tuple[str, ...], candidates: Tuple[str, ...]) -> Optional[str]:
    for name in fieldnames:
        lowered = name.lower().strip()
        if lowered in candidates:
            return name
    return None


def read_jma_series(path: Path, rain_threshold: float) -> Dict[str, Tuple[str, float]]:
    data: Dict[str, Tuple[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        raw_fields = tuple(reader.fieldnames or ())
        if not raw_fields:
            return data

        datetime_col = detect_column(raw_fields, ("datetime", "timestamp"))
        if not datetime_col:
            datetime_col = next(
                (name for name in raw_fields if any(key in name for key in ("日時", "時刻", "時間"))),
                None,
            )
        if not datetime_col:
            return data

        rainfall_col = next((name for name in raw_fields if "降水" in name), None)
        if not rainfall_col:
            rainfall_col = detect_column(raw_fields, ("precip", "rainfall"))
        if not rainfall_col:
            return data

        for row in reader:
            dt = (row.get(datetime_col) or "").strip()
            if not dt or dt in data:
                continue
            cat_val = categorize_jma(row.get(rainfall_col, ""), rain_threshold)
            if not cat_val:
                continue
            data[dt] = cat_val
    return data


def read_xrain_series(path: Path) -> Dict[str, Dict[str, float]]:
    data: Dict[str, Dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            dt = (row.get("datetime") or "").strip()
            if not dt:
                continue
            mode_values: Dict[str, float] = {}
            for mode in RAIN_MODES:
                raw_val = (row.get(mode) or "").strip()
                if not raw_val:
                    continue
                try:
                    mode_values[mode] = float(raw_val)
                except ValueError:
                    continue
            if mode_values:
                data[dt] = mode_values
    return data


def write_confusion_csv(path: Path, header: Tuple[str, ...], rows: Tuple[Tuple[str, ...], ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def format_float(value: Optional[float]) -> str:
    return f"{value:.3f}" if value is not None else ""


def main() -> None:
    args = parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    jma_files = sorted(args.jma_dir.glob("10min_prec*_block*.csv"))
    category_confusion = {
        mode: {cat: Counter() for cat in CATEGORY_ORDER}
        for mode in RAIN_MODES
    }
    binary_confusion = {
        mode: {cat: Counter() for cat in BINARY_ORDER}
        for mode in RAIN_MODES
    }
    metrics = {mode: MetricTotals() for mode in RAIN_MODES}

    total_pairs = 0
    missing_xrain = []

    for jma_path in jma_files:
        match = re.match(r"10min_prec(\d+)_block(\d+)\.csv", jma_path.name)
        if not match:
            continue
        prec_code, block_code = match.groups()
        xrain_name = f"xrain_prec{prec_code}_block{block_code.zfill(5)}.csv"
        xrain_path = args.xrain_dir / xrain_name
        if not xrain_path.exists():
            missing_xrain.append(jma_path.name)
            continue

        jma_series = read_jma_series(jma_path, args.rain_threshold)
        if not jma_series:
            continue
        xrain_series = read_xrain_series(xrain_path)
        if not xrain_series:
            continue

        for dt, (actual_cat, jma_val) in jma_series.items():
            xr_row = xrain_series.get(dt)
            if not xr_row:
                continue
            total_pairs += 1
            for mode in RAIN_MODES:
                if mode not in xr_row:
                    continue
                predicted_cat = categorize_xrain(xr_row[mode], args.rain_threshold)
                category_confusion[mode][actual_cat][predicted_cat] += 1

                actual_binary = "rain" if actual_cat == "rain" else "not_rain"
                predicted_binary = "rain" if predicted_cat == "rain" else "not_rain"
                binary_confusion[mode][actual_binary][predicted_binary] += 1

                metrics[mode].update(actual_cat if actual_cat == "rain" else "not_rain", predicted_binary)

    print(f"Compared {total_pairs:,} time steps across {len(jma_files)} stations.")
    if missing_xrain:
        print(f"Warning: {len(missing_xrain)} JMA files missing matching XRAIN file.")

    summary_path = args.output_dir / "xrain_vs_jma_presence_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "mode",
            "total_pairs",
            "accuracy",
            "precision_rain",
            "recall_rain",
            "f1_rain",
        ])
        for mode in RAIN_MODES:
            m = metrics[mode]
            writer.writerow([
                mode,
                m.total,
                format_float(m.accuracy),
                format_float(m.precision),
                format_float(m.recall),
                format_float(m.f1),
            ])

    for mode in RAIN_MODES:
        conf_rows = []
        for actual in CATEGORY_ORDER:
            row = [actual]
            counts = category_confusion[mode][actual]
            for predicted in CATEGORY_ORDER:
                row.append(counts.get(predicted, 0))
            conf_rows.append(tuple(row))
        header = ("actual\\predicted",) + tuple(CATEGORY_ORDER)
        write_confusion_csv(
            args.output_dir / f"xrain_vs_jma_presence_confusion_{mode}.csv",
            header,
            tuple(conf_rows),
        )

        binary_rows = []
        for actual in BINARY_ORDER:
            row = [actual]
            counts = binary_confusion[mode][actual]
            for predicted in BINARY_ORDER:
                row.append(counts.get(predicted, 0))
            binary_rows.append(tuple(row))
        binary_header = ("actual\\predicted",) + tuple(BINARY_ORDER)
        write_confusion_csv(
            args.output_dir / f"xrain_vs_jma_presence_binary_confusion_{mode}.csv",
            binary_header,
            tuple(binary_rows),
        )

    print(f"Summary written to {summary_path}")
    print("Confusion matrices (categorical + binary) written under analysis/ directory.")


if __name__ == "__main__":
    main()

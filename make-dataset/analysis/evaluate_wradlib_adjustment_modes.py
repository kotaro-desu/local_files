#!/usr/bin/env python3
"""Evaluate wradlib station-level bias correction across multiple rainfall modes.

The script expects the per-station CSV exports produced by
``analysis/apply_wradlib_adjustment.py``. For each requested rainfall mode it
summarises:

* Rainfall category accuracy/MAE for raw vs. corrected estimates
* Confusion matrices over rainfall categories for raw vs. corrected
* Rain/no-rain presence metrics (binary + trace-aware) for raw vs. corrected

Outputs are stored under ``<output_dir>/<mode>/`` by default.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

RAIN_CATEGORIES = [
    "0mm",
    "0~1mm",
    "1~3mm",
    "3~10mm",
    "10mm~",
]
PRESENCE_CATEGORIES = ["no_rain", "trace", "rain"]
BINARY_CATEGORIES = ["not_rain", "rain"]


def parse_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def categorize_rainfall(amount: Optional[float]) -> Optional[str]:
    if amount is None or not math.isfinite(amount):
        return None
    if amount <= 0:
        return "0mm"
    if amount < 1:
        return "0~1mm"
    if amount < 3:
        return "1~3mm"
    if amount < 10:
        return "3~10mm"
    return "10mm~"


def categorize_presence(amount: Optional[float], threshold: float) -> Optional[str]:
    if amount is None or not math.isfinite(amount):
        return None
    if amount <= 0:
        return "no_rain"
    if amount < threshold:
        return "trace"
    return "rain"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def init_confusion(categories: Iterable[str]) -> Dict[str, Dict[str, int]]:
    return {actual: {pred: 0 for pred in categories} for actual in categories}


def increment_confusion(
    matrix: Dict[str, Dict[str, int]],
    actual: Optional[str],
    predicted: Optional[str],
) -> None:
    if actual is None or predicted is None:
        return
    if actual not in matrix or predicted not in matrix[actual]:
        return
    matrix[actual][predicted] += 1


def process_mode(
    corrected_dir: Path,
    mode: str,
    rain_threshold: float,
    output_dir: Path,
) -> None:
    files = sorted(corrected_dir.glob(f"xrain_*_{mode}_corrected.csv"))
    if not files:
        raise FileNotFoundError(f"No corrected CSVs found for mode {mode!r} in {corrected_dir}")

    category_stats = {
        cat: {
            "obs": 0,
            "raw_count": 0,
            "raw_abs_error": 0.0,
            "raw_match": 0,
            "corr_count": 0,
            "corr_abs_error": 0.0,
            "corr_match": 0,
        }
        for cat in RAIN_CATEGORIES
    }

    confusion_raw = init_confusion(RAIN_CATEGORIES)
    confusion_corr = init_confusion(RAIN_CATEGORIES)

    presence_confusions = {
        "raw": init_confusion(PRESENCE_CATEGORIES),
        "corrected": init_confusion(PRESENCE_CATEGORIES),
    }
    binary_confusions = {
        "raw": init_confusion(BINARY_CATEGORIES),
        "corrected": init_confusion(BINARY_CATEGORIES),
    }

    sample_counter = 0

    for path in files:
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            raw_col = f"{mode}_raw"
            corr_col = f"{mode}_corrected"
            if raw_col not in reader.fieldnames or corr_col not in reader.fieldnames:
                raise ValueError(f"Unexpected columns in {path}")
            for row in reader:
                gauge = parse_float(row.get("gauge_mm"))
                raw_val = parse_float(row.get(raw_col))
                corr_val = parse_float(row.get(corr_col))
                if gauge is None:
                    continue
                sample_counter += 1

                gauge_cat = categorize_rainfall(gauge)
                if gauge_cat is None:
                    continue
                cat_entry = category_stats[gauge_cat]
                cat_entry["obs"] += 1

                if raw_val is not None and math.isfinite(raw_val):
                    raw_cat = categorize_rainfall(raw_val)
                    cat_entry["raw_count"] += 1
                    cat_entry["raw_abs_error"] += abs(raw_val - gauge)
                    if raw_cat == gauge_cat:
                        cat_entry["raw_match"] += 1
                    increment_confusion(confusion_raw, gauge_cat, raw_cat)

                if corr_val is not None and math.isfinite(corr_val):
                    corr_cat = categorize_rainfall(corr_val)
                    cat_entry["corr_count"] += 1
                    cat_entry["corr_abs_error"] += abs(corr_val - gauge)
                    if corr_cat == gauge_cat:
                        cat_entry["corr_match"] += 1
                    increment_confusion(confusion_corr, gauge_cat, corr_cat)

                gauge_presence = categorize_presence(gauge, rain_threshold)
                if gauge_presence is None:
                    continue

                if raw_val is not None and math.isfinite(raw_val):
                    raw_presence = categorize_presence(raw_val, rain_threshold)
                    increment_confusion(presence_confusions["raw"], gauge_presence, raw_presence)
                    raw_actual_bin = "rain" if gauge_presence == "rain" else "not_rain"
                    raw_pred_bin = None
                    if raw_presence is not None:
                        raw_pred_bin = "rain" if raw_presence == "rain" else "not_rain"
                    increment_confusion(binary_confusions["raw"], raw_actual_bin, raw_pred_bin)

                if corr_val is not None and math.isfinite(corr_val):
                    corr_presence = categorize_presence(corr_val, rain_threshold)
                    increment_confusion(presence_confusions["corrected"], gauge_presence, corr_presence)
                    corr_actual_bin = "rain" if gauge_presence == "rain" else "not_rain"
                    corr_pred_bin = None
                    if corr_presence is not None:
                        corr_pred_bin = "rain" if corr_presence == "rain" else "not_rain"
                    increment_confusion(binary_confusions["corrected"], corr_actual_bin, corr_pred_bin)

    ensure_dir(output_dir)
    mode_dir = output_dir / mode
    ensure_dir(mode_dir)

    # Rainfall category summary
    category_path = mode_dir / f"evaluation_{mode}_rainfall_categories.csv"
    with category_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "category",
            "obs_count",
            "raw_count",
            "raw_mae",
            "raw_match_ratio",
            "corrected_count",
            "corrected_mae",
            "corrected_match_ratio",
        ])
        for cat in RAIN_CATEGORIES:
            stats = category_stats[cat]
            raw_mae = None
            corr_mae = None
            raw_ratio = None
            corr_ratio = None
            if stats["raw_count"]:
                raw_mae = stats["raw_abs_error"] / stats["raw_count"]
                raw_ratio = stats["raw_match"] / stats["raw_count"]
            if stats["corr_count"]:
                corr_mae = stats["corr_abs_error"] / stats["corr_count"]
                corr_ratio = stats["corr_match"] / stats["corr_count"]
            writer.writerow([
                cat,
                stats["obs"],
                stats["raw_count"],
                f"{raw_mae:.3f}" if raw_mae is not None and math.isfinite(raw_mae) else "",
                f"{raw_ratio:.3f}" if raw_ratio is not None and math.isfinite(raw_ratio) else "",
                stats["corr_count"],
                f"{corr_mae:.3f}" if corr_mae is not None and math.isfinite(corr_mae) else "",
                f"{corr_ratio:.3f}" if corr_ratio is not None and math.isfinite(corr_ratio) else "",
            ])

    # Rainfall confusion matrices
    for variant, matrix in (("raw", confusion_raw), ("corrected", confusion_corr)):
        path = mode_dir / f"evaluation_{mode}_rainfall_confusion_{variant}.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["actual"] + RAIN_CATEGORIES)
            for actual in RAIN_CATEGORIES:
                row = [actual] + [matrix[actual][pred] for pred in RAIN_CATEGORIES]
                writer.writerow(row)

    # Presence confusion matrices and summary
    presence_summary_path = mode_dir / f"evaluation_{mode}_presence_summary.csv"
    with presence_summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "variant",
            "total_pairs",
            "accuracy",
            "precision_rain",
            "recall_rain",
            "f1_rain",
            "rain_threshold",
        ])
        for variant in ("raw", "corrected"):
            binary = binary_confusions[variant]
            tp = binary["rain"]["rain"]
            fp = binary["not_rain"]["rain"]
            fn = binary["rain"]["not_rain"]
            tn = binary["not_rain"]["not_rain"]
            total = tp + fp + fn + tn
            accuracy = (tp + tn) / total if total else None
            precision = tp / (tp + fp) if (tp + fp) else None
            recall = tp / (tp + fn) if (tp + fn) else None
            f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
            writer.writerow([
                variant,
                total,
                f"{accuracy:.3f}" if accuracy is not None and math.isfinite(accuracy) else "",
                f"{precision:.3f}" if precision is not None and math.isfinite(precision) else "",
                f"{recall:.3f}" if recall is not None and math.isfinite(recall) else "",
                f"{f1:.3f}" if f1 is not None and math.isfinite(f1) else "",
                f"{rain_threshold:.3f}",
            ])

    for variant, matrix in presence_confusions.items():
        path = mode_dir / f"evaluation_{mode}_presence_confusion_categories_{variant}.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["actual"] + PRESENCE_CATEGORIES)
            for actual in PRESENCE_CATEGORIES:
                row = [actual] + [matrix[actual][pred] for pred in PRESENCE_CATEGORIES]
                writer.writerow(row)

    for variant, matrix in binary_confusions.items():
        path = mode_dir / f"evaluation_{mode}_presence_confusion_binary_{variant}.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["actual"] + BINARY_CATEGORIES)
            for actual in BINARY_CATEGORIES:
                row = [actual] + [matrix[actual][pred] for pred in BINARY_CATEGORIES]
                writer.writerow(row)

    print(f"Mode {mode}: processed {sample_counter} samples across {len(files)} stations.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corrected-dir",
        type=Path,
        default=Path("analysis/wradlib_corrected"),
        help="Directory containing per-station *_<mode>_corrected.csv files.",
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        default=["rainfall_n1", "rainfall_n4", "rainfall_n8", "rainfall_n4corners"],
        help="Rainfall modes to evaluate (must match column names in the corrected CSVs).",
    )
    parser.add_argument(
        "--rain-threshold",
        type=float,
        default=0.5,
        help="Rainfall threshold (mm) to differentiate between trace and rain.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/wradlib_corrected/evaluation"),
        help="Directory where evaluation CSVs will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    for mode in args.modes:
        print(f"Evaluating mode {mode} …")
        process_mode(args.corrected_dir, mode, args.rain_threshold, args.output_dir)

    print("Evaluation complete.")


if __name__ == "__main__":
    main()

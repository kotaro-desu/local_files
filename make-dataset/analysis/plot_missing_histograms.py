#!/usr/bin/env python3
"""Generate histograms showing rainfall data gaps by time and by station.

This script scans the JMA 10-minute rainfall CSV archive (``JMA/tenmin_all_fixed``)
to quantify how often the rainfall column is missing. Two histograms are
produced:

* Missing counts aggregated by day (time axis)
* Missing counts aggregated by station (station axis)

In addition to the plots, aggregated CSV summaries are written so the counts
can be inspected or reused later.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import matplotlib


matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


MISSING_TOKENS = {"", "--", "NaN"}


def detect_columns(fieldnames: list[str]) -> tuple[Optional[str], Optional[str]]:
    datetime_col: Optional[str] = None
    rain_col: Optional[str] = None

    lowered = {name.lower(): name for name in fieldnames}
    if "datetime" in lowered:
        datetime_col = lowered["datetime"]
    else:
        for name in fieldnames:
            if any(token in name for token in ("日時", "時刻", "時間")):
                datetime_col = name
                break

    for name in fieldnames:
        if "降水" in name:
            rain_col = name
            break
    if rain_col is None:
        for candidate in ("precip", "precipitation", "rain", "rainfall"):
            if candidate in lowered:
                rain_col = lowered[candidate]
                break

    return datetime_col, rain_col


def load_station_lookup(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data.get("data", [])
    lookup: Dict[str, str] = {}
    for row in records:
        try:
            prec_no = int(row["prec_no"])
            block_no = int(row["block_no"])
        except (KeyError, ValueError):
            continue
        station_id = f"prec{prec_no:02d}_block{block_no:05d}"
        lookup[station_id] = row.get("name", "")
    return lookup


def scan_missing_counts(jma_dir: Path) -> tuple[
    Counter,
    Counter,
    Counter,
    Counter,
]:
    missing_by_date: Counter = Counter()
    total_by_date: Counter = Counter()
    missing_by_station: Counter = Counter()
    total_by_station: Counter = Counter()

    csv_pattern = re.compile(r"10min_prec(\d+)_block(\d+)\.csv$")

    for path in sorted(jma_dir.glob("10min_prec*_block*.csv")):
        match = csv_pattern.match(path.name)
        if not match:
            continue
        prec_no = int(match.group(1))
        block_no = int(match.group(2))
        station_id = f"prec{prec_no:02d}_block{block_no:05d}"

        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                continue
            datetime_col, rain_col = detect_columns(reader.fieldnames)
            if datetime_col is None or rain_col is None:
                continue

            for row in reader:
                dt_raw = (row.get(datetime_col) or "").strip()
                rain_raw = (row.get(rain_col) or "").strip()
                if not dt_raw:
                    continue

                try:
                    dt = datetime.fromisoformat(dt_raw)
                except ValueError:
                    # Skip malformed timestamps
                    continue

                date_key = dt.date()
                total_by_date[date_key] += 1
                total_by_station[station_id] += 1

                if rain_raw in MISSING_TOKENS:
                    missing_by_date[date_key] += 1
                    missing_by_station[station_id] += 1
                    continue

                try:
                    value = float(rain_raw)
                except ValueError:
                    missing_by_date[date_key] += 1
                    missing_by_station[station_id] += 1
                    continue

                if not math.isfinite(value):
                    missing_by_date[date_key] += 1
                    missing_by_station[station_id] += 1

    return missing_by_date, total_by_date, missing_by_station, total_by_station


def save_counts_csv(
    output_path: Path,
    counts: Counter,
    totals: Counter,
    station_lookup: Optional[Dict[str, str]] = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, count in counts.items():
        total = totals.get(key, 0)
        ratio = count / total if total else 0.0
        if station_lookup is not None:
            name = station_lookup.get(key, "")
            rows.append((key, name, total, count, ratio))
        else:
            rows.append((key, total, count, ratio))

    rows.sort()

    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if station_lookup is not None:
            writer.writerow(["station_id", "station_name", "total_records", "missing_records", "missing_ratio"])
        else:
            writer.writerow(["date", "total_records", "missing_records", "missing_ratio"])
        for row in rows:
            writer.writerow(row)


def plot_missing_by_date(output_path: Path, counts: Counter, totals: Counter) -> None:
    if not counts:
        return
    dates = sorted(counts.keys())
    values = [counts[d] for d in dates]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(dates, values, width=0.8, color="#1f77b4")
    ax.set_title("Missing rainfall entries by date")
    ax.set_xlabel("Date")
    ax.set_ylabel("Missing count")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_missing_by_station_hist(output_path: Path, counts: Counter) -> None:
    if not counts:
        return
    values = list(counts.values())
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(values, bins=50, color="#ff7f0e", edgecolor="black")
    ax.set_title("Distribution of missing rainfall counts per station")
    ax.set_xlabel("Missing count")
    ax.set_ylabel("Number of stations")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jma-dir",
        type=Path,
        default=Path("JMA/tenmin_all_fixed"),
        help="Directory containing JMA 10-minute rainfall CSV files.",
    )
    parser.add_argument(
        "--station-json",
        type=Path,
        default=Path("JMA/stations_filtered_for_xrain.json"),
        help="Optional station metadata JSON for name lookup.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/missing_histograms"),
        help="Directory where plots and CSV summaries will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    missing_by_date, total_by_date, missing_by_station, total_by_station = scan_missing_counts(args.jma_dir)

    station_lookup = load_station_lookup(args.station_json)

    save_counts_csv(
        args.output_dir / "missing_by_date.csv",
        missing_by_date,
        total_by_date,
        station_lookup=None,
    )
    save_counts_csv(
        args.output_dir / "missing_by_station.csv",
        missing_by_station,
        total_by_station,
        station_lookup=station_lookup,
    )

    plot_missing_by_date(
        args.output_dir / "missing_by_date_histogram.png",
        missing_by_date,
        total_by_date,
    )
    plot_missing_by_station_hist(
        args.output_dir / "missing_by_station_histogram.png",
        missing_by_station,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Analyse AMeDAS gauge availability for wradlib KED corrections.

This utility mirrors the gauge filtering logic in
``analysis/run_camera_corrected_rainfall.py`` and reports time intervals where
fewer than the requested number of gauges remained usable after quality checks.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

from analysis.run_wradlib_correction import (
    XrainAggregator,
    build_station_catalog,
    daterange,
    load_stations_metadata,
)
from analysis.run_camera_corrected_rainfall import Transformer

try:
    from wradlib import adjust as wrl_adjust
except ImportError as exc:  # pragma: no cover - environment specific
    raise RuntimeError("wradlib is required to run this analysis") from exc


@dataclass
class IntervalResult:
    timestamp: datetime
    total_stations: int
    valid_before_threshold: int
    usable_for_ked: int
    station_ids: Sequence[str]
    latitudes: Sequence[float]
    longitudes: Sequence[float]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Report 10-minute intervals where the wradlib KED gauge selection "
            "falls below a requested threshold"
        )
    )
    parser.add_argument("--region", required=True, help="Region code (e.g. KANTO001)")
    parser.add_argument(
        "--xrain-root",
        type=Path,
        required=True,
        help="Directory containing XRAIN data_part_*.tar archives",
    )
    parser.add_argument(
        "--jma-dir",
        type=Path,
        required=True,
        help="Directory containing 10-minute AMeDAS rainfall CSVs",
    )
    parser.add_argument(
        "--stations-json",
        type=Path,
        required=True,
        help="Station metadata JSON (same as run_camera_corrected_rainfall)",
    )
    parser.add_argument(
        "--start",
        type=parse_iso8601,
        required=True,
        help="Inclusive start timestamp (UTC)",
    )
    parser.add_argument(
        "--end",
        type=parse_iso8601,
        required=True,
        help="Exclusive end timestamp (UTC)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis/station_support_deficits.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--min-gauges",
        type=int,
        default=12,
        help="Preferred minimum usable gauges (default: 12)",
    )
    parser.add_argument(
        "--filter-min-gauges",
        type=int,
        default=3,
        help="Lower bound used during safety filtering (mirrors pipeline)",
    )
    parser.add_argument(
        "--min-raw",
        type=float,
        default=1e-3,
        help="Minimum raw rainfall at gauges before we trust the measurement",
    )
    parser.add_argument(
        "--nnear",
        type=int,
        default=8,
        help="RawAtObs nnear parameter (matches pipeline default)",
    )
    parser.add_argument(
        "--raw-stat",
        choices=["mean", "median"],
        default="mean",
        help="RawAtObs stat parameter",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=6,
        help="Grid stride for the radar subset (default: 6 ~ 250 m grid)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("analysis/xrain_cache"),
        help="Cache directory for extracted XRAIN composites",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional limit on number of deficit rows written (0 = all)",
    )
    return parser


def parse_iso8601(text: str) -> datetime:
    return datetime.fromisoformat(text)


def select_ked_gauges(
    obs_values: np.ndarray,
    raw_at_obs: np.ndarray,
    filter_min_gauges: int,
    min_raw: float,
) -> tuple[np.ndarray, np.ndarray]:
    mask_valid = np.isfinite(obs_values) & np.isfinite(raw_at_obs)
    ix_valid = np.nonzero(mask_valid)[0]
    if ix_valid.size == 0:
        return ix_valid, ix_valid

    raw_valid = raw_at_obs[ix_valid]
    safe_mask = np.isfinite(raw_valid) & (np.abs(raw_valid) >= min_raw)
    if np.count_nonzero(safe_mask) < filter_min_gauges:
        safe_mask = np.isfinite(raw_valid)
    safe_ix = ix_valid[safe_mask]
    if safe_ix.size < filter_min_gauges:
        return ix_valid, safe_ix

    # Replicate additional finite filtering performed in the pipeline
    raw_safe = raw_at_obs[safe_ix]
    obs_safe = obs_values[safe_ix]
    epsilon = (obs_safe - raw_safe) / (raw_safe ** 2 + 1.0)
    delta = ((obs_safe - epsilon) / raw_safe) - 1.0

    finite_mask = np.isfinite(epsilon) & np.isfinite(delta) & np.isfinite(raw_safe)
    if np.count_nonzero(finite_mask) < filter_min_gauges:
        finite_mask = np.isfinite(epsilon) & np.isfinite(delta)
    safe_ix = safe_ix[finite_mask]
    return ix_valid, safe_ix


def analyse_interval_support(
    aggregator: XrainAggregator,
    stations: Sequence,
    station_ids: List[str],
    station_lats: np.ndarray,
    station_lons: np.ndarray,
    sampler: wrl_adjust.RawAtObs,
    end_time: datetime,
    min_raw: float,
    filter_min_gauges: int,
) -> IntervalResult:
    accum, _, _ = aggregator.aggregate_interval(end_time)
    raw_flat = accum.ravel()

    obs_values = np.asarray(
        [st.rainfall.get(end_time, math.nan) for st in stations],
        dtype=np.float32,
    )

    raw_at_obs = np.asarray(sampler(raw_flat), dtype=np.float32)

    valid_ix, safe_ix = select_ked_gauges(obs_values, raw_at_obs, filter_min_gauges, min_raw)

    used_ids = [station_ids[i] for i in safe_ix]
    used_lats = station_lats[safe_ix]
    used_lons = station_lons[safe_ix]

    return IntervalResult(
        timestamp=end_time,
        total_stations=len(station_ids),
        valid_before_threshold=int(valid_ix.size),
        usable_for_ked=int(safe_ix.size),
        station_ids=used_ids,
        latitudes=used_lats.tolist(),
        longitudes=used_lons.tolist(),
    )


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    meta = load_stations_metadata(args.stations_json)
    aggregator = XrainAggregator(
        root=args.xrain_root,
        region_code=args.region,
        cache_dir=args.cache_dir,
        stride=args.stride,
        min_minutes=6,
    )

    lon_grid, lat_grid = aggregator.ensure_grid(args.start)
    lon_bounds = (float(np.min(lon_grid)), float(np.max(lon_grid)))
    lat_bounds = (float(np.min(lat_grid)), float(np.max(lat_grid)))

    stations = build_station_catalog(meta, args.jma_dir, lon_bounds, lat_bounds)
    if not stations:
        raise RuntimeError("No stations found within the radar domain")

    lon_min = min(st.lon for st in stations)
    lon_max = max(st.lon for st in stations)
    lat_min = min(st.lat for st in stations)
    lat_max = max(st.lat for st in stations)
    aggregator.set_subset((lon_min, lon_max), (lat_min, lat_max))

    station_ids = [st.station_id for st in stations]
    station_lats = np.asarray([st.lat for st in stations], dtype=np.float64)
    station_lons = np.asarray([st.lon for st in stations], dtype=np.float64)

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    obs_x, obs_y = transformer.transform(station_lons, station_lats)
    lon_subset, lat_subset = aggregator.subset_grids()
    trg_x, trg_y = transformer.transform(lon_subset, lat_subset)
    raw_coords = np.column_stack([trg_x.ravel(), trg_y.ravel()])
    obs_coords = np.column_stack([obs_x, obs_y])

    sampler = wrl_adjust.RawAtObs(
        obs_coords,
        raw_coords,
        nnear=args.nnear,
        stat=args.raw_stat,
    )

    deficit_rows: List[IntervalResult] = []
    usage_counter: Counter[str] = Counter()

    for end_time in daterange(args.start + timedelta(minutes=10), args.end, timedelta(minutes=10)):
        result = analyse_interval_support(
            aggregator,
            stations,
            station_ids,
            station_lats,
            station_lons,
            sampler,
            end_time,
            min_raw=args.min_raw,
            filter_min_gauges=args.filter_min_gauges,
        )
        if result.usable_for_ked < args.min_gauges:
            deficit_rows.append(result)
            usage_counter.update(result.station_ids)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    max_rows = args.max_rows if args.max_rows and args.max_rows > 0 else None

    with args.output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "timestamp",
                "usable_for_ked",
                "valid_before_threshold",
                "total_stations",
                "station_ids",
                "lat_min",
                "lat_max",
                "lon_min",
                "lon_max",
            ]
        )
        for idx, row in enumerate(deficit_rows):
            if max_rows is not None and idx >= max_rows:
                break
            if row.station_ids:
                lat_min = float(np.min(row.latitudes))
                lat_max = float(np.max(row.latitudes))
                lon_min = float(np.min(row.longitudes))
                lon_max = float(np.max(row.longitudes))
            else:
                lat_min = lat_max = lon_min = lon_max = float("nan")
            writer.writerow(
                [
                    row.timestamp.isoformat(),
                    row.usable_for_ked,
                    row.valid_before_threshold,
                    row.total_stations,
                    ";".join(row.station_ids),
                    f"{lat_min:.6f}" if math.isfinite(lat_min) else "",
                    f"{lat_max:.6f}" if math.isfinite(lat_max) else "",
                    f"{lon_min:.6f}" if math.isfinite(lon_min) else "",
                    f"{lon_max:.6f}" if math.isfinite(lon_max) else "",
                ]
            )

    if deficit_rows:
        summary_path = args.output.with_suffix(".summary.txt")
        with summary_path.open("w", encoding="utf-8") as fh:
            total = len(deficit_rows)
            fh.write(f"Total deficit intervals: {total}\n")
            fh.write("Top stations participating in deficit cases:\n")
            for station_id, count in usage_counter.most_common(20):
                fh.write(f"  {station_id}: {count}\n")
    else:
        print("No intervals fell below the requested gauge threshold.")


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()

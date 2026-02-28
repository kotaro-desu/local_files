"""AMeDAS coverage diagnostics for XRAIN regions.

This utility inspects the ten-minute rainfall CSV files under ``--jma-dir``
and reports the timestamps where fewer than ``--min-stations`` gauges are
available inside the XRAIN radar footprint for a target region.  The goal is
to reproduce the availability conditions that the wradlib-based pipeline uses
without performing any expensive radar processing.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.run_wradlib_correction import (
    XrainAggregator,
    build_station_catalog,
    load_stations_metadata,
    Station,
)


LOGGER = logging.getLogger("station_coverage")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def daterange(start: datetime, end: datetime, step: timedelta) -> Iterable[datetime]:
    cursor = start
    while cursor < end:
        yield cursor
        cursor += step


def resolve_grid_bounds(
    aggregator: XrainAggregator,
    start: datetime,
    *,
    search_back_minutes: int = 24 * 60,
    search_forward_minutes: int = 24 * 60,
) -> Tuple[Tuple[float, float], Tuple[float, float], datetime]:
    """Find a minute composite close to ``start`` and return lon/lat bounds."""

    candidates: List[datetime] = [start]

    for minutes in range(1, search_back_minutes + 1):
        candidates.append(start - timedelta(minutes=minutes))

    for minutes in range(1, search_forward_minutes + 1):
        candidates.append(start + timedelta(minutes=minutes))

    for candidate in candidates:
        try:
            lon_grid, lat_grid = aggregator.ensure_grid(candidate)
        except FileNotFoundError:
            continue
        lon_bounds = (float(np.min(lon_grid)), float(np.max(lon_grid)))
        lat_bounds = (float(np.min(lat_grid)), float(np.max(lat_grid)))
        if candidate != start:
            LOGGER.warning(
                "No composite at %s; using %s to determine radar bounds",
                start.isoformat(),
                candidate.isoformat(),
            )
        return lon_bounds, lat_bounds, candidate

    raise FileNotFoundError(
        f"Unable to locate any composite within ±24h of {start.isoformat()}"
    )


def timeline(start: datetime, end: datetime) -> pd.DatetimeIndex:
    if end <= start:
        raise ValueError("End must be after start")
    return pd.date_range(start=start, end=end, freq="10min", inclusive="left")


def build_valid_matrix(
    stations: Sequence[Station],
    time_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    series_list: List[pd.Series] = []
    for station in stations:
        rainfall = station.rainfall
        if not rainfall:
            data = pd.Series(dtype=bool)
        else:
            idx = pd.Index(rainfall.keys(), name="timestamp")
            idx = idx.sort_values()
            mask = (idx >= time_index[0]) & (idx < time_index[-1] + timedelta(minutes=10))
            idx = idx[mask]
            valid = pd.Series(True, index=idx, name=station.station_id)
            data = valid
        aligned = data.reindex(time_index, fill_value=False)
        aligned.name = station.station_id
        series_list.append(aligned)

    if not series_list:
        return pd.DataFrame(index=time_index)

    matrix = pd.concat(series_list, axis=1)
    matrix.index.name = "timestamp"
    return matrix


def summarise_low_support(
    matrix: pd.DataFrame,
    stations: Dict[str, Station],
    *,
    min_stations: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    counts = matrix.sum(axis=1).astype(int)
    low_mask = counts < min_stations
    low_matrix = matrix[low_mask]

    rows: List[Dict[str, object]] = []
    contributions: Dict[str, int] = {}

    for timestamp, row in low_matrix.iterrows():
        active_ids = [sid for sid, present in row.items() if present]
        info: Dict[str, object] = {
            "timestamp": timestamp.isoformat(),
            "count": len(active_ids),
        }
        if active_ids:
            lats = [stations[sid].lat for sid in active_ids]
            lons = [stations[sid].lon for sid in active_ids]
            info.update(
                {
                    "lat_min": float(np.min(lats)),
                    "lat_max": float(np.max(lats)),
                    "lon_min": float(np.min(lons)),
                    "lon_max": float(np.max(lons)),
                    "stations": ";".join(active_ids),
                }
            )
        else:
            info.update(
                {
                    "lat_min": np.nan,
                    "lat_max": np.nan,
                    "lon_min": np.nan,
                    "lon_max": np.nan,
                    "stations": "",
                }
            )
        rows.append(info)

        for sid in active_ids:
            contributions[sid] = contributions.get(sid, 0) + 1

    low_df = pd.DataFrame(rows)
    contrib_rows = []
    for sid, count in sorted(contributions.items(), key=lambda kv: (-kv[1], kv[0])):
        st = stations[sid]
        contrib_rows.append(
            {
                "station_id": sid,
                "name": st.name,
                "lat": st.lat,
                "lon": st.lon,
                "occurrences": count,
            }
        )

    return low_df, pd.DataFrame(contrib_rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Report timestamps where AMeDAS coverage falls below a threshold",
    )
    parser.add_argument("--regions", nargs="+", required=True, help="Region codes")
    parser.add_argument(
        "--region-root",
        action="append",
        default=[],
        help="Optional overrides of the form REGION=PATH to map specific regions to distinct XRAIN roots.",
    )
    parser.add_argument("--xrain-root", type=Path, required=True, help="Default XRAIN archive root")
    parser.add_argument("--cache-dir", type=Path, default=Path("analysis/xrain_cache"))
    parser.add_argument("--jma-dir", type=Path, required=True, help="Directory with 10-minute CSVs")
    parser.add_argument("--stations-json", type=Path, required=True, help="Station metadata JSON")
    parser.add_argument("--start", type=datetime.fromisoformat, required=True)
    parser.add_argument("--end", type=datetime.fromisoformat, required=True)
    parser.add_argument("--min-stations", type=int, default=12, help="Coverage threshold")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/station_coverage"))
    parser.add_argument("--grid-stride", type=int, default=6)
    parser.add_argument("--min-minutes", type=int, default=6)
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    opts = parser.parse_args(args=args)

    logging.basicConfig(level=logging.DEBUG if opts.verbose else logging.INFO)
    opts.output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_stations_metadata(opts.stations_json)

    overrides: Dict[str, Path] = {}
    for entry in opts.region_root:
        if "=" not in entry:
            parser.error(f"Invalid --region-root entry {entry!r}; expected REGION=PATH")
        region_key, path_str = entry.split("=", 1)
        region_key = region_key.strip().upper()
        path_obj = Path(path_str.strip())
        if not region_key:
            parser.error(f"Invalid region key in mapping {entry!r}")
        overrides[region_key] = path_obj

    combined_counts: List[pd.DataFrame] = []
    combined_low: List[pd.DataFrame] = []
    combined_contrib: List[pd.DataFrame] = []

    time_index = timeline(opts.start, opts.end)

    for region in opts.regions:
        LOGGER.info("Processing region %s", region)
        region_key = region.upper()
        root_path = overrides.get(region_key, opts.xrain_root)
        aggregator = XrainAggregator(
            root=root_path,
            region_code=region,
            cache_dir=opts.cache_dir,
            stride=opts.grid_stride,
            min_minutes=opts.min_minutes,
            auto_download=False,
        )

        lon_bounds, lat_bounds, ref_time = resolve_grid_bounds(aggregator, opts.start)
        LOGGER.info(
            "Using %s to establish bounds: lon %.3f-%.3f, lat %.3f-%.3f",
            ref_time.isoformat(),
            lon_bounds[0],
            lon_bounds[1],
            lat_bounds[0],
            lat_bounds[1],
        )

        stations_list = build_station_catalog(
            metadata,
            opts.jma_dir,
            lon_bounds,
            lat_bounds,
        )

        if not stations_list:
            LOGGER.warning("No stations found for region %s", region)
            continue

        station_map = {st.station_id: st for st in stations_list}

        matrix = build_valid_matrix(stations_list, time_index)

        counts = matrix.sum(axis=1).astype(int)
        counts_df = counts.to_frame(name="station_count").reset_index()
        counts_df.insert(0, "region", region)
        counts_path = opts.output_dir / f"coverage_counts_{region}.csv"
        counts_df.to_csv(counts_path, index=False)
        LOGGER.info("Wrote coverage counts to %s", counts_path)
        combined_counts.append(counts_df)

        low_df, contrib_df = summarise_low_support(
            matrix,
            station_map,
            min_stations=opts.min_stations,
        )

        if not low_df.empty:
            low_df.insert(0, "region", region)
        if not contrib_df.empty:
            contrib_df.insert(0, "region", region)

        low_path = opts.output_dir / f"low_support_intervals_{region}.csv"
        contrib_path = opts.output_dir / f"station_contributions_{region}.csv"

        low_df.to_csv(low_path, index=False)
        contrib_df.to_csv(contrib_path, index=False)
        LOGGER.info(
            "Identified %d low-support intervals (threshold=%d)",
            len(low_df),
            opts.min_stations,
        )

        if not low_df.empty:
            combined_low.append(low_df)
        if not contrib_df.empty:
            combined_contrib.append(contrib_df)

    if combined_counts:
        all_counts = pd.concat(combined_counts, ignore_index=True)
        all_counts.to_csv(opts.output_dir / "coverage_counts_all.csv", index=False)

    if combined_low:
        all_low = pd.concat(combined_low, ignore_index=True)
        all_low.to_csv(opts.output_dir / "low_support_intervals_all.csv", index=False)

    if combined_contrib:
        all_contrib = pd.concat(combined_contrib, ignore_index=True)
        all_contrib.to_csv(opts.output_dir / "station_contributions_all.csv", index=False)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

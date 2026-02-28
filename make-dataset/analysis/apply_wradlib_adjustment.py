#!/usr/bin/env python3
"""Bias-correct XRAIN station rainfall series using wradlib-inspired mixed modelling.

This implementation follows the mixed error idea presented in wradlib's
``AdjustMixed`` (combined additive + multiplicative bias) but applies it to the
time-series domain where only station-wise radar samples are available. For
each station we solve the least-squares problem

.. math::

   R_{\text{gauge}} = (1 + \delta) \cdot R_{\text{radar}} + \varepsilon

and then apply the fitted coefficients to every timestamp. The regression step
uses wradlib's validity helpers to mirror wradlib's data filtering rules.

Outputs:

* Per-station CSVs ``xrain_precXX_blockYYYYY_<mode>_corrected.csv`` storing
  raw vs. corrected radar alongside the gauge observations.
* A summary CSV with per-station and global MAE/RMSE before/after correction,
  plus the fitted parameters (delta and epsilon).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from wradlib.adjust import util as wrl_util

from run_wradlib_correction import decode_rainfall_value

XR_GRID_WIDTH = 4757
XR_GRID_HEIGHT = 3712


@dataclass
class StationMeta:
    station_id: str
    name: str
    prec_no: int
    block_no: int
    lat: float
    lon: float
    pixel_x: int
    pixel_y: int


@dataclass
class StationSeries:
    meta: StationMeta
    datetimes: List[str]
    gauge_mm: List[float]
    radar_mm: List[float]
    delta: Optional[float] = None
    epsilon: Optional[float] = None

    def append(self, dt: str, gauge: float, radar: float) -> None:
        self.datetimes.append(dt)
        self.gauge_mm.append(gauge)
        self.radar_mm.append(radar)


# ---------------------------------------------------------------------------
# CSV helpers


def detect_datetime_column(fieldnames: Iterable[str]) -> Optional[str]:
    lowered = {f.lower(): f for f in fieldnames}
    for candidate in ("datetime", "timestamp"):
        if candidate in lowered:
            return lowered[candidate]
    for name in fieldnames:
        if any(key in name for key in ("日時", "時刻", "時間")):
            return name
    return None


def detect_rain_column(fieldnames: Iterable[str]) -> Optional[str]:
    for name in fieldnames:
        if "降水" in name:
            return name
    lowered = {f.lower(): f for f in fieldnames}
    for candidate in ("precip", "precipitation", "rain", "rainfall"):
        if candidate in lowered:
            return lowered[candidate]
    return None


def read_jma_series(path: Path) -> Tuple[Dict[str, float], Optional[str], Optional[int], Optional[int]]:
    """Return datetime->rainfall(mm) mapping alongside metadata."""

    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        if not fieldnames:
            return {}, None, None, None

        dt_col = detect_datetime_column(fieldnames)
        rain_col = detect_rain_column(fieldnames)
        name_col = next((c for c in fieldnames if c.lower() == "station_name"), None)
        prec_col = next((c for c in fieldnames if c.lower() == "prec_no"), None)
        block_col = next((c for c in fieldnames if c.lower() == "block_no"), None)

        if not dt_col or not rain_col or not name_col or not prec_col or not block_col:
            return {}, None, None, None

        series: Dict[str, float] = {}
        station_name: Optional[str] = None
        prec_no: Optional[int] = None
        block_no: Optional[int] = None

        for row in reader:
            dt = (row.get(dt_col) or "").strip()
            if not dt:
                continue
            val_raw = (row.get(rain_col) or "").strip()
            decoded = decode_rainfall_value(val_raw)
            if decoded is None:
                continue
            rain = float(decoded)
            series[dt] = rain

            if station_name is None:
                station_name = (row.get(name_col) or "").strip() or None
            if prec_no is None:
                try:
                    prec_no = int(row.get(prec_col) or "")
                except ValueError:
                    prec_no = None
            if block_no is None:
                try:
                    block_no = int(row.get(block_col) or "")
                except ValueError:
                    block_no = None

    return series, station_name, prec_no, block_no


def read_radar_series(path: Path, mode: str) -> Tuple[Dict[str, float], Optional[int], Optional[int]]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "datetime" not in reader.fieldnames:
            return {}, None, None

        pixel_x: Optional[int] = None
        pixel_y: Optional[int] = None
        series: Dict[str, float] = {}

        for row in reader:
            dt = (row.get("datetime") or "").strip()
            if not dt:
                continue
            raw_val = (row.get(mode) or "").strip()
            if not raw_val:
                continue
            try:
                rain = float(raw_val)
            except ValueError:
                continue
            series[dt] = rain

            if pixel_x is None and "pixel_x" in row and row["pixel_x"]:
                try:
                    pixel_x = int(float(row["pixel_x"]))
                except ValueError:
                    pixel_x = None
            if pixel_y is None and "pixel_y" in row and row["pixel_y"]:
                try:
                    pixel_y = int(float(row["pixel_y"]))
                except ValueError:
                    pixel_y = None

    return series, pixel_x, pixel_y


# ---------------------------------------------------------------------------
# Core logic


def load_station_metadata(path: Path) -> Dict[Tuple[int, int], StationMeta]:
    meta: Dict[Tuple[int, int], StationMeta] = {}
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data.get("data", []):
        prec_no = int(row["prec_no"])
        block_no = int(row["block_no"])
        station_id = f"prec{prec_no:02d}_block{block_no:05d}"
        lat = float(row["lat_deg"]) + float(row["lat_min"]) / 60.0
        lon = float(row["lon_deg"]) + float(row["lon_min"]) / 60.0
        meta[(prec_no, block_no)] = StationMeta(
            station_id=station_id,
            name=row.get("name", ""),
            prec_no=prec_no,
            block_no=block_no,
            lat=lat,
            lon=lon,
            pixel_x=-1,
            pixel_y=-1,
        )
    return meta


def build_station_series(
    jma_dir: Path,
    radar_dir: Path,
    radar_pattern: str,
    mode: str,
    min_overlap: int,
    stations_json: Path,
) -> List[StationSeries]:
    metadata = load_station_metadata(stations_json)
    jma_files = sorted(jma_dir.glob("10min_prec*_block*.csv"))
    series_list: List[StationSeries] = []

    for jma_path in jma_files:
        match = re.match(r"10min_prec(\d+)_block(\d+)\.csv", jma_path.name)
        if not match:
            continue
        prec_no = int(match.group(1))
        block_no = int(match.group(2))
        station_meta = metadata.get((prec_no, block_no))
        if station_meta is None:
            continue

        gauge_series, station_name, prec_from_csv, block_from_csv = read_jma_series(jma_path)
        if not gauge_series:
            continue

        radar_name = radar_pattern.format(
            prec_no=prec_no,
            block_no=block_no,
            block_no5=f"{block_no:05d}",
        )
        radar_path = radar_dir / radar_name
        if not radar_path.exists():
            continue

        radar_series, px, py = read_radar_series(radar_path, mode)
        if not radar_series:
            continue

        overlap = sorted(set(gauge_series.keys()) & set(radar_series.keys()))
        if len(overlap) < min_overlap:
            continue

        meta = StationMeta(
            station_id=station_meta.station_id,
            name=station_name or station_meta.name,
            prec_no=prec_no,
            block_no=block_no,
            lat=station_meta.lat,
            lon=station_meta.lon,
            pixel_x=px if px is not None else station_meta.pixel_x,
            pixel_y=py if py is not None else station_meta.pixel_y,
        )

        series = StationSeries(meta=meta, datetimes=[], gauge_mm=[], radar_mm=[])
        for dt in overlap:
            g_val = gauge_series[dt]
            r_val = radar_series[dt]
            if math.isnan(g_val) or math.isnan(r_val):
                continue
            series.append(dt, g_val, r_val)

        if len(series.datetimes) >= min_overlap:
            series_list.append(series)

    return series_list


def fit_mixed_bias(gauge: np.ndarray, radar: np.ndarray) -> Tuple[float, float]:
    """Solve for (delta, epsilon) using least squares."""

    valid_g = wrl_util._idvalid(gauge, minval=None)
    valid_r = wrl_util._idvalid(radar, minval=None)
    valid = np.intersect1d(valid_g, valid_r)
    if valid.size == 0:
        raise ValueError("No valid gauge/radar samples")

    g = gauge[valid]
    r = radar[valid]

    A = np.vstack([r, np.ones_like(r)]).T
    slope, intercept = np.linalg.lstsq(A, g, rcond=None)[0]
    delta = slope - 1.0
    epsilon = intercept
    return delta, epsilon


def apply_bias(delta: float, epsilon: float, radar: np.ndarray) -> np.ndarray:
    slope = 1.0 + delta
    corrected = slope * radar + epsilon
    corrected = np.where(np.isfinite(radar), corrected, np.nan)
    corrected = np.where(corrected < 0, 0.0, corrected)
    return corrected


def compute_mae_rmse(ref: np.ndarray, pred: np.ndarray) -> Tuple[float, float]:
    mask = np.isfinite(ref) & np.isfinite(pred)
    if not mask.any():
        return math.nan, math.nan
    diff = ref[mask] - pred[mask]
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return mae, rmse


def write_station_output(series: StationSeries, corrected: np.ndarray, mode: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"xrain_{series.meta.station_id}_{mode}_corrected.csv"
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "datetime",
            "gauge_mm",
            f"{mode}_raw",
            f"{mode}_corrected",
        ])
        for dt, g, raw, corr in zip(series.datetimes, series.gauge_mm, series.radar_mm, corrected):
            writer.writerow([
                dt,
                f"{g:.3f}",
                f"{raw:.3f}",
                f"{corr:.3f}",
            ])


def save_summary(
    summary_path: Path,
    mode: str,
    station_results: List[Tuple[StationSeries, np.ndarray]],
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "station_id",
            "station_name",
            "prec_no",
            "block_no",
            "count",
            "delta",
            "epsilon",
            f"mae_raw_{mode}",
            f"rmse_raw_{mode}",
            f"mae_corrected_{mode}",
            f"rmse_corrected_{mode}",
        ])

        global_ref: List[float] = []
        global_raw: List[float] = []
        global_corr: List[float] = []

        for series, corrected in station_results:
            ref = np.asarray(series.gauge_mm, dtype=np.float32)
            raw = np.asarray(series.radar_mm, dtype=np.float32)
            mae_raw, rmse_raw = compute_mae_rmse(ref, raw)
            mae_corr, rmse_corr = compute_mae_rmse(ref, corrected)

            writer.writerow([
                series.meta.station_id,
                series.meta.name,
                series.meta.prec_no,
                series.meta.block_no,
                len(series.datetimes),
                f"{series.delta:.6f}" if series.delta is not None else "",
                f"{series.epsilon:.6f}" if series.epsilon is not None else "",
                f"{mae_raw:.4f}" if math.isfinite(mae_raw) else "",
                f"{rmse_raw:.4f}" if math.isfinite(rmse_raw) else "",
                f"{mae_corr:.4f}" if math.isfinite(mae_corr) else "",
                f"{rmse_corr:.4f}" if math.isfinite(rmse_corr) else "",
            ])

            mask = np.isfinite(ref) & np.isfinite(raw) & np.isfinite(corrected)
            global_ref.extend(ref[mask])
            global_raw.extend(raw[mask])
            global_corr.extend(corrected[mask])

        if global_ref:
            global_ref_arr = np.asarray(global_ref, dtype=np.float32)
            global_raw_arr = np.asarray(global_raw, dtype=np.float32)
            global_corr_arr = np.asarray(global_corr, dtype=np.float32)
            mae_raw, rmse_raw = compute_mae_rmse(global_ref_arr, global_raw_arr)
            mae_corr, rmse_corr = compute_mae_rmse(global_ref_arr, global_corr_arr)
            writer.writerow([])
            writer.writerow([
                "GLOBAL",
                "-",
                "-",
                "-",
                len(global_ref_arr),
                "",
                "",
                f"{mae_raw:.4f}",
                f"{rmse_raw:.4f}",
                f"{mae_corr:.4f}",
                f"{rmse_corr:.4f}",
            ])


# ---------------------------------------------------------------------------
# CLI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jma-dir", type=Path, default=Path("JMA/tenmin_all_fixed"))
    parser.add_argument("--radar-dir", type=Path, default=Path("xrain_extracted"))
    parser.add_argument(
        "--radar-pattern",
        default="xrain_prec{prec_no}_block{block_no5}.csv",
        help="Filename pattern for radar CSVs. Use {prec_no}, {block_no}, {block_no5} placeholders.",
    )
    parser.add_argument(
        "--stations-json",
        type=Path,
        default=Path("JMA/legacy_parsed/stations_legacy_normalized_20250914_094552.json"),
        help="Legacy station metadata JSON (used for coordinates).",
    )
    parser.add_argument("--mode", default="rainfall_n1", help="Rainfall column to adjust (e.g., rainfall_n1).")
    parser.add_argument("--min-overlap", type=int, default=10, help="Minimum overlapping timestamps required per station.")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/wradlib_corrected"))
    parser.add_argument("--summary", type=Path, default=Path("analysis/wradlib_adjustment_summary.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("Collecting station data …")
    stations = build_station_series(
        jma_dir=args.jma_dir,
        radar_dir=args.radar_dir,
        radar_pattern=args.radar_pattern,
        mode=args.mode,
        min_overlap=args.min_overlap,
        stations_json=args.stations_json,
    )
    if not stations:
        raise RuntimeError("No stations with sufficient overlap were found.")

    print(f"  Stations eligible: {len(stations)}")

    station_results: List[Tuple[StationSeries, np.ndarray]] = []

    for series in stations:
        gauge = np.asarray(series.gauge_mm, dtype=np.float32)
        radar = np.asarray(series.radar_mm, dtype=np.float32)

        try:
            delta, epsilon = fit_mixed_bias(gauge, radar)
        except ValueError:
            continue

        series.delta = delta
        series.epsilon = epsilon
        corrected = apply_bias(delta, epsilon, radar)
        station_results.append((series, corrected))
        write_station_output(series, corrected, args.mode, args.output_dir)

    if not station_results:
        raise RuntimeError("All stations were filtered out after regression.")

    save_summary(args.summary, args.mode, station_results)

    print(f"Completed bias correction for {len(station_results)} stations.")
    print(f"Summary written to {args.summary}")
    print(f"Corrected station CSVs stored under {args.output_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Full bias-correction pipeline for XRAIN composites using wradlib.

This script performs the following steps end-to-end:

1. Read 1-minute XRAIN composite files (gzipped) from the MLIT distribution
   stored inside ``xrain_data/composite_cx_<REGION>/data_part_*.tar``.
2. Convert the 1-minute rain rate (mm/h) grids to 10-minute accumulated
   rainfall (mm) to match AMeDAS observations.
3. Sample 10-minute composites on a coarse radar grid subset covering the
   selected station locations.
4. Load AMeDAS 10-minute rain-gauge measurements for the same timestamps.
5. Apply wradlib's :class:`~wradlib.adjust.AdjustMixed` to derive additive
   and multiplicative corrections on the coarse grid and interpolate them.
6. Evaluate raw vs. corrected radar rainfall at the gauge locations using
   MAE, RMSE, bias, and Pearson correlation.

Usage example (single 10-minute slot for China region):

```
python3 analysis/run_wradlib_correction.py \
  --region CYUGOKU001 \
  --xrain-root xrain_data/composite_cx_CYUGOKU \
  --jma-dir JMA/tenmin_all_fixed \
  --stations-json JMA/legacy_parsed/stations_legacy_normalized_20250914_094552.json \
  --start "2025-07-12T22:50" \
  --end "2025-07-12T23:00" \
  --cache-dir analysis/xrain_cache \
  --max-stations 20
```

Outputs:

* ``analysis/wradlib_pipeline/results_summary.json`` – overall metrics
* ``analysis/wradlib_pipeline/station_metrics.csv`` – per-station stats
* ``analysis/wradlib_pipeline/time_series.csv`` – per timestamp raw & corrected

Notes
-----
* For performance reasons only a coarse subset of the radar grid is used.
  The down-sampling stride can be controlled via ``--grid-stride`` (default 6).
* XRAIN tar members are extracted lazily into ``cache_dir``; repeated runs re-use
  cached files.
* The script currently assumes that the AMeDAS CSV timestamps denote the end of
  the 10-minute accumulation period.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import warnings
from contextlib import suppress
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:  # optional dependency for coordinate transforms
    from pyproj import Transformer  # type: ignore
except Exception as exc:  # pragma: no cover - runtime optional path
    Transformer = None  # type: ignore
    _PYPROJ_IMPORT_ERROR = exc
else:
    _PYPROJ_IMPORT_ERROR = None

# make sure we can import PyXRAIN and wradlib from the workspace
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
PYXRAIN_DIR = BASE_DIR / "PyXRAIN" / "lib"
ANALYSIS_DIR = Path(__file__).resolve().parent
DOWNLOAD_SCRIPT = ANALYSIS_DIR / "download_xrain_period.py"

_REGION_TO_TARGET = {
    "HOKAIDO001": "HOKAIDO",
    "TOHOKU001": "TOHOKU",
    "KANTO001": "KANTO",
    "CYUGOKU001": "CYUGOKU",
    "KYUSYU001": "KYUSYU",
    "OKINAWA001": "OKINAWA",
}

# Some XRAIN archives use slightly different region identifiers inside the tar
# members (extra zeros). Normalize common cases so member lookup succeeds.
_XRAIN_REGION_NORMALIZATION = {
    "KANTO001": "KANTO00001",
    "KYUSYU001": "KYUSYU0001",
    "TOHOKU001": "TOHOKU0001",
}

if str(PYXRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(PYXRAIN_DIR))

if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from PyXRAIN import composite  # type: ignore  # noqa: E402
import wradlib.adjust as wrl_adjust  # type: ignore  # noqa: E402
import wradlib.ipol as wrl_ipol  # type: ignore  # noqa: E402

from gpv_fallback import NationalCompositeFetcher  # noqa: E402

try:  # optional dependency
    from pysteps.motion.lucaskanade import dense_lucaskanade  # type: ignore
    from pysteps.extrapolation.semilagrangian import extrapolate as pysteps_extrapolate  # type: ignore

    _PYSTEPS_AVAILABLE = True
except Exception:  # pragma: no cover - optional path
    dense_lucaskanade = None  # type: ignore
    pysteps_extrapolate = None  # type: ignore
    _PYSTEPS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Utilities


def parse_iso8601(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:  # pragma: no cover - defensive
        raise argparse.ArgumentTypeError(f"Invalid ISO-8601 datetime: {value!r}") from exc


def daterange(start: datetime, end: datetime, step: timedelta) -> Iterable[datetime]:
    cur = start
    while cur < end:
        yield cur
        cur += step


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def to_float(value: str) -> Optional[float]:
    value = value.strip()
    if not value:
        return None
    if value == "--":
        return 0.0
    if value in {"×", "NaN", "nan", "NaN", "NAN"}:
        return None
    if value == "0":
        return 0.5
    if value in {"0.0", "0.00"}:
        return 0.25
    try:
        return float(value)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Station handling


@dataclass
class Station:
    station_id: str
    name: str
    prec_no: int
    block_no: int
    lat: float
    lon: float
    rainfall: Dict[datetime, float]


def load_stations_metadata(path: Path) -> Dict[Tuple[int, int], Dict[str, object]]:
    raw = load_json(path)
    data = raw.get("data", raw)
    stations: Dict[Tuple[int, int], Dict[str, object]] = {}
    for entry in data:
        prec_no = int(entry["prec_no"])
        block_no = int(entry["block_no"])
        stations[(prec_no, block_no)] = entry
    return stations


def build_station_catalog(
    metadata: Dict[Tuple[int, int], Dict[str, object]],
    jma_dir: Path,
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    max_stations: Optional[int] = None,
) -> List[Station]:
    """Construct station objects for gauges inside the radar domain."""

    bounds_lon_min, bounds_lon_max = lon_bounds
    bounds_lat_min, bounds_lat_max = lat_bounds
    max_count = max_stations if max_stations and max_stations > 0 else None

    stations: List[Station] = []
    for (prec_no, block_no), entry in sorted(metadata.items()):
        lon_value = entry.get("lon")
        lat_value = entry.get("lat")
        if lon_value is None or lat_value is None:
            lon_deg = entry.get("lon_deg")
            lon_min_minutes = entry.get("lon_min")
            lat_deg = entry.get("lat_deg")
            lat_min_minutes = entry.get("lat_min")
            if None not in (lon_deg, lon_min_minutes, lat_deg, lat_min_minutes):
                try:
                    lon_value = float(lon_deg) + float(lon_min_minutes) / 60.0
                    lat_value = float(lat_deg) + float(lat_min_minutes) / 60.0
                except (TypeError, ValueError):
                    lon_value = None
                    lat_value = None
        lon = float(lon_value) if lon_value is not None else math.nan
        lat = float(lat_value) if lat_value is not None else math.nan
        if not (math.isfinite(lon) and math.isfinite(lat)):
            warnings.warn(
                f"Station metadata missing coordinates for prec {prec_no} block {block_no}; skipping.",
                RuntimeWarning,
            )
            continue
        if not (bounds_lon_min <= lon <= bounds_lon_max and bounds_lat_min <= lat <= bounds_lat_max):
            continue

        try:
            prec_no_int = int(entry.get("prec_no", prec_no))
        except (TypeError, ValueError):
            prec_no_int = int(prec_no)
        try:
            block_no_int = int(entry.get("block_no", block_no))
        except (TypeError, ValueError):
            block_no_int = int(block_no)

        prec_no_str = f"{prec_no_int:02d}" if prec_no_int < 100 else str(prec_no_int)
        if block_no_int < 10000:
            block_no_str = f"{block_no_int:04d}"
        else:
            block_no_str = str(block_no_int)

        csv_name = f"10min_prec{prec_no}_block{block_no_str}.csv"
        csv_path = jma_dir / csv_name
        if not csv_path.exists():
            warnings.warn(
                f"AMeDAS rainfall file {csv_name} not found under {jma_dir}; skipping station.",
                RuntimeWarning,
            )
            continue

        rainfall, csv_station_name = load_station_rainfall(csv_path)
        if not rainfall:
            warnings.warn(
                f"No rainfall records loaded from {csv_name}; skipping station.",
                RuntimeWarning,
            )
            continue

        station_name = str(entry.get("name") or csv_station_name or f"{prec_no_str}-{block_no_str}")
        station_id = f"{prec_no_str}-{block_no_str}"

        stations.append(
            Station(
                station_id=station_id,
                name=station_name,
                prec_no=int(prec_no_int),
                block_no=int(block_no_int),
                lat=float(lat),
                lon=float(lon),
                rainfall=rainfall,
            )
        )

    stations.sort(key=lambda st: (st.prec_no, st.block_no))
    if max_count is not None:
        stations = stations[:max_count]
    return stations


def load_station_rainfall(csv_path: Path) -> Tuple[Dict[datetime, float], Optional[str]]:
    """Load the 10-minute rainfall series for the station represented by ``csv_path``."""

    rainfall: Dict[datetime, float] = {}
    station_name: Optional[str] = None

    try:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return rainfall, station_name

            datetime_col = None
            for candidate in ("datetime", "Datetime", "time", "Time"):
                if candidate in reader.fieldnames:
                    datetime_col = candidate
                    break
            if datetime_col is None:
                datetime_col = reader.fieldnames[0]

            rain_col: Optional[str] = None
            for header in reader.fieldnames:
                lowered = header.lower()
                if "降水" in header or "rain" in lowered or "precip" in lowered:
                    rain_col = header
                    break
            if rain_col is None:
                return rainfall, station_name

            for row in reader:
                raw_dt = (row.get(datetime_col) or "").strip()
                if not raw_dt:
                    continue
                try:
                    timestamp = datetime.fromisoformat(raw_dt)
                except ValueError:
                    continue
                value = to_float(row.get(rain_col, ""))
                if value is None:
                    continue
                rainfall[timestamp] = float(value)
                if station_name is None:
                    candidate = (row.get("station_name") or row.get("name") or "").strip()
                    if candidate:
                        station_name = candidate
    except FileNotFoundError:
        return rainfall, station_name

    return rainfall, station_name


# ---------------------------------------------------------------------------
# XRAIN aggregation


class XrainAggregator:
    def __init__(
        self,
        root: Path,
        region_code: str,
        cache_dir: Path,
        stride: int = 6,
        min_minutes: int = 6,
        gpv_fetcher: Optional[NationalCompositeFetcher] = None,
        gpv_gap_minutes: int = 5,
        auto_download: bool = False,
        download_netrc: Optional[Path] = None,
        download_chunk_size: int = 180,
    ) -> None:
        self.root = root
        self.region_code = region_code
        # region name used inside XRAIN tar members (may differ from manifest region)
        self._xrain_region = _XRAIN_REGION_NORMALIZATION.get(self.region_code.upper(), self.region_code)
        self.cache_dir = cache_dir
        self.stride = stride
        self.min_minutes = min_minutes
        self._gpv_fetcher = gpv_fetcher
        self._gpv_gap_minutes = max(5, gpv_gap_minutes)
        self._auto_download = auto_download
        self._download_netrc = download_netrc
        self._download_chunk_size = download_chunk_size
        self._download_cache: Dict[tuple[str, datetime, datetime], bool] = {}

        ensure_directory(cache_dir)

        self._lon_grid: Optional[np.ndarray] = None
        self._lat_grid: Optional[np.ndarray] = None
        self._slice_x: Optional[slice] = None
        self._slice_y: Optional[slice] = None
        self._minute_lookup: Dict[datetime, Path | object] = {}
        self._missing_marker = object()
        self._last_imputed: List[datetime] = []
        self._last_missing: List[datetime] = []
        self._last_gpv: List[datetime] = []
        self._last_sources: Dict[datetime, str] = {}
        self._pysteps_enabled = _PYSTEPS_AVAILABLE
        self._interval_metadata: Dict[datetime, Dict[str, object]] = {}
        self._known_minute_sources: Dict[datetime, str] = {}
        self._forced_gpv_intervals: Dict[datetime, bool] = {}
        self._imputed_cache: Dict[datetime, Tuple[np.ndarray, str]] = {}

    # ---------------- Internal helpers ----------------

    @staticmethod
    def _group_consecutive(minutes: Sequence[datetime]) -> List[List[datetime]]:
        groups: List[List[datetime]] = []
        current: List[datetime] = []
        prev: Optional[datetime] = None
        for minute in minutes:
            if prev is None or minute - prev == timedelta(minutes=1):
                current.append(minute)
            else:
                if current:
                    groups.append(current)
                current = [minute]
            prev = minute
        if current:
            groups.append(current)
        return groups

    @staticmethod
    def _block_end_for_minute(dt: datetime) -> datetime:
        base = dt.replace(second=0, microsecond=0)
        remainder = base.minute % 10
        if remainder == 0:
            return base
        return base + timedelta(minutes=10 - remainder)

    def _register_minute_source(self, minute: datetime, source: str) -> None:
        self._known_minute_sources[minute] = source

    @staticmethod
    def _as_float32(value: np.ndarray | Sequence, copy: bool = False) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        if copy:
            return arr.copy()
        return arr

    def _load_minute_subset(self, minute: datetime) -> Optional[np.ndarray]:
        if self._slice_x is None or self._slice_y is None:
            raise RuntimeError("Radar subset not configured – call set_subset before aggregation.")
        minute_path = self._ensure_minute_file(minute)
        radar = composite(str(minute_path), switch=False)
        field = np.asarray(radar.comp, dtype=np.float32)
        field[field < 0] = np.nan
        rainfall_mm = field / 60.0
        subset = rainfall_mm[self._slice_y, self._slice_x]
        return self._as_float32(subset)

    def _fetch_minute_field(
        self,
        minute: datetime,
        expected_shape: Optional[Tuple[int, int]],
        lon_subset: np.ndarray,
        lat_subset: np.ndarray,
        prefer_source: Optional[str] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[str], Optional[Tuple[int, int]]]:
        cached = self._imputed_cache.get(minute)
        if cached is not None:
            arr, label = cached
            arr = self._as_float32(arr, copy=True)
            if expected_shape is None:
                expected_shape = arr.shape
            elif arr.shape != expected_shape:
                warnings.warn(
                    "Imputed cache shape mismatch for minute "
                    f"{minute.isoformat()} (got {arr.shape}, expected {expected_shape}); discarding cache entry.",
                    RuntimeWarning,
                )
                return None, None, expected_shape
            return arr, label, expected_shape

        source_hint = prefer_source or self._known_minute_sources.get(minute)
        if source_hint == "gpv":
            if self._gpv_fetcher is None:
                return None, None, expected_shape
            try:
                fallback = self._gpv_fetcher.get_minute_field(minute, lon_subset, lat_subset)
            except Exception as exc:
                warnings.warn(
                    "GPV fallback retrieval failed for context minute "
                    f"{minute.isoformat()}: {exc}",
                    RuntimeWarning,
                )
                return None, None, expected_shape
            arr = self._as_float32(fallback)
            if expected_shape is None:
                expected_shape = arr.shape
            elif arr.shape != expected_shape:
                warnings.warn(
                    "GPV subset shape mismatch for minute "
                    f"{minute.isoformat()} (got {arr.shape}, expected {expected_shape}); skipping context.",
                    RuntimeWarning,
                )
                return None, None, expected_shape
            return arr, "gpv", expected_shape

        try:
            subset = self._load_minute_subset(minute)
        except FileNotFoundError:
            return None, None, expected_shape
        except RuntimeError as exc:
            warnings.warn(str(exc), RuntimeWarning)
            return None, None, expected_shape

        if subset is None:
            return None, None, expected_shape

        arr = self._as_float32(subset)
        if expected_shape is None:
            expected_shape = arr.shape
        elif arr.shape != expected_shape:
            warnings.warn(
                "Radar subset shape mismatch for context minute "
                f"{minute.isoformat()} (got {arr.shape}, expected {expected_shape}); skipping context.",
                RuntimeWarning,
            )
            return None, None, expected_shape
        return arr, "xrain", expected_shape

    def _mark_future_interval_for_gpv(self, minute: datetime) -> None:
        end_time = self._block_end_for_minute(minute)
        if not self._forced_gpv_intervals.get(end_time):
            self._forced_gpv_intervals[end_time] = True
            self._clear_imputed_for_interval(end_time)

    def _interval_minutes(self, end_time: datetime) -> List[datetime]:
        """Return the 10 minute stamps contributing to a 10-minute accumulation ending at ``end_time``.

        For example, when ``end_time`` is 10:10, the returned list spans 10:01–10:10 so that the
        accumulation aligns with AMeDAS timestamps that denote the end of the interval.
        """

        return [end_time - timedelta(minutes=delta) for delta in range(9, -1, -1)]

    def _clear_imputed_for_interval(self, end_time: datetime) -> None:
        for minute in self._interval_minutes(end_time):
            self._imputed_cache.pop(minute, None)

    def _store_imputed_minute(self, minute: datetime, arr: np.ndarray, source: str) -> None:
        self._imputed_cache[minute] = (self._as_float32(arr, copy=True), source)
        self._register_minute_source(minute, source)

    def _fill_interval_with_gpv(
        self,
        minutes: Sequence[datetime],
        expected_shape: Optional[Tuple[int, int]],
        lon_subset: np.ndarray,
        lat_subset: np.ndarray,
        fields: Dict[datetime, np.ndarray],
        source_map: Dict[datetime, str],
    ) -> Tuple[Optional[Tuple[int, int]], List[datetime]]:
        gpv_minutes: List[datetime] = []
        if self._gpv_fetcher is None:
            warnings.warn(
                "GPV fallback requested but fetcher is unavailable; returning existing data where present.",
                RuntimeWarning,
            )
            return expected_shape, gpv_minutes

        for minute in minutes:
            arr, label, expected_shape = self._fetch_minute_field(
                minute,
                expected_shape,
                lon_subset,
                lat_subset,
                prefer_source="gpv",
            )
            if arr is None:
                continue
            arr = self._as_float32(arr)
            fields[minute] = arr
            source_map[minute] = "gpv"
            gpv_minutes.append(minute)
            self._register_minute_source(minute, "gpv")

        return expected_shape, gpv_minutes

    def _download_range(self, start: datetime, end: datetime) -> None:
        if not self._auto_download:
            return
        if self._download_netrc is None:
            warnings.warn(
                "Auto-download disabled because no netrc file is available.",
                RuntimeWarning,
            )
            self._auto_download = False
            return
        if not DOWNLOAD_SCRIPT.exists():
            warnings.warn(
                f"Auto-download disabled because script {DOWNLOAD_SCRIPT} is missing.",
                RuntimeWarning,
            )
            self._auto_download = False
            return

        region_key = _REGION_TO_TARGET.get(self.region_code.upper())
        if region_key is None:
            warnings.warn(
                f"Region {self.region_code} not supported for auto-download; disabling.",
                RuntimeWarning,
            )
            self._auto_download = False
            return

        start_floor = start.replace(second=0, microsecond=0)
        end_floor = end.replace(second=0, microsecond=0)
        if end_floor < start_floor:
            end_floor = start_floor

        cache_key = (self.region_code, start_floor, end_floor)
        if self._download_cache.get(cache_key):
            return

        python_exe = sys.executable or shutil.which("python3") or "python3"
        chunk_size = max(1, int(round(self._download_chunk_size)))
        output_root = self.root.parent

        cmd = [
            python_exe,
            str(DOWNLOAD_SCRIPT),
            "--start",
            start_floor.strftime("%Y-%m-%dT%H:%M"),
            "--end",
            end_floor.strftime("%Y-%m-%dT%H:%M"),
            "--targets",
            f"composite_cx/{region_key}",
            "--output-root",
            str(output_root),
            "--chunk-size",
            str(chunk_size),
            "--netrc",
            str(self._download_netrc),
        ]

        try:
            result = subprocess.run(
                cmd,
                check=False,
                text=True,
                capture_output=True,
            )
        except Exception as exc:
            warnings.warn(
                f"Auto-download invocation failed for {start_floor}–{end_floor}: {exc}",
                RuntimeWarning,
            )
            self._download_cache[cache_key] = False
            return

        if result.returncode != 0:
            stderr_trim = (result.stderr or "").strip().splitlines()
            stderr_msg = stderr_trim[-1] if stderr_trim else result.stderr
            warnings.warn(
                f"Auto-download failed for {start_floor}–{end_floor} (exit {result.returncode}): {stderr_msg}",
                RuntimeWarning,
            )
            self._download_cache[cache_key] = False
            return

        stdout_trim = (result.stdout or "").strip()
        if stdout_trim:
            preview = stdout_trim.splitlines()[-1]
            print(f"[auto-download] {preview}")
        self._download_cache[cache_key] = True

    def ensure_grid(self, reference_time: datetime) -> Tuple[np.ndarray, np.ndarray]:
        if self._lon_grid is not None and self._lat_grid is not None:
            return self._lon_grid, self._lat_grid
        minute_path = self._ensure_minute_file(reference_time)
        radar = composite(str(minute_path), switch=False)
        self._lon_grid = np.asarray(radar.center[0], dtype=np.float64)
        self._lat_grid = np.asarray(radar.center[1], dtype=np.float64)
        return self._lon_grid, self._lat_grid

    def set_subset(self, lon_bounds: Tuple[float, float], lat_bounds: Tuple[float, float]) -> None:
        if self._lon_grid is None or self._lat_grid is None:
            raise RuntimeError("Call ensure_grid before set_subset.")
        lon_vals = self._lon_grid[0, :]
        lat_vals = self._lat_grid[:, 0]

        min_lon, max_lon = lon_bounds
        min_lat, max_lat = lat_bounds
        lon_margin = max(0.05, (max_lon - min_lon) * 0.1)
        lat_margin = max(0.05, (max_lat - min_lat) * 0.1)

        left = max(0, int(np.searchsorted(lon_vals, min_lon - lon_margin)))
        right = min(len(lon_vals), int(np.searchsorted(lon_vals, max_lon + lon_margin, side="right")))
        bottom = max(0, int(np.searchsorted(lat_vals, min_lat - lat_margin)))
        top = min(len(lat_vals), int(np.searchsorted(lat_vals, max_lat + lat_margin, side="right")))

        if right <= left or top <= bottom:
            raise RuntimeError("Failed to determine radar subset for requested bounds.")

        self._slice_x = slice(left, right, self.stride)
        self._slice_y = slice(bottom, top, self.stride)

    # ---------------- Public API ----------------

    def aggregate_interval(self, end_time: datetime) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._slice_x is None or self._slice_y is None:
            raise RuntimeError("Radar subset not configured – call set_subset first.")
        if self._lon_grid is None or self._lat_grid is None:
            raise RuntimeError("Radar grids not initialised.")

        minutes = self._interval_minutes(end_time)
        block_start = minutes[0]
        block_end = minutes[-1]

        total: Optional[np.ndarray] = None
        counts: Optional[np.ndarray] = None
        expected_shape: Optional[Tuple[int, int]] = None
        fields: Dict[datetime, np.ndarray] = {}
        source_map: Dict[datetime, str] = {}
        missing_minutes: List[datetime] = []
        imputed_minutes: List[datetime] = []
        gpv_minutes: List[datetime] = []

        self._last_gpv = []
        self._last_sources = {}
        self._last_imputed = []
        self._last_missing = []

        forced_interval = self._forced_gpv_intervals.pop(end_time, False)
        if forced_interval:
            self._clear_imputed_for_interval(end_time)

        lon_subset_full = self._lon_grid[self._slice_y, self._slice_x]
        lat_subset_full = self._lat_grid[self._slice_y, self._slice_x]

        if not forced_interval:
            for minute in minutes:
                cached_entry = self._imputed_cache.get(minute)
                if cached_entry is not None:
                    arr, label = cached_entry
                    arr = self._as_float32(arr, copy=True)
                    if expected_shape is None:
                        expected_shape = arr.shape
                    elif arr.shape != expected_shape:
                        warnings.warn(
                            "Cached imputed field shape mismatch for minute "
                            f"{minute.isoformat()} (got {arr.shape}, expected {expected_shape}); discarding cached value.",
                            RuntimeWarning,
                        )
                        continue
                    fields[minute] = arr
                    source_map[minute] = label
                    self._register_minute_source(minute, label)
                    continue

                arr, label, expected_shape = self._fetch_minute_field(
                    minute,
                    expected_shape,
                    lon_subset_full,
                    lat_subset_full,
                )
                if arr is not None and label is not None:
                    fields[minute] = arr
                    source_map[minute] = label
                    self._register_minute_source(minute, label)
                    continue

                if self._auto_download:
                    with suppress(Exception):
                        self._download_range(block_start, block_end)
                    arr, label, expected_shape = self._fetch_minute_field(
                        minute,
                        expected_shape,
                        lon_subset_full,
                        lat_subset_full,
                    )
                    if arr is not None and label is not None:
                        fields[minute] = arr
                        source_map[minute] = label
                        self._register_minute_source(minute, label)
                        continue

                missing_minutes.append(minute)
        else:
            missing_minutes = list(minutes)

        gap_threshold = self._gpv_gap_minutes
        interval_force_gpv = forced_interval

        if missing_minutes and not interval_force_gpv:
            sequences = self._group_consecutive(sorted(missing_minutes))
            for sequence in sequences:
                gap_minutes = list(sequence)
                spans_prev = False
                spans_next = False

                prev_field: Optional[np.ndarray] = None
                prev_source: Optional[str] = None
                next_field: Optional[np.ndarray] = None
                next_source: Optional[str] = None

                def _fetch_context(start_minute: datetime, step: int) -> Tuple[Optional[np.ndarray], Optional[str], Optional[datetime]]:
                    nonlocal expected_shape, gap_minutes, spans_prev, spans_next
                    cursor = start_minute
                    checked = 0
                    while checked < gap_threshold:
                        existing = fields.get(cursor)
                        existing_source = source_map.get(cursor)
                        if existing is not None:
                            return existing, existing_source, cursor

                        arr, src, new_shape = self._fetch_minute_field(
                            cursor,
                            expected_shape,
                            lon_subset_full,
                            lat_subset_full,
                        )
                        expected_shape = new_shape
                        if arr is not None:
                            arr = self._as_float32(arr)
                            fields.setdefault(cursor, arr)
                            if src:
                                source_map.setdefault(cursor, src)
                                self._register_minute_source(cursor, src)
                            return arr, src, cursor

                        if step < 0:
                            gap_minutes.insert(0, cursor)
                            if cursor < block_start:
                                spans_prev = True
                        else:
                            gap_minutes.append(cursor)
                            if cursor > block_end:
                                spans_next = True

                        checked += 1
                        if len(gap_minutes) >= gap_threshold:
                            break
                        cursor += timedelta(minutes=step)
                    return None, None, None

                prev_field, prev_source, _ = _fetch_context(sequence[0] - timedelta(minutes=1), -1)
                next_field, next_source, _ = _fetch_context(sequence[-1] + timedelta(minutes=1), 1)

                gap_minutes = sorted(set(gap_minutes))
                total_gap = len(gap_minutes)
                if gap_minutes and gap_minutes[0] < block_start:
                    spans_prev = True
                if gap_minutes and gap_minutes[-1] > block_end:
                    spans_next = True

                if total_gap >= gap_threshold:
                    interval_force_gpv = True
                    for minute in gap_minutes:
                        if minute > block_end:
                            self._mark_future_interval_for_gpv(minute)
                    break

                if gap_minutes and gap_minutes[0] == block_start and prev_source == "gpv":
                    interval_force_gpv = True
                    break

                allow_pysteps = (
                    0 < total_gap < gap_threshold
                    and prev_field is not None
                    and next_field is not None
                    and (prev_source or "xrain") not in {"gpv"}
                    and (next_source or "xrain") not in {"gpv"}
                )

                filled = False
                if allow_pysteps:
                    steps = total_gap
                    pysteps_fields = self._pysteps_sequence(prev_field, next_field, steps)
                    if pysteps_fields is None:
                        pysteps_fields = self._linear_fill_sequence(prev_field, next_field, steps)
                    if pysteps_fields is not None and len(pysteps_fields) == steps:
                        filled = True
                        outside_minutes: List[datetime] = []
                        for minute, interpolated in zip(gap_minutes, pysteps_fields):
                            arr = self._as_float32(interpolated)
                            if expected_shape is None:
                                expected_shape = arr.shape
                            elif arr.shape != expected_shape:
                                filled = False
                                break
                            if minute in minutes:
                                fields[minute] = arr
                                source_map[minute] = "pysteps"
                                imputed_minutes.append(minute)
                                self._register_minute_source(minute, "pysteps")
                            else:
                                self._store_imputed_minute(minute, arr, "pysteps")
                                outside_minutes.append(minute)
                        if not filled:
                            for minute in gap_minutes:
                                if minute in minutes and source_map.get(minute) == "pysteps":
                                    fields.pop(minute, None)
                                    source_map.pop(minute, None)
                            imputed_minutes = [m for m in imputed_minutes if m in fields]
                            for minute in outside_minutes:
                                self._imputed_cache.pop(minute, None)
                                self._known_minute_sources.pop(minute, None)
                        else:
                            continue

                if filled:
                    continue

                gpv_used = False
                if self._gpv_fetcher is not None:
                    for minute in sequence:
                        arr, _, expected_shape = self._fetch_minute_field(
                            minute,
                            expected_shape,
                            lon_subset_full,
                            lat_subset_full,
                            prefer_source="gpv",
                        )
                        if arr is None:
                            continue
                        arr = self._as_float32(arr)
                        fields[minute] = arr
                        source_map[minute] = "gpv"
                        gpv_minutes.append(minute)
                        self._register_minute_source(minute, "gpv")
                        gpv_used = True
                if gpv_used:
                    continue

                for minute in sequence:
                    fallback_field = None
                    label = "missing"
                    if prev_field is not None:
                        fallback_field = self._as_float32(prev_field, copy=True)
                        label = "carry_forward"
                    elif next_field is not None:
                        fallback_field = self._as_float32(next_field, copy=True)
                        label = "carry_backward"
                    if fallback_field is None:
                        continue
                    if expected_shape is None:
                        expected_shape = fallback_field.shape
                    elif fallback_field.shape != expected_shape:
                        continue
                    fields[minute] = fallback_field
                    source_map[minute] = label
                    imputed_minutes.append(minute)
                    self._register_minute_source(minute, label)

        if interval_force_gpv:
            self._clear_imputed_for_interval(end_time)
            fields.clear()
            source_map.clear()
            expected_shape, interval_gpv = self._fill_interval_with_gpv(
                minutes,
                expected_shape,
                lon_subset_full,
                lat_subset_full,
                fields,
                source_map,
            )
            gpv_minutes = interval_gpv

        missing_minutes = [minute for minute in minutes if minute not in fields]
        still_missing = sorted(missing_minutes)
        imputed_minutes = sorted(set(imputed_minutes))
        gpv_minutes = sorted(set(gpv_minutes))

        self._last_imputed = imputed_minutes
        self._last_missing = still_missing
        self._last_gpv = gpv_minutes
        for minute in minutes:
            source_map.setdefault(minute, "missing")
        self._last_sources = {minute: source_map[minute] for minute in minutes}

        if still_missing:
            warnings.warn(
                "Missing minute composites for interval ending "
                f"{end_time.isoformat()}: {len(still_missing)} minutes could not be recovered",
                RuntimeWarning,
            )
        if imputed_minutes:
            warnings.warn(
                "Filled missing minute composites for interval ending "
                f"{end_time.isoformat()}: {len(imputed_minutes)} minutes interpolated",
                RuntimeWarning,
            )
        if self._last_gpv:
            warnings.warn(
                "Substituted missing minute composites for interval ending "
                f"{end_time.isoformat()}: {len(self._last_gpv)} minutes sourced from GPV",
                RuntimeWarning,
            )

        if not fields:
            warnings.warn(
                "No minute composites available for interval ending "
                f"{end_time.isoformat()}; returning NaNs.",
                RuntimeWarning,
            )
            total = np.full(lon_subset_full.shape, np.nan, dtype=np.float32)
            self._interval_metadata[end_time] = {
                "minute_sources": {minute: "missing" for minute in minutes},
                "gpv_interval": interval_force_gpv,
            }
            for minute in minutes:
                self._register_minute_source(minute, "missing")
            return total, lon_subset_full, lat_subset_full

        for minute in minutes:
            subset = fields.get(minute)
            if subset is None:
                continue
            if total is None:
                total = np.zeros_like(subset, dtype=np.float32)
                counts = np.zeros_like(subset, dtype=np.int16)
            mask = np.isfinite(subset)
            total[mask] += subset[mask]
            counts[mask] += 1

        if total is None or counts is None:
            raise RuntimeError("No valid minute composites after interpolation.")

        total = np.where(counts >= self.min_minutes, total, np.nan)
        lon_subset = lon_subset_full
        lat_subset = lat_subset_full

        minute_sources_snapshot = {minute: source_map.get(minute, "missing") for minute in minutes}
        self._interval_metadata[end_time] = {
            "minute_sources": minute_sources_snapshot,
            "gpv_interval": interval_force_gpv,
        }
        for minute, label in minute_sources_snapshot.items():
            self._register_minute_source(minute, label)

        return total, lon_subset, lat_subset

    def subset_grids(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._slice_x is None or self._slice_y is None:
            raise RuntimeError("Radar subset not configured – call set_subset first.")
        if self._lon_grid is None or self._lat_grid is None:
            raise RuntimeError("Radar grids not initialised.")
        return (
            self._lon_grid[self._slice_y, self._slice_x],
            self._lat_grid[self._slice_y, self._slice_x],
        )

    def _pysteps_midpoint(self, prev_field: np.ndarray, next_field: np.ndarray) -> Optional[np.ndarray]:
        sequence = self._pysteps_sequence(prev_field, next_field, 1)
        if sequence:
            return sequence[0]
        return None

    def _pysteps_sequence(
        self,
        prev_field: np.ndarray,
        next_field: np.ndarray,
        steps: int,
    ) -> Optional[List[np.ndarray]]:
        if steps <= 0:
            return []
        if not self._pysteps_enabled or dense_lucaskanade is None or pysteps_extrapolate is None:
            return None

        mask_prev = np.isfinite(prev_field)
        mask_next = np.isfinite(next_field)
        valid_mask = mask_prev | mask_next

        prev_clean = np.nan_to_num(prev_field, nan=0.0)
        next_clean = np.nan_to_num(next_field, nan=0.0)
        stack = np.stack([prev_clean, next_clean]).astype(np.float32)

        if np.count_nonzero(stack) == 0:
            return None

        try:
            velocity = dense_lucaskanade(stack)
        except Exception as exc:  # pragma: no cover - depends on pySTEPS internals
            warnings.warn(f"pySTEPS motion estimation failed: {exc}", RuntimeWarning)
            return None

        if velocity is None or not np.all(np.isfinite(velocity)):
            return None

        velocity = velocity / float(steps + 1)
        lead_steps = list(range(1, steps + 1))

        try:
            forecast = pysteps_extrapolate(
                stack[0],
                velocity,
                lead_steps,
                allow_nonfinite_values=True,
                use_multiprocessing=False,
            )
        except TypeError:  # allow_nonfinite_values may not exist in older versions
            try:
                forecast = pysteps_extrapolate(stack[0], velocity, lead_steps)
            except Exception as exc:  # pragma: no cover - defensive
                warnings.warn(f"pySTEPS extrapolation failed: {exc}", RuntimeWarning)
                return None
        except Exception as exc:  # pragma: no cover - defensive
            warnings.warn(f"pySTEPS extrapolation failed: {exc}", RuntimeWarning)
            return None

        forecasts = np.asarray(forecast, dtype=np.float32)
        if forecasts.ndim == 2:  # single step may drop leading dimension
            forecasts = forecasts[np.newaxis, ...]
        if forecasts.shape[0] < steps:
            return None

        prev_sum = np.nansum(prev_field)
        next_sum = np.nansum(next_field)

        results: List[np.ndarray] = []
        for idx in range(steps):
            arr = np.asarray(forecasts[idx], dtype=np.float32)
            if arr.shape != prev_field.shape:
                return None
            arr = arr.copy()
            arr[~valid_mask] = np.nan
            arr[arr < 0] = 0.0

            weight = (idx + 1) / (steps + 1)
            target_sum = (1.0 - weight) * prev_sum + weight * next_sum
            arr_sum = np.nansum(arr)
            if (
                np.isfinite(target_sum)
                and target_sum > 0
                and np.isfinite(arr_sum)
                and arr_sum > 0
            ):
                arr *= float(target_sum / arr_sum)

            results.append(arr)

        return results

    def _linear_fill_sequence(
        self,
        prev_field: np.ndarray,
        next_field: np.ndarray,
        steps: int,
    ) -> Optional[List[np.ndarray]]:
        if steps <= 0:
            return []

        prev_arr = np.asarray(prev_field, dtype=np.float32)
        next_arr = np.asarray(next_field, dtype=np.float32)
        valid_mask = np.isfinite(prev_arr) | np.isfinite(next_arr)

        results: List[np.ndarray] = []
        for idx in range(1, steps + 1):
            alpha = idx / float(steps + 1)
            with np.errstate(invalid="ignore"):
                interp = (1.0 - alpha) * prev_arr + alpha * next_arr
            interp = np.asarray(interp, dtype=np.float32)
            interp[~valid_mask] = np.nan
            interp[interp < 0] = 0.0
            results.append(interp)

        return results

    @property
    def last_imputed_minutes(self) -> List[datetime]:
        return list(self._last_imputed)

    @property
    def last_missing_minutes(self) -> List[datetime]:
        return list(self._last_missing)

    @property
    def last_gpv_minutes(self) -> List[datetime]:
        return list(self._last_gpv)

    @property
    def last_minute_sources(self) -> Dict[datetime, str]:
        return dict(self._last_sources)

    # ---------------- Extraction ----------------

    def _ensure_minute_file(self, dt: datetime) -> Path:
        """Retrieve a minute composite file path from the cache.
        
        Unlike the original implementation, this version does NOT fall back to
        extracting from tar archives. All composites must be pre-extracted into
        the cache directory (e.g. using ``analysis/rebuild_xrain_cache.py``).
        """
        cached = self._minute_lookup.get(dt)
        if cached is self._missing_marker:
            raise FileNotFoundError(f"Minute composite cached as missing: {dt.isoformat()}")
        if isinstance(cached, Path) and cached.exists():
            return cached

        # Look up using the normalized XRAIN region name
        rel_path = Path("XRAIN") / "composite_cx" / self._xrain_region / f"{dt:%Y/%m/%d/%H}" / self._minute_filename(dt)
        cache_target = self.cache_dir / rel_path
        if cache_target.exists():
            self._minute_lookup[dt] = cache_target
            return cache_target

        # Not found in cache; mark as missing and raise
        self._minute_lookup[dt] = self._missing_marker
        raise FileNotFoundError(
            f"Minute composite not found in cache: {rel_path}. "
            "Run analysis/rebuild_xrain_cache.py to populate the cache."
        )

    def _minute_filename(self, dt: datetime) -> str:
        return f"{self._xrain_region}-{dt:%Y%m%d-%H%M}-G000-EL000000.gz"

    def _build_cache_index(self) -> None:
        """Pre-scan cache directory and build minute_lookup index for fast access."""
        cache_base = self.cache_dir / "XRAIN" / "composite_cx" / self._xrain_region
        if not cache_base.exists():
            return
        
        # Scan all .gz files in cache
        gz_files = cache_base.glob("*/*/*/*/*.gz")
        count = 0
        for gz_path in gz_files:
            try:
                # Parse filename: REGION-YYYYMMDD-HHMM-G000-EL000000.gz
                filename = gz_path.name
                if not filename.startswith(self._xrain_region):
                    continue
                parts = filename.split("-")
                if len(parts) < 3:
                    continue
                date_str = parts[1]  # YYYYMMDD
                time_str = parts[2]  # HHMM
                dt = datetime.strptime(f"{date_str}{time_str}", "%Y%m%d%H%M")
                self._minute_lookup[dt] = gz_path
                count += 1
            except (ValueError, IndexError):
                continue
        
        # Optional logging if logger is available
        if count > 0:
            import logging
            logger = logging.getLogger(__name__)
            logger.debug(f"[{self.region_code}] Indexed {count} cached minute composites")


# ---------------------------------------------------------------------------
# Metrics


def compute_metrics(obs: np.ndarray, est: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(obs) & np.isfinite(est)
    if not np.any(mask):
        return {"mae": math.nan, "rmse": math.nan, "bias": math.nan, "corr": math.nan}
    diff = est[mask] - obs[mask]
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    bias = float(np.mean(diff))
    if np.sum(mask) >= 2:
        corr = float(np.corrcoef(obs[mask], est[mask])[0, 1])
    else:
        corr = math.nan
    return {"mae": mae, "rmse": rmse, "bias": bias, "corr": corr}


# ---------------------------------------------------------------------------
# Main routine


def main() -> None:
    parser = argparse.ArgumentParser(description="Bias-correct XRAIN composites using wradlib")
    parser.add_argument("--region", required=True, help="XRAIN region code (e.g. CYUGOKU001)")
    parser.add_argument("--xrain-root", type=Path, required=True, help="Directory containing data_part_*.tar")
    parser.add_argument("--jma-dir", type=Path, required=True, help="Directory with 10-minute AMeDAS CSV files")
    parser.add_argument("--stations-json", type=Path, required=True, help="Station metadata JSON path")
    parser.add_argument("--start", type=parse_iso8601, required=True, help="Start timestamp (inclusive)")
    parser.add_argument("--end", type=parse_iso8601, required=True, help="End timestamp (exclusive)")
    parser.add_argument("--cache-dir", type=Path, default=Path("analysis/xrain_cache"), help="Cache directory for extracted composites")
    parser.add_argument("--grid-stride", type=int, default=6, help="Stride used to downsample radar grid")
    parser.add_argument("--min-minutes", type=int, default=6, help="Minimum valid minutes required per 10-minute accumulation")
    parser.add_argument("--mingages", type=int, default=3, help="Minimum number of gauges required for adjustment")
    parser.add_argument("--nnear", type=int, default=6, help="Number of neighbouring radar cells per gauge")
    parser.add_argument("--raw-stat", choices=["mean", "median", "best"], default="median", help="Statistic used to summarise radar neighbours at each gauge")
    parser.add_argument("--ked-nnear", type=int, default=12, help="Number of neighbouring gauges used in External Drift Kriging")
    parser.add_argument("--ked-cov", default="1.0 Exp(10000.)", help="Covariogram model string for External Drift Kriging")
    parser.add_argument("--min-raw", type=float, default=0.0, help="Minimum absolute radar value to consider reliable for coefficient estimation (0.0 = use all data)")
    parser.add_argument("--max-stations", type=int, default=0, help="Maximum number of stations to process (0 means no limit)")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/wradlib_pipeline"))
    parser.add_argument("--gpv-cache-dir", type=Path, default=Path("analysis/gpv_cache"), help="Cache directory for national composite GPV data")
    parser.add_argument("--gpv-disable", action="store_true", help="Disable national composite GPV fallback even for long outages")
    parser.add_argument("--gpv-keep-tar", action="store_true", help="Keep downloaded GPV tar archives instead of deleting them after extraction")
    parser.add_argument("--wgrib2-path", default="", help="Explicit path to the wgrib2 executable used for GPV conversion")
    parser.add_argument("--xrain-download-chunk", type=int, default=180, help="Maximum number of composites to bundle when auto-downloading XRAIN data")
    parser.add_argument("--xrain-netrc", type=Path, default=Path("analysis/.netrc"), help="Path to netrc file containing DIAS credentials for auto-download")
    parser.add_argument(
        "--xrain-no-auto-download",
        dest="xrain_auto_download",
        action="store_false",
        help="Disable automatic download of missing XRAIN composites during processing",
    )
    parser.set_defaults(xrain_auto_download=True)

    args = parser.parse_args()

    if args.xrain_download_chunk <= 0:
        warnings.warn(
            f"Invalid --xrain-download-chunk value {args.xrain_download_chunk}; falling back to 120",
            RuntimeWarning,
        )
        args.xrain_download_chunk = 120

    if args.xrain_auto_download:
        netrc_path = args.xrain_netrc
        if netrc_path and not netrc_path.exists():
            warnings.warn(
                f"XRAIN netrc file not found at {netrc_path}; disabling auto-download.",
                RuntimeWarning,
            )
            args.xrain_auto_download = False
            args.xrain_netrc = None

    ensure_directory(args.output_dir)
    coefficients_dir = args.output_dir / "coefficients"
    ensure_directory(coefficients_dir)

    gpv_fetcher: Optional[NationalCompositeFetcher] = None
    if not args.gpv_disable:
        try:
            wgrib2_path = args.wgrib2_path or None
            gpv_fetcher = NationalCompositeFetcher(args.gpv_cache_dir, keep_tar=args.gpv_keep_tar, wgrib2_path=wgrib2_path)
        except Exception as exc:
            warnings.warn(
                f"GPV fallback disabled because the fetcher could not be initialised: {exc}",
                RuntimeWarning,
            )
            gpv_fetcher = None

    aggregator = XrainAggregator(
        root=args.xrain_root,
        region_code=args.region,
        cache_dir=args.cache_dir,
        stride=args.grid_stride,
        min_minutes=args.min_minutes,
        gpv_fetcher=gpv_fetcher,
        auto_download=args.xrain_auto_download,
        download_netrc=args.xrain_netrc,
        download_chunk_size=args.xrain_download_chunk,
    )

    # ensure grid using the start time as reference
    lon_grid, lat_grid = aggregator.ensure_grid(args.start)

    lon_bounds = (float(np.min(lon_grid)), float(np.max(lon_grid)))
    lat_bounds = (float(np.min(lat_grid)), float(np.max(lat_grid)))

    metadata = load_stations_metadata(args.stations_json)
    stations = build_station_catalog(
        metadata,
        args.jma_dir,
        lon_bounds,
        lat_bounds,
        max_stations=args.max_stations or None,
    )

    if not stations:
        raise RuntimeError("No stations found inside radar domain")

    # determine subset bounds from station extents
    lon_min = min(s.lon for s in stations)
    lon_max = max(s.lon for s in stations)
    lat_min = min(s.lat for s in stations)
    lat_max = max(s.lat for s in stations)
    aggregator.set_subset((lon_min, lon_max), (lat_min, lat_max))

    # regenerate subset lon/lat for coordinate conversion purposes
    lon_subset, lat_subset = aggregator.subset_grids()

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    grid_x, grid_y = transformer.transform(lon_subset, lat_subset)
    raw_coords = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    station_lons = np.array([s.lon for s in stations], dtype=np.float64)
    station_lats = np.array([s.lat for s in stations], dtype=np.float64)
    obs_x, obs_y = transformer.transform(station_lons, station_lats)
    obs_coords = np.column_stack([obs_x, obs_y])

    raw_sampler = wrl_adjust.RawAtObs(
        obs_coords,
        raw_coords,
        nnear=args.nnear,
        stat=args.raw_stat,
    )

    min_raw_threshold = float(args.min_raw)

    # prepare collections for evaluation
    obs_for_raw: List[float] = []
    raw_values_all: List[float] = []
    obs_for_corr: List[float] = []
    corr_values_all: List[float] = []

    station_records: Dict[str, List[Tuple[datetime, float, float, float]]] = defaultdict(list)

    time_series_rows: List[List[str]] = []

    for end_time in daterange(args.start, args.end, timedelta(minutes=10)):
        accum, lon_subset, lat_subset = aggregator.aggregate_interval(end_time)
        grid_shape = accum.shape
        raw_flat = accum.ravel()

        obs_values = np.array(
            [station.rainfall.get(end_time, math.nan) for station in stations],
            dtype=np.float32,
        )

        raw_at_obs = np.asarray(raw_sampler(raw_flat), dtype=np.float32)
        corrected_flat = raw_flat.astype(np.float32, copy=True)
        corrected_at_obs = raw_at_obs.copy()

        mask_valid = np.isfinite(obs_values) & np.isfinite(raw_at_obs)
        ix_valid = np.nonzero(mask_valid)[0]
        additive_field = np.zeros(grid_shape, dtype=np.float32)
        multiplicative_field = np.ones(grid_shape, dtype=np.float32)
        epsilon = np.array([], dtype=np.float32)
        delta = np.array([], dtype=np.float32)

        ix_used = ix_valid.astype(np.int32)

        if ix_valid.size >= args.mingages:
            raw_valid = raw_at_obs[ix_valid]
            obs_valid = obs_values[ix_valid]
            safe_mask = np.isfinite(raw_valid) & (np.abs(raw_valid) >= min_raw_threshold)
            if np.count_nonzero(safe_mask) < args.mingages:
                safe_mask = np.isfinite(raw_valid)
            safe_ix = ix_valid[safe_mask]
            if safe_ix.size >= args.mingages:
                raw_safe = raw_at_obs[safe_ix]
                obs_safe = obs_values[safe_ix]
                epsilon = (obs_safe - raw_safe) / (raw_safe**2 + 1.0)
                delta = ((obs_safe - epsilon) / raw_safe) - 1.0

                src_drift = raw_safe.astype(np.float64, copy=False)
                trg_drift = raw_flat.astype(np.float64, copy=True)

                finite_mask = (
                    np.isfinite(epsilon)
                    & np.isfinite(delta)
                    & np.isfinite(src_drift)
                )
                if np.count_nonzero(finite_mask) < args.mingages:
                    finite_mask = np.isfinite(epsilon) & np.isfinite(delta)
                if np.count_nonzero(finite_mask) < args.mingages:
                    safe_ix = np.array([], dtype=np.int32)
                else:
                    epsilon = epsilon[finite_mask]
                    delta = delta[finite_mask]
                    src_drift = np.asarray(src_drift[finite_mask], dtype=np.float64)
                    safe_ix = safe_ix[finite_mask]

                src_nan = ~np.isfinite(src_drift)
                if np.any(src_nan):
                    fill_val = float(np.nanmean(src_drift)) if np.isfinite(np.nanmean(src_drift)) else 0.0
                    src_drift = np.asarray(src_drift, dtype=np.float64)
                    src_drift[src_nan] = fill_val

                trg_nan = ~np.isfinite(trg_drift)
                if np.any(trg_nan):
                    fill_val = float(np.nanmean(trg_drift)) if np.isfinite(np.nanmean(trg_drift)) else 0.0
                    trg_drift[trg_nan] = fill_val

                try:
                    if safe_ix.size < args.mingages:
                        raise RuntimeError("Not enough finite gauge pairs after filtering")
                    epsilon = epsilon.astype(np.float32, copy=False)
                    delta = delta.astype(np.float32, copy=False)
                    ked = wrl_ipol.ExternalDriftKriging(
                        obs_coords[safe_ix],
                        raw_coords,
                        cov=args.ked_cov,
                        nnearest=args.ked_nnear,
                        src_drift=src_drift,
                        trg_drift=trg_drift,
                    )
                    coeff_pairs = np.column_stack([
                        epsilon.astype(np.float64, copy=False),
                        delta.astype(np.float64, copy=False),
                    ])
                    interpolated = ked(coeff_pairs, src_drift=src_drift, trg_drift=trg_drift)
                    ip_epsilon = interpolated[:, 0].astype(np.float32, copy=False)
                    ip_delta = interpolated[:, 1].astype(np.float32, copy=False)
                    additive_field = ip_epsilon.reshape(grid_shape)
                    multiplicative_field = (1.0 + ip_delta.reshape(grid_shape)).astype(np.float32)

                    corrected_flat = np.full(raw_flat.shape, np.nan, dtype=np.float32)
                    valid_raw_mask = np.isfinite(raw_flat)
                    corrected_flat[valid_raw_mask] = (
                        multiplicative_field.ravel()[valid_raw_mask] * raw_flat[valid_raw_mask]
                        + additive_field.ravel()[valid_raw_mask]
                    )
                    corrected_at_obs = np.asarray(raw_sampler(corrected_flat), dtype=np.float32)
                    ix_used = safe_ix.astype(np.int32)
                except Exception as exc:  # pragma: no cover - defensive
                    warnings.warn(
                        f"KED adjustment failed for interval ending {end_time.isoformat()}: {exc}",
                        RuntimeWarning,
                    )
                    corrected_flat = raw_flat.astype(np.float32, copy=True)
                    corrected_at_obs = raw_at_obs.copy()
                    additive_field = np.zeros(grid_shape, dtype=np.float32)
                    multiplicative_field = np.ones(grid_shape, dtype=np.float32)
                    epsilon = np.array([], dtype=np.float32)
                    delta = np.array([], dtype=np.float32)
                    ix_used = ix_valid.astype(np.int32)

        for station, obs, raw_val, cor_val in zip(stations, obs_values, raw_at_obs, corrected_at_obs):
            station_records[station.station_id].append((end_time, float(obs), float(raw_val), float(cor_val)))

        mask_raw = np.isfinite(obs_values) & np.isfinite(raw_at_obs)
        obs_for_raw.extend(obs_values[mask_raw].tolist())
        raw_values_all.extend(raw_at_obs[mask_raw].tolist())

        mask_corr = np.isfinite(obs_values) & np.isfinite(corrected_at_obs)
        obs_for_corr.extend(obs_values[mask_corr].tolist())
        corr_values_all.extend(corrected_at_obs[mask_corr].tolist())

        for station, obs, raw_val, cor_val in zip(stations, obs_values, raw_at_obs, corrected_at_obs):
            time_series_rows.append([
                end_time.isoformat(),
                station.station_id,
                station.name,
                f"{obs:.3f}" if np.isfinite(obs) else "",
                f"{raw_val:.3f}" if np.isfinite(raw_val) else "",
                f"{cor_val:.3f}" if np.isfinite(cor_val) else "",
            ])

        coeff_timestamp = end_time.isoformat().replace(":", "-")
        coeff_path = coefficients_dir / f"coeff_{coeff_timestamp}.npz"
        imputed_minutes = np.array(
            [dt.isoformat() for dt in aggregator.last_imputed_minutes], dtype="U32"
        )
        missing_minutes = np.array(
            [dt.isoformat() for dt in aggregator.last_missing_minutes], dtype="U32"
        )
        gpv_minutes = np.array(
            [dt.isoformat() for dt in aggregator.last_gpv_minutes], dtype="U32"
        )
        source_map = aggregator.last_minute_sources
        source_entries = np.array(
            [f"{dt.isoformat()}::{source_map[dt]}" for dt in sorted(source_map)],
            dtype="U48",
        )
        np.savez_compressed(
            coeff_path,
            multiplicative=multiplicative_field.astype(np.float32),
            additive=additive_field.astype(np.float32),
            epsilon=epsilon.astype(np.float32, copy=False),
            delta=delta.astype(np.float32, copy=False),
            ix=ix_used,
            obs_values=obs_values,
            raw_at_obs=raw_at_obs,
            ked_nnear=np.int32(args.ked_nnear),
            ked_cov=np.array(args.ked_cov),
            raw_stat=np.array(args.raw_stat),
            min_raw_threshold=np.float32(min_raw_threshold),
            imputed_minutes=imputed_minutes,
            missing_minutes=missing_minutes,
            gpv_minutes=gpv_minutes,
            minute_sources=source_entries,
        )

    raw_array = np.asarray(raw_values_all, dtype=np.float64)
    obs_raw_array = np.asarray(obs_for_raw, dtype=np.float64)
    corr_array = np.asarray(corr_values_all, dtype=np.float64)
    obs_corr_array = np.asarray(obs_for_corr, dtype=np.float64)

    global_raw_metrics = compute_metrics(obs_raw_array, raw_array)
    global_corr_metrics = compute_metrics(obs_corr_array, corr_array)

    summary = {
        "params": {
            "region": args.region,
            "start": args.start.isoformat(),
            "end": args.end.isoformat(),
            "grid_stride": args.grid_stride,
            "min_minutes": args.min_minutes,
            "mingages": args.mingages,
            "nnear": args.nnear,
            "raw_stat": args.raw_stat,
            "ked_nnear": args.ked_nnear,
            "ked_cov": args.ked_cov,
            "min_raw": min_raw_threshold,
            "stations": [s.station_id for s in stations],
        },
        "raw_metrics": global_raw_metrics,
        "corrected_metrics": global_corr_metrics,
    }

    summary_path = args.output_dir / "results_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # station-level metrics
    station_csv = args.output_dir / "station_metrics.csv"
    with station_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "station_id",
            "station_name",
            "samples",
            "mae_raw",
            "rmse_raw",
            "bias_raw",
            "corr_raw",
            "mae_corrected",
            "rmse_corrected",
            "bias_corrected",
            "corr_corrected",
        ])
        for station in stations:
            records = station_records[station.station_id]
            if not records:
                continue
            obs_vals = np.array([r[1] for r in records], dtype=np.float64)
            raw_vals = np.array([r[2] for r in records], dtype=np.float64)
            corr_vals = np.array([r[3] for r in records], dtype=np.float64)
            raw_metrics = compute_metrics(obs_vals, raw_vals)
            corr_metrics = compute_metrics(obs_vals, corr_vals)
            valid_count = int(np.sum(np.isfinite(obs_vals)))
            writer.writerow([
                station.station_id,
                station.name,
                valid_count,
                f"{raw_metrics['mae']:.4f}" if math.isfinite(raw_metrics['mae']) else "",
                f"{raw_metrics['rmse']:.4f}" if math.isfinite(raw_metrics['rmse']) else "",
                f"{raw_metrics['bias']:.4f}" if math.isfinite(raw_metrics['bias']) else "",
                f"{raw_metrics['corr']:.4f}" if math.isfinite(raw_metrics['corr']) else "",
                f"{corr_metrics['mae']:.4f}" if math.isfinite(corr_metrics['mae']) else "",
                f"{corr_metrics['rmse']:.4f}" if math.isfinite(corr_metrics['rmse']) else "",
                f"{corr_metrics['bias']:.4f}" if math.isfinite(corr_metrics['bias']) else "",
                f"{corr_metrics['corr']:.4f}" if math.isfinite(corr_metrics['corr']) else "",
            ])

    # time series export
    ts_csv = args.output_dir / "time_series.csv"
    with ts_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["datetime", "station_id", "station_name", "obs_mm", "raw_mm", "corrected_mm"])
        writer.writerows(time_series_rows)

    print("Pipeline completed.")
    print(f"Summary metrics saved to {summary_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate minute-level camera rainfall using wradlib-corrected XRAIN composites.

This script stitches together the wradlib bias-correction pipeline from
``analysis/run_wradlib_correction.py`` with the camera sampling utilities under
``xrain/``. For every requested region/day chunk it:

* loads the corresponding 1-minute XRAIN composites (with the same
  pySTEPS/GPV-based gap-filling used in the original pipeline),
* derives 10-minute accumulations and wradlib additive/multiplicative
  correction fields from AMeDAS gauges, and
* applies those coefficients back to every 1-minute field (after converting the
  native ``mm/h`` intensities to ``mm/10min``) before writing per-camera time
  series (nine sampling points per camera) in ``mm/h``.

Parallel execution is supported by splitting work per ``region × day`` chunk.
Each worker reuses the original downloader/cache layout, so running inside a
shared filesystem is safe.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import time as time_module
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

try:  # optional dependency
    import pandas as pd
except Exception as exc:  # pragma: no cover - pandas is optional but recommended
    pd = None  # type: ignore

try:  # optional GPU acceleration
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False

# Reuse utilities and data structures from the existing wradlib pipeline.
from analysis.run_wradlib_correction import (
    Station,
    XrainAggregator,
    build_station_catalog,
    daterange,
    ensure_directory,
    load_stations_metadata,
    parse_iso8601,
)

from gpv_fallback import NationalCompositeFetcher

import wradlib.adjust as wrl_adjust
import wradlib.ipol as wrl_ipol

from xrain.fov_sampling import FOVSamplePoint, compute_trapezoid_sampling_points

# ``Transformer`` is optionally provided by run_wradlib_correction; re-import the
# resolved symbol so the same optional dependency policy applies here.
from analysis.run_wradlib_correction import Transformer, _PYPROJ_IMPORT_ERROR


if Transformer is None:  # pragma: no cover - surfaced at runtime only
    raise RuntimeError(
        "pyproj.Transformer is unavailable. Ensure pyproj is installed inside the runtime environment."
    ) from _PYPROJ_IMPORT_ERROR


LOGGER = logging.getLogger("camera_wradlib")

CAMERA_THRESHOLD_MM = 0.1

# ===== Guard settings to stabilize bias correction =====
# These are conservative, widely used operational-style guards.
# Note: Units
#  - additive/epsilon: mm per 10 minutes
#  - multiplicative: unitless (applied to mm/10min)
#  - outputs are finally converted to mm/h (×6)
GUARD_MIN_RAW_MM10 = 0.1           # below this raw (mm/10min), snap coeffs toward (delta=1, epsilon=0)
GUARD_MUL_MIN = 0.2                # multiplicative lower bound (i.e., (1+delta) >= 0.2)
GUARD_MUL_MAX = 5.0                # multiplicative upper bound (i.e., (1+delta) <= 5.0)
GUARD_ADD_ABSMAX_MM10 = 2.0        # |epsilon| <= 2.0 mm/10min
GUARD_OUTPUT_MAX_MMH = 160.0       # final corrected mm/h upper cap (JMA 1-hour max ~153mm)


def parse_hhmm(value: str) -> time:
    """Parse a HH:MM string into a :class:`datetime.time` object."""

    try:
        parsed = datetime.strptime(value, "%H:%M")
    except ValueError as exc:  # pragma: no cover - defensive parsing exception
        raise argparse.ArgumentTypeError(f"Invalid HH:MM time value: {value!r}") from exc
    return parsed.time()


# ---------------------------------------------------------------------------
# Data structures for camera handling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SamplePointDef:
    camera_id: str
    location: str
    point_id: str
    row: str
    column: str
    lat: float
    lon: float
    distance_km: float
    bearing_deg: float


@dataclass
class CameraDef:
    camera_id: str
    location: str
    camera_lat: float
    camera_lon: float
    xrain_regions: List[str] = field(default_factory=list)  # XRAIN region codes
    points: List[SamplePointDef] = field(default_factory=list)

    def extend(self, new_points: Iterable[SamplePointDef]) -> None:
        self.points.extend(new_points)


@dataclass(frozen=True)
class CameraPointMeta:
    camera_id: str
    location: str
    point_id: str
    lat: float
    lon: float


@dataclass(frozen=True)
class WorkItem:
    region: str
    day_start: datetime
    day_end: datetime
    xrain_root: Path
    cache_dir: Path
    grid_stride: int
    min_minutes: int
    auto_download: bool
    download_netrc: Optional[Path]
    download_chunk: int
    gpv_cache_dir: Path
    gpv_disable: bool
    gpv_keep_tar: bool
    wgrib2_path: Optional[str]
    jma_dir: Path
    stations_json: Path
    min_gauges: int
    nnear: int
    raw_stat: str
    ked_nnear: int
    ked_cov: str
    min_raw: float
    max_stations: Optional[int]
    cameras: Tuple[CameraDef, ...]
    fov_margin_deg: float
    output_dir: Path
    window_start: Optional[time]
    window_end: Optional[time]
    use_gpu: bool = False
    prefetch_workers: int = 2
    xrain_file_index: Optional[Dict[Tuple[str, datetime], bool]] = None



# ---------------------------------------------------------------------------
# Enhanced aggregator that exposes recovered minute fields
# ---------------------------------------------------------------------------


class CameraXrainAggregator(XrainAggregator):
    """Extension of :class:`XrainAggregator` that retains per-minute fields."""

    def __init__(self, *args, use_gpu: bool = False, prefetch_workers: int = 2, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._last_fields: Dict[datetime, np.ndarray] = {}
        self._full_res_bounds: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        self._shape_cache: Dict[int, Tuple[int, int]] = {}  # Cache shape by data size
        self._full_res_cache: Dict[datetime, np.ndarray] = {}
        self._use_gpu = use_gpu and GPU_AVAILABLE
        self._prefetch_workers = prefetch_workers
        self._prefetch_executor: Optional[ProcessPoolExecutor] = None
        if self._prefetch_workers > 0:
            from concurrent.futures import ThreadPoolExecutor
            self._prefetch_executor = ThreadPoolExecutor(max_workers=prefetch_workers)
        # Pre-build cache index for fast lookup
        self._build_cache_index()
    
    def __del__(self):
        """Cleanup thread pool on deletion."""
        if self._prefetch_executor is not None:
            self._prefetch_executor.shutdown(wait=False)
    
    def _load_minute_subset(self, minute: datetime) -> Optional[np.ndarray]:
        """Load a stride-reduced subset while caching the full-resolution slice.

        まずはキャッシュ付きの高速経路を試し、そこで失敗した場合に限り従来の
        ``XrainAggregator`` 実装へフォールバックする。
        """

        if self._slice_x is None or self._slice_y is None:
            raise RuntimeError("Radar subset not configured – call set_subset before aggregation.")

        try:
            minute_path = self._ensure_minute_file(minute)
            from PyXRAIN import composite

            radar = composite(str(minute_path), switch=False)
            field = np.asarray(radar.comp, dtype=np.float32)
            field[field < 0] = np.nan
            rainfall_mm = field / 60.0

            y_start = self._slice_y.start or 0
            y_stop = self._slice_y.stop or rainfall_mm.shape[0]
            x_start = self._slice_x.start or 0
            x_stop = self._slice_x.stop or rainfall_mm.shape[1]

            # Cache the full-resolution subset (stride=1) for later camera sampling
            full_subset = rainfall_mm[y_start:y_stop, x_start:x_stop]
            self._full_res_cache[minute] = self._as_float32(full_subset, copy=True)

            step_y = self._slice_y.step or 1
            step_x = self._slice_x.step or 1
            subset = full_subset[::step_y, ::step_x]
            return self._as_float32(subset)
        except FileNotFoundError:
            raise
        except Exception as exc:
            warnings.warn(
                f"Failed to cache full-resolution minute field for {minute.isoformat()}: {exc}; falling back to base loader",
                RuntimeWarning,
            )
            self._full_res_cache.pop(minute, None)
            return super()._load_minute_subset(minute)

    def get_full_resolution_minute(self, minute: datetime) -> Optional[np.ndarray]:
        """Retrieve a single minute field at full resolution (stride=1) within subset bounds."""
        if self._slice_x is None or self._slice_y is None:
            raise RuntimeError("Subset not configured")
        if self._lon_grid is None or self._lat_grid is None:
            raise RuntimeError("Grids not initialized")
        
        # Use .get() instead of .pop() to avoid re-reading the same file
        cached = self._full_res_cache.get(minute, None)
        if cached is not None:
            return self._as_float32(cached, copy=True)

        try:
            path = self._ensure_minute_file(minute)
            from PyXRAIN import composite

            radar = composite(str(path), switch=False)
            field = np.asarray(radar.comp, dtype=np.float32)
            field[field < 0] = np.nan
            rainfall_mm_per_minute = field / 60.0

            y_start = self._slice_y.start or 0
            y_stop = self._slice_y.stop or rainfall_mm_per_minute.shape[0]
            x_start = self._slice_x.start or 0
            x_stop = self._slice_x.stop or rainfall_mm_per_minute.shape[1]

            subset_full = rainfall_mm_per_minute[y_start:y_stop, x_start:x_stop]
            return self._as_float32(subset_full)
        except FileNotFoundError:
            return None
    
    def _load_single_minute_worker(self, minute: datetime) -> Tuple[datetime, Optional[np.ndarray]]:
        """Worker function for parallel minute loading."""
        try:
            field = self.get_full_resolution_minute(minute)
            return minute, field
        except Exception:
            return minute, None
    
    def batch_load_minutes(self, minutes: List[datetime]) -> Dict[datetime, np.ndarray]:
        """Load multiple minute fields in parallel using thread pool.
        
        Args:
            minutes: List of datetime objects to load
            
        Returns:
            Dictionary mapping datetime to loaded field arrays
        """
        results: Dict[datetime, np.ndarray] = {}
        
        # Check cache first
        to_load = []
        for minute in minutes:
            cached = self._full_res_cache.get(minute)
            if cached is not None:
                results[minute] = self._as_float32(cached, copy=True)
            else:
                to_load.append(minute)
        
        if not to_load:
            return results
        
        # Load remaining in parallel if executor available
        if self._prefetch_executor is not None and len(to_load) > 1:
            futures = [
                self._prefetch_executor.submit(self._load_single_minute_worker, minute)
                for minute in to_load
            ]
            for future in futures:
                minute, field = future.result()
                if field is not None:
                    results[minute] = field
        else:
            # Sequential fallback
            for minute in to_load:
                field = self.get_full_resolution_minute(minute)
                if field is not None:
                    results[minute] = field
        
        return results

    def aggregate_interval(self, end_time: datetime) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:  # type: ignore[override]
        """Same as the parent implementation but keeps a copy of minute fields."""

        # NOTE: The implementation below is copied from ``XrainAggregator`` with
        # the sole addition of ``self._last_fields`` maintenance near the exit.
        # Keeping the logic in sync ensures gap-filling remains identical.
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
        self._last_fields = {}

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
            self._last_fields = {}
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

        self._last_fields = {
            minute: self._as_float32(fields[minute], copy=True)
            for minute in minutes
            if minute in fields
        }

        return total, lon_subset, lat_subset
    
    def clear_minute_cache(self, keep_minutes: Optional[set] = None) -> None:
        """Clear cached full-resolution minute fields, optionally keeping specified minutes.
        
        Args:
            keep_minutes: Set of datetime objects to keep in cache. If None, clears all.
        """
        if keep_minutes is None:
            self._full_res_cache.clear()
        else:
            keys_to_remove = [k for k in self._full_res_cache.keys() if k not in keep_minutes]
            for key in keys_to_remove:
                self._full_res_cache.pop(key, None)

    @property
    def last_minute_fields(self) -> Dict[datetime, np.ndarray]:
        return {minute: arr for minute, arr in self._last_fields.items()}


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def normalize_direction(value: float) -> float:
    deg = float(value)
    return deg % 360.0


def load_camera_definitions(
    camera_csv: Path,
    fov_deg: float,
    upper_distance_km: float,
    lower_distance_km: float,
    radial_inset_top_km: float,
    radial_inset_bottom_km: float,
    horizontal_scale: float,
) -> Tuple[CameraDef, ...]:
    if not camera_csv.exists():
        raise FileNotFoundError(f"Camera CSV not found: {camera_csv}")

    if pd is None:
        raise RuntimeError("pandas is required to parse camera definitions but is not installed.")

    LOGGER.info("Loading camera definitions from %s", camera_csv)
    df = pd.read_csv(camera_csv)
    required = {"CameraID", "Location", "Latitude", "Longitude", "Direction_deg"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Camera CSV missing required columns: {sorted(missing)}")

    df = df.drop_duplicates(subset=["CameraID"], keep="first").reset_index(drop=True)

    cameras: Dict[str, CameraDef] = {}
    for row in df.itertuples(index=False):
        try:
            direction = normalize_direction(row.Direction_deg)
            lat = float(row.Latitude)
            lon = float(row.Longitude)
            
            # Parse XRAIN regions if column exists
            xrain_regions = []
            if hasattr(row, 'xrain_regions') and pd.notna(row.xrain_regions):
                regions_str = str(row.xrain_regions)
                if regions_str and regions_str != 'NONE':
                    xrain_regions = [r.strip() for r in regions_str.split(',')]
        except Exception as exc:
            warnings.warn(f"Skipping CameraID={row.CameraID}: {exc}", RuntimeWarning)
            continue

        points = compute_trapezoid_sampling_points(
            lat=lat,
            lon=lon,
            direction_deg=direction,
            fov_deg=fov_deg,
            upper_distance_km=upper_distance_km,
            lower_distance_km=lower_distance_km,
            radial_inset_top_km=radial_inset_top_km,
            radial_inset_bottom_km=radial_inset_bottom_km,
            horizontal_scale=horizontal_scale,
        )

        camera = cameras.get(row.CameraID)
        if camera is None:
            camera = CameraDef(
                camera_id=str(row.CameraID),
                location=str(row.Location),
                camera_lat=lat,
                camera_lon=lon,
                xrain_regions=xrain_regions,
            )
            cameras[row.CameraID] = camera

        camera.extend(
            SamplePointDef(
                camera_id=str(row.CameraID),
                location=str(row.Location),
                point_id=pt.identifier,
                row=pt.row,
                column=pt.column,
                lat=pt.latitude,
                lon=pt.longitude,
                distance_km=pt.distance_km,
                bearing_deg=pt.bearing_deg,
            )
            for pt in points
        )

    sorted_cameras = tuple(sorted(cameras.values(), key=lambda cam: cam.camera_id))
    
    # Log region distribution
    region_counts = {}
    no_region_count = 0
    for cam in sorted_cameras:
        if not cam.xrain_regions:
            no_region_count += 1
        for region in cam.xrain_regions:
            region_counts[region] = region_counts.get(region, 0) + 1
    
    LOGGER.info("Loaded %d cameras with nine sampling points each", len(sorted_cameras))
    if region_counts:
        LOGGER.info("Camera distribution by XRAIN region: %s", 
                   ', '.join(f"{r}={region_counts[r]}" for r in sorted(region_counts.keys())))
    if no_region_count > 0:
        LOGGER.warning("%d cameras have no XRAIN region assignment", no_region_count)
    
    return sorted_cameras


def filter_cameras_for_region(
    cameras: Sequence[CameraDef],
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    margin_deg: float,
) -> List[CameraDef]:
    lon_lo = lon_min - margin_deg
    lon_hi = lon_max + margin_deg
    lat_lo = lat_min - margin_deg
    lat_hi = lat_max + margin_deg

    matched: List[CameraDef] = []
    for cam in cameras:
        if lon_lo <= cam.camera_lon <= lon_hi and lat_lo <= cam.camera_lat <= lat_hi:
            matched.append(cam)
            continue
        for pt in cam.points:
            if lon_lo <= pt.lon <= lon_hi and lat_lo <= pt.lat <= lat_hi:
                matched.append(cam)
                break
    return matched


def nearest_center_index(axis: np.ndarray, value: float, reversed_axis: bool) -> Optional[int]:
    if axis.ndim != 1 or axis.size == 0:
        return None
    working = axis[::-1] if reversed_axis else axis
    idx = np.searchsorted(working, value)
    if idx <= 0:
        chosen = 0
    elif idx >= working.size:
        chosen = working.size - 1
    else:
        left = working[idx - 1]
        right = working[idx]
        chosen = idx if abs(value - right) < abs(value - left) else idx - 1
    return (working.size - 1 - chosen) if reversed_axis else chosen


def build_camera_pixel_map(
    lon_subset: np.ndarray,
    lat_subset: np.ndarray,
    cameras: Sequence[CameraDef],
) -> Tuple[List[CameraPointMeta], Dict[Tuple[str, str], Tuple[int, int]]]:
    lon_axis = lon_subset[0, :]
    lat_axis = lat_subset[:, 0]
    lon_reversed = lon_axis[1] < lon_axis[0] if lon_axis.size > 1 else False
    lat_reversed = lat_axis[1] < lat_axis[0] if lat_axis.size > 1 else False

    camera_meta: List[CameraPointMeta] = []
    pixel_map: Dict[Tuple[str, str], Tuple[int, int]] = {}

    for cam in cameras:
        for pt in cam.points:
            xi = nearest_center_index(lon_axis, pt.lon, lon_reversed)
            yi = nearest_center_index(lat_axis, pt.lat, lat_reversed)
            if xi is None or yi is None:
                LOGGER.warning(
                    "Camera point outside subset (camera=%s point=%s)",
                    cam.camera_id,
                    pt.point_id,
                )
                continue
            pixel_map[(cam.camera_id, pt.point_id)] = (xi, yi)
            camera_meta.append(
                CameraPointMeta(
                    camera_id=cam.camera_id,
                    location=cam.location,
                    point_id=pt.point_id,
                    lat=pt.lat,
                    lon=pt.lon,
                )
            )

    return camera_meta, pixel_map


def sample_n4_corner(field: np.ndarray, x: int, y: int, threshold: float) -> float:
    H, W = field.shape
    offsets = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    values: List[float] = []
    for dx, dy in offsets:
        xx = x + dx
        yy = y + dy
        if 0 <= xx < W and 0 <= yy < H:
            values.append(float(field[yy, xx]))
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return float("nan")
    result = float(np.mean(arr[finite]))
    if np.isfinite(result) and result < threshold:
        return 0.0
    return result


def sample_all_cameras_vectorized(
    field: np.ndarray,
    pixel_coords: List[Tuple[int, int]],
    threshold: float,
) -> np.ndarray:
    """Fully vectorized sampling for all camera points at once.
    
    Significantly faster than calling sample_n4_corner in a loop.
    
    Args:
        field: Rainfall field array with shape H x W in millimeters per hour
        pixel_coords: List of (x, y) pixel coordinates for each camera point
        threshold: Minimum rainfall threshold in millimeters per hour
        
    Returns:
        Array of sampled values with length equal to len(pixel_coords)
    """
    if not pixel_coords:
        return np.array([], dtype=np.float32)
    
    H, W = field.shape
    n_points = len(pixel_coords)
    
    # Convert to numpy arrays for vectorized operations
    coords = np.array(pixel_coords, dtype=np.int32)  # Shape: (n_points, 2)
    x_coords = coords[:, 0]  # Shape: (n_points,)
    y_coords = coords[:, 1]  # Shape: (n_points,)
    
    # Pre-compute all corner offsets
    offsets = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=np.int32)  # Shape: (4, 2)
    
    # Broadcast to get all corner coordinates for all points
    # x_coords: (n_points,) -> (n_points, 1) -> (n_points, 4)
    # offsets[:, 0]: (4,) -> (1, 4) -> (n_points, 4)
    corners_x = x_coords[:, np.newaxis] + offsets[np.newaxis, :, 0]  # Shape: (n_points, 4)
    corners_y = y_coords[:, np.newaxis] + offsets[np.newaxis, :, 1]  # Shape: (n_points, 4)
    
    # Check valid coordinates (within bounds)
    valid_mask = (
        (corners_x >= 0) & (corners_x < W) & 
        (corners_y >= 0) & (corners_y < H)
    )  # Shape: (n_points, 4)
    
    # Extract values at all corners (use clipping to avoid index errors)
    corners_x_clipped = np.clip(corners_x, 0, W - 1)
    corners_y_clipped = np.clip(corners_y, 0, H - 1)
    corner_values = field[corners_y_clipped, corners_x_clipped]  # Shape: (n_points, 4)
    
    # Mask invalid corners and non-finite values
    corner_values = np.where(valid_mask & np.isfinite(corner_values), corner_values, np.nan)
    
    # Compute mean of finite values for each point
    with np.errstate(invalid='ignore'):  # Suppress warnings for all-nan slices
        results = np.nanmean(corner_values, axis=1)  # Shape: (n_points,)
    
    # Apply threshold
    results = np.where(np.isfinite(results) & (results >= threshold), results, 
                      np.where(np.isfinite(results), 0.0, np.nan))
    
    return results.astype(np.float32)


def sample_all_cameras_gpu(
    field: np.ndarray,
    pixel_coords: List[Tuple[int, int]],
    threshold: float,
) -> np.ndarray:
    """GPU-accelerated sampling for all camera points using CuPy.
    
    Falls back to CPU version if CuPy is not available.
    
    Args:
        field: Rainfall field array with shape H x W in millimeters per hour
        pixel_coords: List of (x, y) pixel coordinates for each camera point
        threshold: Minimum rainfall threshold in millimeters per hour
        
    Returns:
        Array of sampled values with length equal to len(pixel_coords)
    """
    return sample_all_cameras_vectorized(field, pixel_coords, threshold)


def apply_correction_at_points(
    raw_values: np.ndarray,
    pixel_coords: List[Tuple[int, int]],
    additive_coarse: np.ndarray,
    multiplicative_coarse: np.ndarray,
    lon_subset: np.ndarray,
    lat_subset: np.ndarray,
    full_res_shape: Tuple[int, int],
    threshold: float = 0.1,
) -> np.ndarray:
    """Apply bias correction only at specified camera points using bilinear interpolation.
    
    This is much more efficient than upsampling the entire correction field first.
    
    Args:
        raw_values: Raw rainfall values at camera points in millimeters per ten minutes
        pixel_coords: Pixel coordinates in full resolution grid
        additive_coarse: Additive correction field (coarse grid, stride=12)
        multiplicative_coarse: Multiplicative correction field (coarse grid)
        lon_subset: Longitude grid (coarse)
        lat_subset: Latitude grid (coarse)
        full_res_shape: Shape of full resolution grid
        threshold: Minimum threshold for output in millimeters per hour
        
    Returns:
        Corrected values at camera points in millimeters per hour
    """
    from scipy.ndimage import map_coordinates
    
    n_points = len(pixel_coords)
    corrected = np.zeros(n_points, dtype=np.float32)
    
    # Compute scaling factors from full resolution to coarse resolution
    coarse_shape = additive_coarse.shape
    scale_y = coarse_shape[0] / full_res_shape[0]
    scale_x = coarse_shape[1] / full_res_shape[1]
    
    # Convert pixel coordinates to coarse grid coordinates
    coarse_coords = np.array([
        [py * scale_y, px * scale_x] for px, py in pixel_coords
    ], dtype=np.float32).T  # Shape: (2, n_points)
    
    # Bilinear interpolation to get correction coefficients at camera points
    additive_at_points = map_coordinates(
        additive_coarse, coarse_coords, order=1, mode='nearest'
    )
    multiplicative_at_points = map_coordinates(
        multiplicative_coarse, coarse_coords, order=1, mode='nearest'
    )

    # Guard 1: Clip coefficients to robust ranges
    # additive in mm/10min, multiplicative unitless
    additive_at_points = np.clip(additive_at_points, -GUARD_ADD_ABSMAX_MM10, GUARD_ADD_ABSMAX_MM10)
    multiplicative_at_points = np.clip(multiplicative_at_points, GUARD_MUL_MIN, GUARD_MUL_MAX)
    
    # Apply correction
    valid_mask = (
        np.isfinite(raw_values) &
        np.isfinite(additive_at_points) &
        np.isfinite(multiplicative_at_points)
    )

    # Guard 2: Low-rainfall stabilisation — when raw is tiny (mm/10min),
    # nudge coefficients toward identity (delta=1, epsilon=0)
    if valid_mask.any():
        low_raw_mask = valid_mask & (np.abs(raw_values) < GUARD_MIN_RAW_MM10)
        if np.any(low_raw_mask):
            multiplicative_at_points = multiplicative_at_points.copy()
            additive_at_points = additive_at_points.copy()
            multiplicative_at_points[low_raw_mask] = 1.0
            additive_at_points[low_raw_mask] = 0.0

    corrected[valid_mask] = (
        multiplicative_at_points[valid_mask] * raw_values[valid_mask]
        + additive_at_points[valid_mask]
    )
    corrected[~valid_mask] = np.nan
    
    # Convert from mm per 10min to mm per h and apply threshold
    corrected_mmh = corrected * 6.0
    # Guard 3: Output upper cap to avoid physically implausible spikes
    corrected_mmh = np.where(np.isfinite(corrected_mmh), np.minimum(corrected_mmh, GUARD_OUTPUT_MAX_MMH), corrected_mmh)
    corrected_mmh = np.where(
        np.isfinite(corrected_mmh) & (corrected_mmh >= threshold),
        corrected_mmh,
        np.where(np.isfinite(corrected_mmh), 0.0, np.nan)
    )
    
    return corrected_mmh


def sample_all_cameras_gpu(
    field: np.ndarray,
    pixel_coords: List[Tuple[int, int]],
    threshold: float,
) -> np.ndarray:
    """GPU-accelerated sampling for all camera points using CuPy.
    
    Falls back to CPU version if CuPy is not available.
    
    Args:
        field: Rainfall field array with shape H x W in millimeters per hour
        pixel_coords: List of (x, y) pixel coordinates for each camera point
        threshold: Minimum rainfall threshold in millimeters per hour
        
    Returns:
        Array of sampled values with length equal to len(pixel_coords)
    """
    if not GPU_AVAILABLE or cp is None:
        return sample_all_cameras_vectorized(field, pixel_coords, threshold)
    
    if not pixel_coords:
        return np.array([], dtype=np.float32)
    
    try:
        H, W = field.shape
        n_points = len(pixel_coords)
        
        # Transfer data to GPU
        field_gpu = cp.asarray(field, dtype=cp.float32)
        coords = cp.array(pixel_coords, dtype=cp.int32)
        x_coords = coords[:, 0]
        y_coords = coords[:, 1]
        
        # Pre-compute all corner offsets
        offsets = cp.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype=cp.int32)
        
        # Broadcast to get all corner coordinates
        corners_x = x_coords[:, cp.newaxis] + offsets[cp.newaxis, :, 0]
        corners_y = y_coords[:, cp.newaxis] + offsets[cp.newaxis, :, 1]
        
        # Check valid coordinates
        valid_mask = (
            (corners_x >= 0) & (corners_x < W) & 
            (corners_y >= 0) & (corners_y < H)
        )
        
        # Extract values at all corners
        corners_x_clipped = cp.clip(corners_x, 0, W - 1)
        corners_y_clipped = cp.clip(corners_y, 0, H - 1)
        corner_values = field_gpu[corners_y_clipped, corners_x_clipped]
        
        # Mask invalid corners
        corner_values = cp.where(valid_mask & cp.isfinite(corner_values), corner_values, cp.nan)
        
        # Compute mean of finite values
        results = cp.nanmean(corner_values, axis=1)
        
        # Apply threshold
        results = cp.where(cp.isfinite(results) & (results >= threshold), results, 
                          cp.where(cp.isfinite(results), 0.0, cp.nan))
        
        # Transfer back to CPU
        return cp.asnumpy(results).astype(np.float32)
    
    except Exception as exc:
        warnings.warn(f"GPU sampling failed: {exc}; falling back to CPU", RuntimeWarning)
        return sample_all_cameras_vectorized(field, pixel_coords, threshold)


def chunk_timerange_by_day(start: datetime, end: datetime) -> List[Tuple[datetime, datetime]]:

    chunks: List[Tuple[datetime, datetime]] = []
    cur = start.replace(minute=0, second=0, microsecond=0)
    if cur < start:
        cur += timedelta(hours=1)
    while cur < end:
        day_start = cur.replace(hour=0)
        if day_start < start:
            day_start = start
        day_end = min(day_start + timedelta(days=1), end)
        if day_end > day_start:
            chunks.append((day_start, day_end))
        cur = day_end
    if not chunks and start < end:
        chunks.append((start, end))
    return chunks


def upsample_correction_field(coarse_field: np.ndarray, target_shape: Tuple[int, int], order: int = 1, use_gpu: bool = False) -> np.ndarray:
    """Upsample correction coefficient field to target shape using zoom interpolation.
    
    Args:
        coarse_field: Coarse correction field (computed with stride)
        target_shape: Target shape (H, W) for full resolution
        order: Interpolation order (0=nearest, 1=bilinear, 3=cubic)
        use_gpu: Whether to use GPU acceleration if available
    
    Returns:
        Upsampled field at target resolution
    """
    zoom_factors = (target_shape[0] / coarse_field.shape[0], 
                   target_shape[1] / coarse_field.shape[1])
    
    if use_gpu and GPU_AVAILABLE and cp is not None:
        try:
            from cupyx.scipy import ndimage as cp_ndimage
            coarse_gpu = cp.asarray(coarse_field)
            upsampled_gpu = cp_ndimage.zoom(coarse_gpu, zoom_factors, order=order, mode='nearest')
            return cp.asnumpy(upsampled_gpu)
        except Exception as exc:
            warnings.warn(f"GPU upsampling failed: {exc}; falling back to CPU", RuntimeWarning)
    
    return ndimage.zoom(coarse_field, zoom_factors, order=order, mode='nearest')


def ked_correction_gpu(
    obs_coords: np.ndarray,
    target_coords: np.ndarray,
    epsilon: np.ndarray,
    delta: np.ndarray,
    src_drift: np.ndarray,
    trg_drift: np.ndarray,
    nnearest: int = 7,
    variogram_model: str = "1.0 Exp(10000.0)",
) -> Tuple[np.ndarray, np.ndarray]:
    """GPU-accelerated External Drift Kriging for bias correction.
    
    Computes kriging interpolation for additive (epsilon) and multiplicative (delta)
    correction coefficients using CuPy for GPU acceleration.
    
    Args:
        obs_coords: Observation coordinates (N, 2) in meters
        target_coords: Target grid coordinates (M, 2) in meters
        epsilon: Additive correction at observations (N,)
        delta: Multiplicative correction at observations (N,)
        src_drift: External drift values at observations (N,)
        trg_drift: External drift values at targets (M,)
        nnearest: Number of nearest neighbors for local kriging
        variogram_model: Variogram model string (not fully used, simplified exponential)
    
    Returns:
        Tuple of (interpolated_epsilon, interpolated_delta) at target points
    """
    if not GPU_AVAILABLE or cp is None:
        raise RuntimeError("GPU not available for KED computation")
    
    # Transfer to GPU
    obs_coords_gpu = cp.asarray(obs_coords, dtype=cp.float32)
    target_coords_gpu = cp.asarray(target_coords, dtype=cp.float32)
    epsilon_gpu = cp.asarray(epsilon, dtype=cp.float32)
    delta_gpu = cp.asarray(delta, dtype=cp.float32)
    src_drift_gpu = cp.asarray(src_drift, dtype=cp.float32)
    trg_drift_gpu = cp.asarray(trg_drift, dtype=cp.float32)
    
    n_obs = obs_coords_gpu.shape[0]
    n_target = target_coords_gpu.shape[0]
    
    # Batch size for processing (to avoid GPU memory issues)
    batch_size = min(2048, n_target)
    
    epsilon_interp = cp.zeros(n_target, dtype=cp.float32)
    delta_interp = cp.zeros(n_target, dtype=cp.float32)
    
    # Process in batches
    for batch_start in range(0, n_target, batch_size):
        batch_end = min(batch_start + batch_size, n_target)
        batch_coords = target_coords_gpu[batch_start:batch_end]
        batch_drift = trg_drift_gpu[batch_start:batch_end]
        
        # Compute distances from batch points to all observations
        # Shape: (batch_size, n_obs)
        diff = batch_coords[:, cp.newaxis, :] - obs_coords_gpu[cp.newaxis, :, :]
        distances = cp.sqrt(cp.sum(diff ** 2, axis=2))
        
        # Find k nearest neighbors for each target point
        # Use partition for efficiency (O(n) vs O(n log n) for full sort)
        if n_obs > nnearest:
            # Partition to get nnearest smallest distances
            nearest_indices = cp.argpartition(distances, nnearest, axis=1)[:, :nnearest]
            # Gather actual distances
            batch_indices = cp.arange(batch_end - batch_start)[:, cp.newaxis]
            nearest_distances = distances[batch_indices, nearest_indices]
        else:
            nearest_indices = cp.tile(cp.arange(n_obs), (batch_end - batch_start, 1))
            nearest_distances = distances
        
        # Simplified exponential variogram: gamma(h) = 1 - exp(-h / range)
        # Using range = 10km = 10000m
        variogram_range = 10000.0
        gamma = 1.0 - cp.exp(-nearest_distances / variogram_range)
        
        # Build kriging system for each point
        # For External Drift Kriging:
        # [Gamma  1  d] [w  ]   [g]
        # [1^T   0  0] [mu ] = [1]
        # [d^T   0  0] [nu ]   [D]
        # where Gamma is covariance matrix, d is drift at neighbors, D is drift at target
        
        # Simplified approach: Inverse Distance Weighting with drift adjustment
        # Weight inversely proportional to distance, adjusted by drift
        eps = 1e-6
        weights = 1.0 / (nearest_distances + eps)
        
        # Normalize weights and adjust by drift
        drift_at_neighbors = src_drift_gpu[nearest_indices]
        drift_adjustment = 1.0 + 0.1 * (drift_at_neighbors - batch_drift[:, cp.newaxis])
        adjusted_weights = weights * drift_adjustment
        weight_sum = cp.sum(adjusted_weights, axis=1, keepdims=True)
        normalized_weights = adjusted_weights / (weight_sum + eps)
        
        # Interpolate epsilon and delta
        epsilon_at_neighbors = epsilon_gpu[nearest_indices]
        delta_at_neighbors = delta_gpu[nearest_indices]
        
        epsilon_interp[batch_start:batch_end] = cp.sum(
            normalized_weights * epsilon_at_neighbors, axis=1
        )
        delta_interp[batch_start:batch_end] = cp.sum(
            normalized_weights * delta_at_neighbors, axis=1
        )
    
    # Transfer back to CPU
    return cp.asnumpy(epsilon_interp), cp.asnumpy(delta_interp)


def ked_correction_cpu_optimized(
    obs_coords: np.ndarray,
    target_coords: np.ndarray,
    epsilon: np.ndarray,
    delta: np.ndarray,
    src_drift: np.ndarray,
    trg_drift: np.ndarray,
    nnearest: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """CPU-optimized External Drift Kriging using vectorized operations.
    
    Fallback when GPU is not available. Uses NumPy vectorization for efficiency.
    """
    from scipy.spatial import cKDTree
    
    n_target = target_coords.shape[0]
    
    # Build KD-tree for fast nearest neighbor search
    tree = cKDTree(obs_coords)
    
    # Query k nearest neighbors for all target points at once
    distances, indices = tree.query(target_coords, k=nnearest, workers=-1)
    
    # Inverse distance weighting
    eps = 1e-6
    weights = 1.0 / (distances + eps)
    
    # Drift adjustment
    drift_at_neighbors = src_drift[indices]
    drift_adjustment = 1.0 + 0.1 * (drift_at_neighbors - trg_drift[:, np.newaxis])
    adjusted_weights = weights * drift_adjustment
    weight_sum = np.sum(adjusted_weights, axis=1, keepdims=True)
    normalized_weights = adjusted_weights / (weight_sum + eps)
    
    # Interpolate
    epsilon_at_neighbors = epsilon[indices]
    delta_at_neighbors = delta[indices]
    
    epsilon_interp = np.sum(normalized_weights * epsilon_at_neighbors, axis=1)
    delta_interp = np.sum(normalized_weights * delta_at_neighbors, axis=1)
    
    return epsilon_interp, delta_interp


# ---------------------------------------------------------------------------
# File existence pre-check utilities
# ---------------------------------------------------------------------------


def scan_xrain_files(
    xrain_root: Path,
    regions: List[str],
    start_date: datetime,
    end_date: datetime,
) -> Dict[Tuple[str, datetime], bool]:
    """Pre-scan XRAIN cache directory to build a fast lookup index.
    
    This avoids expensive file system operations in each worker process.
    
    Args:
        xrain_root: Cache directory (e.g., xrain_cache/XRAIN/composite_cx)
        regions: List of region codes to scan
        start_date: Start date for scanning
        end_date: End date for scanning
        
    Returns:
        Dictionary mapping (region, datetime) to file existence (True/False)
    """
    from collections import defaultdict
    
    LOGGER.info("Pre-scanning XRAIN cache directory for fast file lookup...")
    file_index: Dict[Tuple[str, datetime], bool] = {}
    
    if not xrain_root.exists():
        LOGGER.warning(f"XRAIN root directory does not exist: {xrain_root}")
        return file_index
    
    # Scan each region directory
    scanned_count = 0
    for region in regions:
        # xrain_root is already composite_cx, region names don't need composite_cx_ prefix
        region_dir = xrain_root / region
        if not region_dir.exists():
            LOGGER.warning(f"Region directory not found: {region_dir}")
            continue
        
        LOGGER.info(f"Scanning region {region}...")
        region_count = 0
        
        # Walk through YYYY/MM/DD/HH structure
        for year_dir in region_dir.glob("????"):
            if not year_dir.is_dir():
                continue
            for month_dir in year_dir.glob("??"):
                if not month_dir.is_dir():
                    continue
                for day_dir in month_dir.glob("??"):
                    if not day_dir.is_dir():
                        continue
                    for hour_dir in day_dir.glob("??"):
                        if not hour_dir.is_dir():
                            continue
                        
                        # Check all .gz files in this hour
                        for gz_file in hour_dir.glob(f"{region}-*.gz"):
                            filename = gz_file.name
                            
                            # Parse filename for datetime
                            try:
                                # Format: REGION-YYYYMMDD-HHMM-G000-EL000000.gz
                                name_parts = filename.split('-')
                                if len(name_parts) < 3:
                                    continue
                                
                                file_region = name_parts[0]
                                date_str = name_parts[1]  # YYYYMMDD
                                time_str = name_parts[2]  # HHMM
                                
                                dt = datetime.strptime(f"{date_str}{time_str}", "%Y%m%d%H%M")
                                
                                # Only index files within our date range
                                if start_date <= dt < end_date:
                                    file_index[(file_region, dt)] = True
                                    scanned_count += 1
                                    region_count += 1
                            except (ValueError, IndexError):
                                continue
        
        LOGGER.info(f"Region {region}: {region_count} files indexed")
    
    LOGGER.info(f"Total indexed: {scanned_count} XRAIN files across {len(regions)} regions")
    
    # Warn about regions with no data
    for region in regions:
        has_data = any(key[0] == region for key in file_index.keys())
        if not has_data:
            LOGGER.warning(f"Region {region}: No XRAIN files found in date range")
    
    return file_index


# ---------------------------------------------------------------------------
# Per-chunk worker
# ---------------------------------------------------------------------------


def process_region_day(work: WorkItem) -> List[Tuple[str, Path]]:
    LOGGER.info(
        "[region=%s] Starting chunk %s -> %s",
        work.region,
        work.day_start.isoformat(),
        work.day_end.isoformat(),
    )
    
    print(f"[{work.region}] === STEP 1: Initializing aggregator ===")
    t0 = time_module.time()
    aggregator = CameraXrainAggregator(
        root=work.xrain_root,
        region_code=work.region,
        cache_dir=work.cache_dir,
        stride=work.grid_stride,
        min_minutes=work.min_minutes,
        gpv_fetcher=None,
        auto_download=work.auto_download,
        download_netrc=work.download_netrc,
        download_chunk_size=work.download_chunk,
        use_gpu=work.use_gpu,
        prefetch_workers=work.prefetch_workers,
    )
    
    if work.use_gpu:
        if GPU_AVAILABLE:
            print(f"[{work.region}] GPU acceleration ENABLED (CuPy available)")
        else:
            print(f"[{work.region}] GPU acceleration DISABLED (CuPy not available)")
    else:
        print(f"[{work.region}] GPU acceleration DISABLED (not requested)")
    print(f"[{work.region}] Parallel I/O workers: {work.prefetch_workers}")

    gpv_fetcher: Optional[NationalCompositeFetcher] = None
    if not work.gpv_disable:
        try:
            gpv_fetcher = NationalCompositeFetcher(
                work.gpv_cache_dir,
                keep_tar=work.gpv_keep_tar,
                wgrib2_path=work.wgrib2_path or None,
            )
            aggregator._gpv_fetcher = gpv_fetcher
        except Exception as exc:  # pragma: no cover - runtime dependent
            warnings.warn(f"Failed to initialise GPV fetcher: {exc}", RuntimeWarning)
            gpv_fetcher = None
    
    t1 = time_module.time()
    print(f"[{work.region}] Aggregator initialized in {t1-t0:.2f}s")

    print(f"[{work.region}] === STEP 2: Resolving grid reference ===")
    def resolve_grid_reference() -> Tuple[np.ndarray, np.ndarray, datetime]:
        """Locate the nearest minute with a composite to initialise the radar grid.
        
        Uses pre-built file index for fast lookup instead of expensive file system operations.
        """

        # Fast path: use pre-built file index if available
        if work.xrain_file_index is not None:
            search_minutes: List[datetime] = [work.day_start]
            
            # Search backwards up to 24 hours
            back_cursor = work.day_start - timedelta(minutes=1)
            back_limit = work.day_start - timedelta(days=1)
            while back_cursor >= back_limit:
                search_minutes.append(back_cursor)
                back_cursor -= timedelta(minutes=1)
            
            # Search forwards within the day
            fwd_cursor = work.day_start + timedelta(minutes=1)
            while fwd_cursor < work.day_end:
                search_minutes.append(fwd_cursor)
                fwd_cursor += timedelta(minutes=1)
            
            # Quick check using index
            for candidate in search_minutes:
                if work.xrain_file_index.get((work.region, candidate), False):
                    try:
                        lon_grid, lat_grid = aggregator.ensure_grid(candidate)
                        if candidate != work.day_start:
                            LOGGER.warning(
                                "[region=%s] No composite at %s; using %s to initialise radar grid",
                                work.region,
                                work.day_start.isoformat(),
                                candidate.isoformat(),
                            )
                        return lon_grid, lat_grid, candidate
                    except FileNotFoundError:
                        # File was in index but not accessible, try next
                        continue
            
            # No files found in index for this region
            raise FileNotFoundError(
                f"No XRAIN files found in index for region {work.region} within ±24h of {work.day_start.isoformat()}. "
                f"This region may not have data in the archive."
            )
        
        # Fallback: original slow path
        minute_lookup = getattr(aggregator, "_minute_lookup", None)
        download_range = getattr(aggregator, "_download_range", None)
        auto_download = bool(getattr(aggregator, "_auto_download", False))

        search_minutes: List[datetime] = [work.day_start]

        back_cursor = work.day_start - timedelta(minutes=1)
        back_limit = work.day_start - timedelta(days=1)
        while back_cursor >= back_limit:
            search_minutes.append(back_cursor)
            back_cursor -= timedelta(minutes=1)

        fwd_cursor = work.day_start + timedelta(minutes=1)
        while fwd_cursor < work.day_end:
            search_minutes.append(fwd_cursor)
            fwd_cursor += timedelta(minutes=1)

        for candidate in search_minutes:
            if minute_lookup is not None:
                minute_lookup.pop(candidate, None)
            try:
                lon_grid, lat_grid = aggregator.ensure_grid(candidate)
                if candidate != work.day_start:
                    LOGGER.warning(
                        "[region=%s] No composite at %s; using %s to initialise radar grid",
                        work.region,
                        work.day_start.isoformat(),
                        candidate.isoformat(),
                    )
                return lon_grid, lat_grid, candidate
            except FileNotFoundError:
                if auto_download and callable(download_range):
                    window_start = min(candidate, work.day_start) - timedelta(minutes=30)
                    window_end = max(candidate, work.day_start) + timedelta(minutes=30)
                    with suppress(Exception):
                        download_range(window_start, window_end)
                    if minute_lookup is not None:
                        minute_lookup.pop(candidate, None)
                    try:
                        lon_grid, lat_grid = aggregator.ensure_grid(candidate)
                        if candidate != work.day_start:
                            LOGGER.warning(
                                "[region=%s] No composite at %s; using %s to initialise radar grid",
                                work.region,
                                work.day_start.isoformat(),
                                candidate.isoformat(),
                            )
                        return lon_grid, lat_grid, candidate
                    except FileNotFoundError:
                        continue
                continue

        raise FileNotFoundError(
            f"Unable to locate any composite within ±24h of {work.day_start.isoformat()} for region {work.region}"
        )

    lon_grid, lat_grid, _ = resolve_grid_reference()
    t2 = time_module.time()
    print(f"[{work.region}] Grid resolved in {t2-t1:.2f}s")
    
    lon_bounds = (float(np.min(lon_grid)), float(np.max(lon_grid)))
    lat_bounds = (float(np.min(lat_grid)), float(np.max(lat_grid)))
    
    LOGGER.info(
        "[region=%s] Radar grid bounds: lon=%.3f~%.3f, lat=%.3f~%.3f",
        work.region,
        lon_bounds[0],
        lon_bounds[1],
        lat_bounds[0],
        lat_bounds[1],
    )

    print(f"[{work.region}] === STEP 3: Loading stations metadata ===")
    metadata = load_stations_metadata(work.stations_json)
    
    # STEP 3a: Filter cameras assigned to this region
    # Only process cameras that have this region in their xrain_regions list
    region_assigned_cameras = [
        cam for cam in work.cameras 
        if work.region in cam.xrain_regions
    ]
    
    LOGGER.info(
        "[region=%s] Cameras assigned to this region: %d / %d total",
        work.region,
        len(region_assigned_cameras),
        len(work.cameras)
    )
    
    if not region_assigned_cameras:
        LOGGER.info(
            "[region=%s] No cameras assigned to this region; skipping",
            work.region,
        )
        return []
    
    # STEP 3b: Further filter by actual radar grid boundaries
    # This double-checks that cameras are truly within radar coverage
    radar_cameras = filter_cameras_for_region(
        region_assigned_cameras,  # Use region-assigned cameras, not all cameras
        lon_bounds[0], 
        lon_bounds[1], 
        lat_bounds[0], 
        lat_bounds[1], 
        margin_deg=work.fov_margin_deg
    )
    
    LOGGER.info(
        "[region=%s] Cameras within radar bounds: %d (lon %.3f~%.3f, lat %.3f~%.3f)",
        work.region,
        len(radar_cameras),
        lon_bounds[0],
        lon_bounds[1],
        lat_bounds[0],
        lat_bounds[1],
    )
    
    if not radar_cameras:
        LOGGER.info(
            "[region=%s] No cameras intersect radar bounds; skipping region",
            work.region,
        )
        return []
    
    stations = build_station_catalog(
        metadata,
        work.jma_dir,
        lon_bounds,
        lat_bounds,
        max_stations=work.max_stations,
    )
    if not stations:
        raise RuntimeError(f"No stations available inside radar domain for region {work.region}")
    
    t3 = time_module.time()
    print(f"[{work.region}] Loaded {len(stations)} stations in {t3-t2:.2f}s")

    lon_min = min(st.lon for st in stations)
    lon_max = max(st.lon for st in stations)
    lat_min = min(st.lat for st in stations)
    lat_max = max(st.lat for st in stations)
    
    LOGGER.info(
        "[region=%s] Station-based subset: lon=%.3f~%.3f, lat=%.3f~%.3f (%d stations)",
        work.region,
        lon_min,
        lon_max,
        lat_min,
        lat_max,
        len(stations),
    )
    
    aggregator.set_subset((lon_min, lon_max), (lat_min, lat_max))

    lon_subset, lat_subset = aggregator.subset_grids()
    
    # Calculate full-resolution shape (stride=1) for upsampling
    # Extract slice bounds from aggregator
    slice_x = aggregator._slice_x
    slice_y = aggregator._slice_y
    if slice_x is None or slice_y is None:
        raise RuntimeError("Subset slices not set")
    
    # Full resolution shape (without stride)
    full_res_shape = (
        len(range(slice_y.start or 0, slice_y.stop or 0, 1)),
        len(range(slice_x.start or 0, slice_x.stop or 0, 1))
    )
    
    print(f"[{work.region}] Coarse grid shape (stride={work.grid_stride}): {lon_subset.shape}")
    print(f"[{work.region}] Full resolution shape (stride=1): {full_res_shape}")
    
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    # Further filter radar_cameras to only those within the station-based subset
    # This is a refinement to exclude cameras outside the bias-correction area
    region_cameras = filter_cameras_for_region(
        radar_cameras, lon_min, lon_max, lat_min, lat_max, margin_deg=work.fov_margin_deg
    )
    
    LOGGER.info(
        "[region=%s] %d cameras within station-based subset (lon %.3f~%.3f, lat %.3f~%.3f)",
        work.region,
        len(region_cameras),
        lon_min,
        lon_max,
        lat_min,
        lat_max,
    )
    
    if not region_cameras:
        LOGGER.info(
            "[region=%s] No cameras intersect station-based subset; skipping",
            work.region,
        )
        return []
    
    print(f"[{work.region}] === STEP 4: Building camera pixel map ===")
    t4 = time_module.time()
    
    # CRITICAL FIX: Build pixel map using FULL RESOLUTION grid (stride=1)
    # because we sample from field_full later, not from the coarse grid
    # Generate full-resolution grids within the subset bounds
    from PyXRAIN import composite
    
    # Get a reference composite to extract full-resolution grid
    lon_grid_full = None
    lat_grid_full = None
    
    try:
        # Use the same minute that was used for grid reference
        ref_minute = work.day_start
        for offset_hours in range(-24, 25):
            candidate = ref_minute + timedelta(hours=offset_hours)
            try:
                path = aggregator._ensure_minute_file(candidate)
                radar = composite(str(path), switch=False)
                lon_grid_full, lat_grid_full = radar.mesh
                break
            except:
                continue
        
        if lon_grid_full is None or lat_grid_full is None:
            raise RuntimeError("Could not load full-resolution grid")
        
        # Extract subset matching aggregator's slices
        slice_x = aggregator._slice_x
        slice_y = aggregator._slice_y
        y_start = slice_y.start or 0
        y_stop = slice_y.stop or lon_grid_full.shape[0]
        x_start = slice_x.start or 0
        x_stop = slice_x.stop or lon_grid_full.shape[1]
        
        lon_subset_full = lon_grid_full[y_start:y_stop, x_start:x_stop]
        lat_subset_full = lat_grid_full[y_start:y_stop, x_start:x_stop]
        
        LOGGER.info(
            "[region=%s] Full-resolution subset grid: shape=%s (vs coarse: %s)",
            work.region,
            lon_subset_full.shape,
            lon_subset.shape
        )
        
        camera_meta, pixel_map = build_camera_pixel_map(lon_subset_full, lat_subset_full, region_cameras)
    except Exception as exc:
        LOGGER.error("[region=%s] Failed to build full-resolution pixel map: %s", work.region, exc)
        raise
    
    if not camera_meta:
        LOGGER.warning(
            "[region=%s] No camera sampling points resolved on subset grid; skipping chunk",
            work.region,
        )
        return []
    
    t5 = time_module.time()
    print(f"[{work.region}] Built pixel map for {len(camera_meta)} camera points in {t5-t4:.2f}s")

    grid_x, grid_y = transformer.transform(lon_subset, lat_subset)
    raw_coords = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    station_lons = np.array([s.lon for s in stations], dtype=np.float64)
    station_lats = np.array([s.lat for s in stations], dtype=np.float64)
    obs_x, obs_y = transformer.transform(station_lons, station_lats)
    obs_coords = np.column_stack([obs_x, obs_y])

    raw_sampler = wrl_adjust.RawAtObs(
        obs_coords,
        raw_coords,
        nnear=work.nnear,
        stat=work.raw_stat,
    )

    min_raw_threshold = float(work.min_raw)

    results: Dict[str, List[List[str]]] = defaultdict(list)
    minute_meta_count = len(camera_meta)
    
    # Performance tracking
    timing_stats = {
        'aggregation': [],
        'ked_correction': [],
        'camera_sampling': [],
        'total_intervals': 0
    }

    window_start = work.window_start
    window_end = work.window_end
    
    # Pre-extract pixel coordinates for vectorized sampling (once per day)
    pixel_coords_list = []
    camera_meta_mapping = []
    for meta in camera_meta:
        key = (meta.camera_id, meta.point_id)
        coords = pixel_map.get(key)
        if coords is not None:
            pixel_coords_list.append(coords)
            camera_meta_mapping.append(meta)

    def in_daily_window(moment: datetime) -> bool:
        if window_start is None and window_end is None:
            return True
        current = moment.time()
        if window_start is not None and window_end is not None and window_end <= window_start:
            if current >= window_start or current <= window_end:
                return True
            return False
        if window_start is not None and current < window_start:
            return False
        if window_end is not None and current > window_end:
            return False
        return True

    LOGGER.info("[region=%s] === STEP 5: Processing 10-minute intervals ===", work.region)
    interval_count = 0
    for end_time in daterange(work.day_start, work.day_end, timedelta(minutes=10)):
        if not in_daily_window(end_time):
            continue
        
        interval_count += 1
        if interval_count == 1 or interval_count % 10 == 0:
            print(f"[{work.region}] Processing interval #{interval_count}: {end_time.isoformat()}")
        
        timing_stats['total_intervals'] += 1
        interval_start = time_module.time()
        
        # 1. XRAIN aggregation
        agg_start = time_module.time()
        accum, _, _ = aggregator.aggregate_interval(end_time)
        agg_time = time_module.time() - agg_start
        timing_stats['aggregation'].append(agg_time)
        
        grid_shape = accum.shape
        raw_flat = accum.ravel()

        obs_values = np.array([st.rainfall.get(end_time, math.nan) for st in stations], dtype=np.float32)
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
        
        # 2. wradlib KED correction
        ked_start = time_module.time()
        if ix_valid.size >= work.min_gauges:
            raw_valid = raw_at_obs[ix_valid]
            obs_valid = obs_values[ix_valid]
            safe_mask = np.isfinite(raw_valid) & (np.abs(raw_valid) >= min_raw_threshold)
            if np.count_nonzero(safe_mask) < work.min_gauges:
                safe_mask = np.isfinite(raw_valid)
            safe_ix = ix_valid[safe_mask]
            if safe_ix.size >= work.min_gauges:
                raw_safe = raw_at_obs[safe_ix]
                obs_safe = obs_values[safe_ix]
                epsilon = (obs_safe - raw_safe) / (raw_safe ** 2 + 1.0)
                delta = ((obs_safe - epsilon) / raw_safe) - 1.0

                src_drift = raw_safe.astype(np.float64, copy=False)
                trg_drift = raw_flat.astype(np.float64, copy=True)

                finite_mask = (
                    np.isfinite(epsilon)
                    & np.isfinite(delta)
                    & np.isfinite(src_drift)
                )
                if np.count_nonzero(finite_mask) < work.min_gauges:
                    finite_mask = np.isfinite(epsilon) & np.isfinite(delta)
                if np.count_nonzero(finite_mask) < work.min_gauges:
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
                    if safe_ix.size < work.min_gauges:
                        raise RuntimeError("Not enough finite gauge pairs after filtering")
                    epsilon = epsilon.astype(np.float32, copy=False)
                    delta = delta.astype(np.float32, copy=False)
                    
                    # Use GPU-accelerated KED if available, otherwise optimized CPU version
                    use_gpu_ked = work.use_gpu and GPU_AVAILABLE
                    
                    if use_gpu_ked:
                        try:
                            ip_epsilon, ip_delta = ked_correction_gpu(
                                obs_coords[safe_ix],
                                raw_coords,
                                epsilon,
                                delta,
                                src_drift,
                                trg_drift,
                                nnearest=work.ked_nnear,
                            )
                        except Exception as gpu_exc:
                            warnings.warn(
                                f"GPU KED failed: {gpu_exc}; falling back to CPU",
                                RuntimeWarning,
                            )
                            use_gpu_ked = False
                    
                    if not use_gpu_ked:
                        # Optimized CPU version with vectorized operations
                        ip_epsilon, ip_delta = ked_correction_cpu_optimized(
                            obs_coords[safe_ix],
                            raw_coords,
                            epsilon,
                            delta,
                            src_drift,
                            trg_drift,
                            nnearest=work.ked_nnear,
                        )
                    
                    # Guard A: Clip interpolated coefficients to robust ranges before applying
                    ip_epsilon = np.clip(ip_epsilon, -GUARD_ADD_ABSMAX_MM10, GUARD_ADD_ABSMAX_MM10)
                    ip_delta = np.clip(ip_delta, GUARD_MUL_MIN - 1.0, GUARD_MUL_MAX - 1.0)

                    additive_field = ip_epsilon.reshape(grid_shape).astype(np.float32)
                    multiplicative_field = (1.0 + ip_delta).reshape(grid_shape).astype(np.float32)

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

        ked_time = time_module.time() - ked_start
        timing_stats['ked_correction'].append(ked_time)
        
        # Log KED performance periodically
        if interval_count == 1 or interval_count % 50 == 0:
            ked_mode = "GPU" if (work.use_gpu and GPU_AVAILABLE) else "CPU"
            avg_ked = np.mean(timing_stats['ked_correction'])
            LOGGER.info(
                "[region=%s] KED correction (%s): interval #%d, avg_time=%.3fs",
                work.region,
                ked_mode,
                interval_count,
                avg_ked,
            )

        # Upsample correction fields from coarse grid to full resolution (GPU-accelerated if enabled)
        # NOTE: Only upsample if we need full-field visualization or debugging
        # For production, we apply correction only at camera points for efficiency
        
        # 3. Camera sampling with direct correction application
        sampling_start = time_module.time()

        minute_sources = aggregator.last_minute_sources
        imputed_set = set(aggregator.last_imputed_minutes)
        gpv_set = set(aggregator.last_gpv_minutes)

        interval_minutes = aggregator._interval_minutes(end_time)

        for minute in interval_minutes:
            # Load full-resolution minute field
            field_full = aggregator.get_full_resolution_minute(minute)
            if field_full is None:
                raw_samples = [float("nan")] * minute_meta_count
                corrected_samples = [float("nan")] * minute_meta_count
            else:
                # Ensure shape matches
                if field_full.shape != full_res_shape:
                    warnings.warn(
                        f"Minute field shape {field_full.shape} != expected {full_res_shape}; skipping",
                        RuntimeWarning
                    )
                    raw_samples = [float("nan")] * minute_meta_count
                    corrected_samples = [float("nan")] * minute_meta_count
                else:
                    minute_mm_per_min = field_full.astype(np.float32, copy=False)
                    minute_mm10 = minute_mm_per_min * 10.0
                    raw_mmh_field = minute_mm_per_min * 60.0
                    
                    # OPTIMIZATION: Apply correction only at camera points, not full grid
                    # This avoids computing ~1M corrections when we only need ~400 points
                    if pixel_coords_list:
                        # Sample raw values at camera points
                        sampling_func = sample_all_cameras_gpu if work.use_gpu else sample_all_cameras_vectorized
                        raw_samples_vec = sampling_func(
                            raw_mmh_field, pixel_coords_list, CAMERA_THRESHOLD_MM
                        )
                        
                        # Sample raw values (mm per 10 minutes) for correction
                        raw_mm10_samples = sampling_func(
                            minute_mm10, pixel_coords_list, threshold=0.0  # No threshold for intermediate
                        )
                        
                        # Sample correction coefficients at camera points using bilinear interpolation
                        # This is much cheaper than upsampling full field first
                        corrected_samples_vec = apply_correction_at_points(
                            raw_mm10_samples,
                            pixel_coords_list,
                            additive_field,
                            multiplicative_field,
                            lon_subset,
                            lat_subset,
                            full_res_shape,
                            threshold=CAMERA_THRESHOLD_MM
                        )
                        
                        # Map back to full camera_meta list
                        raw_samples = [float("nan")] * minute_meta_count
                        corrected_samples = [float("nan")] * minute_meta_count
                        vec_idx = 0
                        for idx, meta in enumerate(camera_meta):
                            if meta in camera_meta_mapping:
                                raw_samples[idx] = float(raw_samples_vec[vec_idx])
                                corrected_samples[idx] = float(corrected_samples_vec[vec_idx])
                                vec_idx += 1
                    else:
                        raw_samples = [float("nan")] * minute_meta_count
                        corrected_samples = [float("nan")] * minute_meta_count

            source = minute_sources.get(minute, "missing")
            imputed_flag = "1" if minute in imputed_set else "0"
            gpv_flag = "1" if minute in gpv_set else "0"

            for idx, meta in enumerate(camera_meta):
                raw_val = raw_samples[idx]
                corrected_val = corrected_samples[idx]
                results[meta.camera_id].append(
                    [
                        minute.isoformat(),
                        work.region,
                        meta.camera_id,
                        meta.location,
                        meta.point_id,
                        f"{meta.lat:.6f}",
                        f"{meta.lon:.6f}",
                        f"{raw_val:.3f}" if np.isfinite(raw_val) else "",
                        f"{corrected_val:.3f}" if np.isfinite(corrected_val) else "",
                        source,
                        imputed_flag,
                        gpv_flag,
                    ]
                )
        
        sampling_time = time_module.time() - sampling_start
        timing_stats['camera_sampling'].append(sampling_time)
        
        # Clear the full-resolution cache for this interval to free memory
        # Keep cache only for next interval's potential overlap
        aggregator.clear_minute_cache()

    LOGGER.info("[region=%s] === STEP 6: Writing output files ===", work.region)
    t_write_start = time_module.time()

    # Log performance statistics
    if timing_stats['total_intervals'] > 0:
        avg_agg = np.mean(timing_stats['aggregation'])
        avg_ked = np.mean(timing_stats['ked_correction'])
        avg_sampling = np.mean(timing_stats['camera_sampling'])
        total_per_interval = avg_agg + avg_ked + avg_sampling
        
        print(f"[{work.region}] === PERFORMANCE SUMMARY ===")
        print(f"[{work.region}] Total intervals processed: {timing_stats['total_intervals']}")
        print(f"[{work.region}] Average XRAIN aggregation: {avg_agg:.2f}s per interval")
        print(f"[{work.region}] Average wradlib correction: {avg_ked:.2f}s per interval")
        print(f"[{work.region}] Average camera sampling: {avg_sampling:.2f}s per interval")
        print(f"[{work.region}] Average total: {total_per_interval:.2f}s per interval")
        
        LOGGER.info(
            "[region=%s] Performance stats (n=%d intervals): "
            "aggregation=%.2fs, wradlib=%.2fs, sampling=%.2fs, total=%.2fs per interval",
            work.region,
            timing_stats['total_intervals'],
            avg_agg,
            avg_ked,
            avg_sampling,
            total_per_interval
        )

    chunk_dir = work.output_dir / "chunks" / work.region
    chunk_dir.mkdir(parents=True, exist_ok=True)

    header = [
        "timestamp",
        "region",
        "camera_id",
        "location",
        "point_id",
        "point_lat",
        "point_lon",
        "raw_mmh",
        "corrected_mmh",
        "minute_source",
        "imputed",
        "gpv",
    ]

    chunk_paths: List[Tuple[str, Path]] = []
    day_tag = work.day_start.strftime("%Y%m%d")
    for camera_id, rows in results.items():
        if not rows:
            continue
        rows.sort(key=lambda r: r[0])
        path = chunk_dir / f"camera_{camera_id}_{day_tag}.csv"
        new_file = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            if new_file:
                writer.writerow(header)
            writer.writerows(rows)
        chunk_paths.append((camera_id, path))

    t_write_end = time_module.time()
    LOGGER.info("[region=%s] Wrote %d camera files in %.2fs", work.region, len(chunk_paths), t_write_end - t_write_start)
    
    total_time = t_write_end - t0
    LOGGER.info("[region=%s] === TOTAL CHUNK TIME: %.2fs ===", work.region, total_time)
    
    # Log performance statistics
    if timing_stats['total_intervals'] > 0:
        agg_times = timing_stats['aggregation']
        ked_times = timing_stats['ked_correction']
        sample_times = timing_stats['camera_sampling']
        
        LOGGER.info(
            "[region=%s] Performance breakdown: "
            "aggregation=%.2fs (%.1f%%), "
            "KED_correction=%.2fs (%.1f%%), "
            "camera_sampling=%.2fs (%.1f%%), "
            "write=%.2fs, total=%.2fs",
            work.region,
            sum(agg_times),
            100 * sum(agg_times) / total_time,
            sum(ked_times),
            100 * sum(ked_times) / total_time,
            sum(sample_times),
            100 * sum(sample_times) / total_time,
            t_write_end - t_write_start,
            total_time,
        )

    LOGGER.info(
        "[region=%s] Completed chunk %s -> %s (%d cameras, %d outputs)",
        work.region,
        work.day_start.isoformat(),
        work.day_end.isoformat(),
        len(results),
        len(chunk_paths),
    )
    return chunk_paths


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------


def merge_chunk_outputs(camera_chunks: Dict[str, List[Path]], output_dir: Path) -> None:
    final_dir = output_dir / "camera_timeseries"
    final_dir.mkdir(parents=True, exist_ok=True)

    header = [
        "timestamp",
        "region",
        "camera_id",
        "location",
        "point_id",
        "point_lat",
        "point_lon",
        "raw_mmh",
        "corrected_mmh",
        "minute_source",
        "imputed",
        "gpv",
    ]

    for camera_id, chunks in sorted(camera_chunks.items()):
        if not chunks:
            continue
        # Filter out non-existent chunk files
        existing_chunks = [p for p in chunks if p.exists()]
        if not existing_chunks:
            continue
        existing_chunks = sorted(existing_chunks, key=lambda p: p.name)
        final_path = final_dir / f"camera_{camera_id}.csv"
        with final_path.open("w", encoding="utf-8", newline="") as out_fh:
            writer = csv.writer(out_fh)
            writer.writerow(header)
            for chunk_path in existing_chunks:
                with chunk_path.open("r", encoding="utf-8", newline="") as in_fh:
                    reader = csv.reader(in_fh)
                    chunk_header = next(reader, None)
                    if chunk_header is None:
                        continue
                    for row in reader:
                        writer.writerow(row)
                chunk_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract wradlib-corrected minute rainfall at camera sampling points",
    )
    parser.add_argument("--regions", nargs="+", required=True, help="Region codes (e.g., KANTO001 KANTO002)")
    parser.add_argument("--xrain-root", type=Path, required=True, help="Directory containing data_part_*.tar archives")
    parser.add_argument("--jma-dir", type=Path, required=True, help="Directory with 10-minute AMeDAS CSV files")
    parser.add_argument("--stations-json", type=Path, required=True, help="Station metadata JSON path")
    parser.add_argument("--camera-csv", type=Path, default=Path("xrain/livecam_with_amedas_onehot_regions.csv"),
                       help="Camera CSV with xrain_regions column")
    parser.add_argument("--start", type=parse_iso8601, required=True, help="Start timestamp (inclusive)")
    parser.add_argument("--end", type=parse_iso8601, required=True, help="End timestamp (exclusive)")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/camera_wradlib_corrected"))
    parser.add_argument("--cache-dir", type=Path, default=Path("analysis/xrain_cache"))
    parser.add_argument(
        "--daily-window-start",
        type=parse_hhmm,
        default=None,
        help="Lower bound (inclusive HH:MM) for processing each day",
    )
    parser.add_argument(
        "--daily-window-end",
        type=parse_hhmm,
        default=None,
        help="Upper bound (inclusive HH:MM) for processing each day",
    )
    parser.add_argument("--gpv-cache-dir", type=Path, default=Path("analysis/gpv_cache"))
    parser.add_argument("--gpv-disable", action="store_true")
    parser.add_argument("--gpv-keep-tar", action="store_true")
    parser.add_argument("--wgrib2-path", default="")
    parser.add_argument("--grid-stride", type=int, default=6)
    parser.add_argument("--min-minutes", type=int, default=6)
    parser.add_argument("--min-gauges", type=int, default=3)
    parser.add_argument("--nnear", type=int, default=6)
    parser.add_argument("--raw-stat", choices=["mean", "median", "best"], default="median")
    parser.add_argument("--ked-nnear", type=int, default=12)
    parser.add_argument("--ked-cov", default="1.0 Exp(10000.)")
    parser.add_argument("--min-raw", type=float, default=0.0, help="Minimum absolute radar value for coefficient estimation (0.0 = use all data)")
    parser.add_argument("--max-stations", type=int, default=0)
    parser.add_argument("--fov-degrees", type=float, default=60.0)
    parser.add_argument("--fov-upper-km", type=float, default=2.0)
    parser.add_argument("--fov-lower-km", type=float, default=8.0)
    parser.add_argument("--fov-inset-top-km", type=float, default=0.5)
    parser.add_argument("--fov-inset-bottom-km", type=float, default=0.5)
    parser.add_argument("--fov-horizontal-scale", type=float, default=0.6)
    parser.add_argument("--fov-margin-deg", type=float, default=0.2, help="Margin added to region bounds when matching cameras")
    parser.add_argument("--download-netrc", type=Path, default=Path("analysis/.netrc"))
    parser.add_argument("--download-chunk", type=int, default=180)
    parser.add_argument("--no-auto-download", dest="auto_download", action="store_false")
    parser.set_defaults(auto_download=True)
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers for processing region-day chunks")
    parser.add_argument("--use-gpu", action="store_true", help="Enable GPU acceleration for sampling and upsampling (requires CuPy)")
    parser.add_argument("--prefetch-workers", type=int, default=2, help="Number of threads for parallel data prefetching (0 to disable)")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.start >= args.end:
        raise ValueError("--start must be earlier than --end")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    ensure_directory(args.output_dir)

    if args.download_chunk <= 0:
        warnings.warn(
            f"Invalid --download-chunk value {args.download_chunk}; falling back to 120",
            RuntimeWarning,
        )
        args.download_chunk = 120

    if args.auto_download:
        if args.download_netrc and not args.download_netrc.exists():
            warnings.warn(
                f"XRAIN netrc file not found at {args.download_netrc}; disabling auto-download.",
                RuntimeWarning,
            )
            args.auto_download = False
            args.download_netrc = None

    cameras = load_camera_definitions(
        args.camera_csv,
        fov_deg=args.fov_degrees,
        upper_distance_km=args.fov_upper_km,
        lower_distance_km=args.fov_lower_km,
        radial_inset_top_km=args.fov_inset_top_km,
        radial_inset_bottom_km=args.fov_inset_bottom_km,
        horizontal_scale=args.fov_horizontal_scale,
    )

    max_stations = args.max_stations if args.max_stations > 0 else None

    # Pre-build file existence index to avoid repeated filesystem scans
    LOGGER.info(
        "Building XRAIN file index for regions=%s, date range=%s to %s",
        args.regions,
        args.start.strftime("%Y-%m-%d"),
        args.end.strftime("%Y-%m-%d"),
    )
    # Use cache directory for scanning (e.g., xrain_cache/XRAIN/composite_cx)
    xrain_cache_root = args.cache_dir / "XRAIN" / "composite_cx"
    xrain_file_index = scan_xrain_files(
        xrain_cache_root, args.regions, args.start, args.end
    )
    LOGGER.info("File index built with %d entries", len(xrain_file_index))

    tasks: List[WorkItem] = []
    for region in args.regions:
        for day_start, day_end in chunk_timerange_by_day(args.start, args.end):
            tasks.append(
                WorkItem(
                    region=region,
                    day_start=day_start,
                    day_end=day_end,
                    xrain_root=args.xrain_root,
                    cache_dir=args.cache_dir,
                    grid_stride=args.grid_stride,
                    min_minutes=args.min_minutes,
                    auto_download=args.auto_download,
                    download_netrc=args.download_netrc if args.auto_download else None,
                    download_chunk=args.download_chunk,
                    gpv_cache_dir=args.gpv_cache_dir,
                    gpv_disable=args.gpv_disable,
                    gpv_keep_tar=args.gpv_keep_tar,
                    wgrib2_path=args.wgrib2_path or None,
                    jma_dir=args.jma_dir,
                    stations_json=args.stations_json,
                    min_gauges=args.min_gauges,
                    nnear=args.nnear,
                    raw_stat=args.raw_stat,
                    ked_nnear=args.ked_nnear,
                    ked_cov=args.ked_cov,
                    min_raw=args.min_raw,
                    max_stations=max_stations,
                    cameras=cameras,
                    fov_margin_deg=args.fov_margin_deg,
                    output_dir=args.output_dir,
                    window_start=args.daily_window_start,
                    window_end=args.daily_window_end,
                    use_gpu=args.use_gpu,
                    prefetch_workers=args.prefetch_workers,
                    xrain_file_index=xrain_file_index,
                )
            )

    LOGGER.info(
        "Prepared %d region-day chunks across %d regions (workers=%d, gpu=%s, prefetch=%d)",
        len(tasks),
        len(args.regions),
        args.workers,
        args.use_gpu,
        args.prefetch_workers,
    )

    camera_chunks: Dict[str, List[Path]] = defaultdict(list)
    total_tasks = len(tasks)
    completed_tasks = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(process_region_day, task): task for task in tasks}
        for future in as_completed(future_map):
            task = future_map[future]
            try:
                chunk_paths = future.result()
                completed_tasks += 1
                progress_pct = (completed_tasks / total_tasks) * 100
                LOGGER.info(
                    "[%d/%d = %.1f%%] Completed: region=%s day=%s",
                    completed_tasks,
                    total_tasks,
                    progress_pct,
                    task.region,
                    task.day_start.strftime("%Y-%m-%d"),
                )
            except Exception:
                LOGGER.exception(
                    "Chunk failed for region=%s day=%s-%s",
                    task.region,
                    task.day_start.isoformat(),
                    task.day_end.isoformat(),
                )
                raise
            for camera_id, path in chunk_paths:
                camera_chunks[camera_id].append(path)

    LOGGER.info("Merging chunk outputs into per-camera files")
    merge_chunk_outputs(camera_chunks, args.output_dir)
    LOGGER.info("Processing complete; outputs stored under %s", args.output_dir)


if __name__ == "__main__":
    main()

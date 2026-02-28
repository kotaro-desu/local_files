#!/usr/bin/env python3
"""Fallback loader for national composite radar GPV data.

This module provides :class:`NationalCompositeFetcher`, which downloads and
caches the 1 km / 5-minute national composite radar GPV fields published by the
Kyoto University RISH database. The data are used to backfill missing XRAIN
composites when outages exceed the interpolation window handled by pySTEPS.

The implementation intentionally downloads only the timestamps requested by the
caller. Downloaded tar archives and extracted GRIB2 payloads are cached on disk
so repeated runs reuse the previous results. The class currently relies on an
external ``wgrib2`` executable to convert GRIB2 messages into a raw float32 grid
that can be consumed by NumPy.

Usage example::

    fetcher = NationalCompositeFetcher(Path("analysis/gpv_cache"))
    field_mm_per_min = fetcher.get_minute_field(target_dt, lon_subset, lat_subset)

The returned array matches the shape of ``lon_subset``/``lat_subset`` and
contains rainfall depth in ``mm`` per minute.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

import contextlib

import numpy as np

__all__ = ["NationalCompositeFetcher", "floor_to_5min"]


BASE_URL = "http://database.rish.kyoto-u.ac.jp/arch/jmadata/data/jma-radar/synthetic/original"
GRID_SHAPE = (3360, 2560)
LAT_MAX = 48.0
LAT_MIN = 20.0
LON_MIN = 118.0
LON_MAX = 150.0
LAT_SPAN = LAT_MAX - LAT_MIN
LON_SPAN = LON_MAX - LON_MIN
LAT_STEP = LAT_SPAN / GRID_SHAPE[0]
LON_STEP = LON_SPAN / GRID_SHAPE[1]

FIVE_MINUTES = timedelta(minutes=5)


def floor_to_5min(dt: datetime) -> datetime:
    """Round ``dt`` down to the nearest 5-minute boundary."""
    floored_minute = (dt.minute // 5) * 5
    return dt.replace(minute=floored_minute, second=0, microsecond=0)


@dataclass
class DownloadStats:
    downloaded: bool = False
    extracted: bool = False
    converted: bool = False


class NationalCompositeFetcher:
    """Handle on-demand retrieval and caching of national composite radar data."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        wgrib2_path: Optional[str] = None,
        keep_tar: bool = False,
        request_timeout: int = 60,
    ) -> None:
        self.cache_dir = cache_dir
        self.tar_dir = cache_dir / "tar"
        self.bin_dir = cache_dir / "grib"
        self.keep_tar = keep_tar
        self.request_timeout = request_timeout
        self._wgrib2_path = wgrib2_path or shutil.which("wgrib2")
        self._field_cache: Dict[datetime, np.ndarray] = {}
        self._stats: Dict[datetime, DownloadStats] = {}

        for path in (self.cache_dir, self.tar_dir, self.bin_dir):
            path.mkdir(parents=True, exist_ok=True)

        if self._wgrib2_path is None:
            raise RuntimeError(
                "wgrib2 executable not found in PATH. Install wgrib2 or provide its path "
                "via the wgrib2_path argument."
            )

    # ------------------------------------------------------------------
    # Public API

    @property
    def wgrib2_path(self) -> str:
        return self._wgrib2_path  # type: ignore[return-value]

    def get_minute_field(self, minute: datetime, lon_subset: np.ndarray, lat_subset: np.ndarray) -> np.ndarray:
        """Return rainfall depth (mm/min) for the given minute.

        Parameters
        ----------
        minute:
            Timestamp of the missing minute to backfill.
        lon_subset, lat_subset:
            Arrays describing the radar grid subset where values are needed.

        Returns
        -------
        np.ndarray
            Rainfall depth in millimetres per minute on the requested subset.
        """

        base_time = floor_to_5min(minute)
        field_mm_per_hr = self._load_field(base_time)
        subset = self._extract_subset(field_mm_per_hr, lon_subset, lat_subset)
        with np.errstate(invalid="ignore"):
            subset_mm_per_min = subset / 60.0
        return subset_mm_per_min.astype(np.float32, copy=False)

    def stats(self, minute: datetime) -> Optional[DownloadStats]:
        """Return download statistics for ``minute`` if available."""
        base_time = floor_to_5min(minute)
        return self._stats.get(base_time)

    def ensure_base_time(self, base_time: datetime) -> Path:
        """Ensure the GPV GRIB2 payload for ``base_time`` is cached locally.

        Parameters
        ----------
        base_time:
            Timestamp aligned (or to be aligned) to a 5-minute boundary.

        Returns
        -------
        pathlib.Path
            Path to the cached GRIB2 payload on disk.
        """

        aligned = floor_to_5min(base_time)
        return self._ensure_grib(aligned)

    # ------------------------------------------------------------------
    # Internal helpers

    def _load_field(self, base_time: datetime) -> np.ndarray:
        cached = self._field_cache.get(base_time)
        if cached is not None:
            return cached

        grib_path = self._ensure_grib(base_time)
        arr = self._grib_to_array(grib_path, base_time)
        self._field_cache[base_time] = arr
        return arr

    def _ensure_grib(self, base_time: datetime) -> Path:
        timestamp = base_time.strftime("%Y%m%d%H%M%S")
        year_dir = self.bin_dir / base_time.strftime("%Y")
        year_dir.mkdir(parents=True, exist_ok=True)
        filename = f"Z__C_RJTD_{timestamp}_RDR_JMAGPV_Ggis1km_Prr10lv_ANAL_grib2.bin"
        target_path = year_dir / filename
        if target_path.exists():
            return target_path

        tar_path = self._ensure_tar(base_time)
        with tarfile.open(tar_path, "r") as tar:
            members = [m for m in tar.getmembers() if "Ggis1km" in m.name and m.name.endswith(".bin")]
            if not members:
                raise FileNotFoundError(f"GRIB2 member not found in archive: {tar_path}")
            member = members[0]
            extracted_path = target_path
            extracted_path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, extracted_path.open("wb") as dst:
                if src is None:
                    raise RuntimeError(f"Failed to extract member {member.name} from {tar_path}")
                shutil.copyfileobj(src, dst)
        if not self.keep_tar:
            with contextlib.suppress(FileNotFoundError):
                tar_path.unlink()
        stats = self._stats.setdefault(base_time, DownloadStats())
        stats.extracted = True
        return target_path

    def _ensure_tar(self, base_time: datetime) -> Path:
        timestamp = base_time.strftime("%Y%m%d%H%M%S")
        year_dir = self.tar_dir / base_time.strftime("%Y")
        year_dir.mkdir(parents=True, exist_ok=True)
        tar_filename = f"Z__C_RJTD_{timestamp}_RDR_JMAGPV__grib2.tar"
        target_path = year_dir / tar_filename
        if target_path.exists():
            return target_path

        url = f"{BASE_URL}/{base_time:%Y/%m/%d}/{tar_filename}"
        try:
            with urllib.request.urlopen(url, timeout=self.request_timeout) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status} for {url}")
                with tempfile.NamedTemporaryFile("wb", delete=False, dir=str(year_dir)) as tmp:
                    shutil.copyfileobj(response, tmp)
                    tmp_path = Path(tmp.name)
        except urllib.error.HTTPError as exc:
            raise FileNotFoundError(f"Failed to download {url}: HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(f"Failed to reach {url}: {exc.reason}") from exc

        os.replace(tmp_path, target_path)
        stats = self._stats.setdefault(base_time, DownloadStats())
        stats.downloaded = True
        return target_path

    def _grib_to_array(self, grib_path: Path, base_time: datetime) -> np.ndarray:
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            cmd = [self.wgrib2_path, str(grib_path), "-order", "we:ns", "-no_header", "-bin", str(tmp_path)]
            result = subprocess.run(cmd, check=False, capture_output=True)
            if result.returncode != 0:
                stderr = result.stderr.decode("utf-8", errors="ignore")
                raise RuntimeError(f"wgrib2 failed ({result.returncode}): {stderr}")
            data = np.fromfile(tmp_path, dtype="<f4")
            expected_size = GRID_SHAPE[0] * GRID_SHAPE[1]
            if data.size != expected_size:
                raise ValueError(
                    f"Unexpected data size {data.size} from {grib_path}; expected {expected_size}"
                )
            array = data.reshape(GRID_SHAPE)
            stats = self._stats.setdefault(base_time, DownloadStats())
            stats.converted = True
            return array
        finally:
            tmp_path.unlink(missing_ok=True)

    def _extract_subset(self, field: np.ndarray, lon_subset: np.ndarray, lat_subset: np.ndarray) -> np.ndarray:
        if lon_subset.shape != lat_subset.shape:
            raise ValueError("Longitude and latitude subsets must share the same shape")

        result = np.full(lon_subset.shape, np.nan, dtype=np.float32)

        # Compute fractional row/column indices within the GPV grid.
        row = (LAT_MAX - lat_subset) / LAT_STEP
        col = (lon_subset - LON_MIN) / LON_STEP

        valid = (
            np.isfinite(row)
            & np.isfinite(col)
            & (row >= 0)
            & (row <= GRID_SHAPE[0] - 1)
            & (col >= 0)
            & (col <= GRID_SHAPE[1] - 1)
        )
        if not np.any(valid):
            return result

        row = np.clip(row, 0, GRID_SHAPE[0] - 1)
        col = np.clip(col, 0, GRID_SHAPE[1] - 1)

        r0 = np.floor(row).astype(np.int64)
        c0 = np.floor(col).astype(np.int64)
        r1 = np.clip(r0 + 1, 0, GRID_SHAPE[0] - 1)
        c1 = np.clip(c0 + 1, 0, GRID_SHAPE[1] - 1)

        fr = row - r0
        fc = col - c0

        v00 = field[r0, c0]
        v10 = field[r1, c0]
        v01 = field[r0, c1]
        v11 = field[r1, c1]

        interp = (1 - fr) * ((1 - fc) * v00 + fc * v01) + fr * ((1 - fc) * v10 + fc * v11)
        result[valid] = interp[valid]
        return result
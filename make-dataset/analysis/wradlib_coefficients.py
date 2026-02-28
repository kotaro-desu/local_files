"""Utilities for loading wradlib coefficient grids saved by run_wradlib_correction.

The coefficient NPZ files produced by ``analysis/run_wradlib_correction.py``
contain multiplicative and additive grids alongside metadata describing the
subset of the radar domain that was corrected. This module provides a small
helper to index those files and expose them as Python objects that can be
reused by other pipelines (e.g. camera rainfall extraction).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


_FILENAME_RE = re.compile(r"coeff_(\d{4}-\d{2}-\d{2}T\d{2}-\d{2})\.npz$")
_ISO_COMPACT = "%Y-%m-%dT%H-%M"


@dataclass
class CoefficientField:
    """Container for a single 10-minute coefficient grid."""

    end_time: datetime
    multiplicative: np.ndarray
    additive: np.ndarray
    lon_subset: Optional[np.ndarray]
    lat_subset: Optional[np.ndarray]
    used_station_indices: Tuple[int, ...]
    metadata: Dict[str, object]


class CoefficientStore:
    """Index and load wradlib coefficient grids for a given region."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._file_map: Dict[datetime, Path] = {}
        self._cache: Dict[datetime, CoefficientField] = {}
        self._scan(root)

    # ------------------------------------------------------------------
    # public API

    def available_times(self) -> Iterable[datetime]:
        return sorted(self._file_map.keys())

    def has(self, end_time: datetime) -> bool:
        return end_time in self._file_map

    def fetch(self, end_time: datetime) -> Optional[CoefficientField]:
        field = self._cache.get(end_time)
        if field is not None:
            return field
        path = self._file_map.get(end_time)
        if path is None:
            return None
        field = self._load_file(path, end_time)
        self._cache[end_time] = field
        return field

    def peek_reference(self) -> Optional[CoefficientField]:
        for end_time in self.available_times():
            return self.fetch(end_time)
        return None

    # ------------------------------------------------------------------
    # internal helpers

    def _scan(self, root: Path) -> None:
        if not root.exists():
            raise FileNotFoundError(f"Coefficient directory not found: {root}")
        for path in sorted(root.glob("coeff_*.npz")):
            match = _FILENAME_RE.match(path.name)
            if not match:
                continue
            dt = datetime.strptime(match.group(1), _ISO_COMPACT)
            self._file_map[dt] = path

        if not self._file_map:
            raise FileNotFoundError(
                f"No coefficient files found under {root}. Expected names like coeff_YYYY-MM-DDTHH-MM.npz"
            )

    @staticmethod
    def _load_file(path: Path, end_time: datetime) -> CoefficientField:
        with np.load(path, allow_pickle=False) as data:
            multiplicative = np.asarray(data["multiplicative"], dtype=np.float32)
            additive = np.asarray(data["additive"], dtype=np.float32)
            lon_subset = None
            lat_subset = None
            if "lon_subset" in data and "lat_subset" in data:
                lon_subset = np.asarray(data["lon_subset"], dtype=np.float64)
                lat_subset = np.asarray(data["lat_subset"], dtype=np.float64)

            used_indices: Tuple[int, ...]
            if "ix" in data:
                used_indices = tuple(int(x) for x in np.asarray(data["ix"]).ravel().tolist())
            else:
                used_indices = ()

            metadata: Dict[str, object] = {
                "grid_stride": int(data["grid_stride"]) if "grid_stride" in data else None,
                "region": None,
            }
            if "region" in data:
                region_arr = data["region"]
                if region_arr.size > 0:
                    metadata["region"] = str(region_arr.reshape(-1)[0])

        return CoefficientField(
            end_time=end_time,
            multiplicative=multiplicative,
            additive=additive,
            lon_subset=lon_subset,
            lat_subset=lat_subset,
            used_station_indices=used_indices,
            metadata=metadata,
        )


__all__ = ["CoefficientField", "CoefficientStore"]

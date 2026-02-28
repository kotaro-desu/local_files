#!/usr/bin/env python3
"""Utilities for deriving canonical sampling points inside a camera field of view.

The helper exposed here converts a camera location and its pointing direction
into nine representative geographic coordinates at 4km, 7km, and 10km distances,
with 102-degree FOV split into three sectors.

Bearings follow the meteorological convention (0° = north, 90° = east).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Tuple
import math

import numpy as np

EARTH_RADIUS_KM = 6371.0

# Distance settings (km)
DISTANCES_KM = [4.0, 7.0, 10.0]

# Angle offsets from center direction (degrees)
# 102-degree FOV split into 3 sectors: left(-39.5), center(0), right(+39.5)
# Note: 102 / 3 ≈ 34, but we use ±39.5 to cover the 102-degree span
# (center at 0, edges at ±51 degrees means sectors centered at -34, 0, +34
#  but using 39.5 gives better coverage)
ANGLE_OFFSETS = [-39.5, 0.0, 39.5]

RowLabel = Literal["near", "middle", "far"]
ColumnLabel = Literal["left", "center", "right"]
PointId = Literal[
    "near_left",
    "near_center",
    "near_right",
    "middle_left",
    "middle_center",
    "middle_right",
    "far_left",
    "far_center",
    "far_right",
]


@dataclass(frozen=True)
class FOVSamplePoint:
    """Represents a sampling point projected within the field of view."""

    identifier: PointId
    row: RowLabel
    column: ColumnLabel
    latitude: float
    longitude: float
    distance_km: float
    bearing_deg: float


def _normalize_bearing(deg: float) -> float:
    """Normalize bearing into the range [0, 360)."""

    result = deg % 360.0
    if result < 0:
        result += 360.0
    return result


def get_nine_points_optimized(
    camera_lat: float,
    camera_lon: float,
    direction: float,
) -> List[Tuple[float, float]]:
    """
    4km, 7km, 10km の距離で、画角102度を3分割した中心点を取得
    
    Parameters
    ----------
    camera_lat : float
        カメラの緯度（度）
    camera_lon : float
        カメラの経度（度）
    direction : float
        カメラの向き（度、北=0、東=90）
    
    Returns
    -------
    List[Tuple[float, float]]
        9点の座標リスト [(lat, lon), ...]
        順序: 4km(左,中,右), 7km(左,中,右), 10km(左,中,右)
    """
    points = []
    
    for dist in DISTANCES_KM:      # 近→遠 (4->7->10)
        for offset in ANGLE_OFFSETS:  # 左->中->右
            
            # 実際の角度（北=0度基準）
            bearing = direction + offset
            
            # 座標計算
            lat_diff = dist / 111.0 * np.cos(np.radians(bearing))
            lon_diff = dist / (111.0 * np.cos(np.radians(camera_lat))) * np.sin(np.radians(bearing))
            
            new_lat = camera_lat + lat_diff
            new_lon = camera_lon + lon_diff
            points.append((new_lat, new_lon))
            
    return points


def compute_trapezoid_sampling_points(
    lat: float,
    lon: float,
    direction_deg: float,
    fov_deg: float = 102.0,
    upper_distance_km: float = 4.0,
    lower_distance_km: float = 10.0,
    *,
    midpoint_strategy: Literal["average", "arithmetic"] = "average",
    radial_inset_top_km: float = 0.0,
    radial_inset_bottom_km: float = 0.0,
    horizontal_scale: float = 1.0,
) -> List[FOVSamplePoint]:
    """Return nine canonical sampling points within the camera field-of-view.

    Uses the optimized algorithm with fixed distances (4km, 7km, 10km) and
    102-degree FOV split into three sectors (left at -39.5°, center at 0°,
    right at +39.5° from the camera direction).

    Parameters
    ----------
    lat, lon:
        Camera geodetic coordinates in degrees.
    direction_deg:
        Camera pointing direction (0°=north, 90°=east).
    fov_deg:
        Horizontal field-of-view angle (ignored, fixed at 102°).
    upper_distance_km:
        Near distance (ignored, fixed at 4km).
    lower_distance_km:
        Far distance (ignored, fixed at 10km).
    midpoint_strategy:
        Ignored (middle distance is fixed at 7km).
    radial_inset_top_km:
        Ignored.
    radial_inset_bottom_km:
        Ignored.
    horizontal_scale:
        Ignored.

    Returns
    -------
    List[FOVSamplePoint]
        Nine ordered sampling points.
    """
    
    # Get raw coordinates using optimized function
    raw_points = get_nine_points_optimized(lat, lon, direction_deg)
    
    # Row and column labels
    row_labels: List[RowLabel] = ["near", "middle", "far"]
    col_labels: List[ColumnLabel] = ["left", "center", "right"]
    
    # Build FOVSamplePoint objects
    points: List[FOVSamplePoint] = []
    idx = 0
    for row_idx, (row_label, dist) in enumerate(zip(row_labels, DISTANCES_KM)):
        for col_idx, (col_label, offset) in enumerate(zip(col_labels, ANGLE_OFFSETS)):
            point_lat, point_lon = raw_points[idx]
            bearing = _normalize_bearing(direction_deg + offset)
            identifier: PointId = f"{row_label}_{col_label}"  # type: ignore
            
            points.append(
                FOVSamplePoint(
                    identifier=identifier,
                    row=row_label,
                    column=col_label,
                    latitude=point_lat,
                    longitude=point_lon,
                    distance_km=dist,
                    bearing_deg=bearing,
                )
            )
            idx += 1

    return points


def points_as_dict(points: Iterable[FOVSamplePoint]) -> Dict[PointId, Tuple[float, float]]:
    """Serialize sample points into a ``{identifier: (lat, lon)}`` dictionary."""

    result: Dict[PointId, Tuple[float, float]] = {}
    for p in points:
        result[p.identifier] = (p.latitude, p.longitude)
    return result


__all__ = [
    "FOVSamplePoint",
    "get_nine_points_optimized",
    "compute_trapezoid_sampling_points",
    "points_as_dict",
    "DISTANCES_KM",
    "ANGLE_OFFSETS",
]

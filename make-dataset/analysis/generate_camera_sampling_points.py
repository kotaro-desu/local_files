#!/usr/bin/env python3
"""Generate nine FOV sampling coordinates for each live camera.

The script reads ``xrain/livecam_with_amedas_onehot.csv`` and, for every camera,
computes nine representative points inside the field-of-view using
``compute_trapezoid_sampling_points``. Results are written to
``analysis/camera_sampling_points.csv`` and per-camera CSV files under
``analysis/camera_sampling_points/``.

Assumptions
-----------
- Horizontal FOV is fixed at 60 degrees for all cameras (adjust
  ``FOV_DEGREES`` if another value is preferable).
- The near edge of the trapezoid is 2.0 km from the camera and the far edge is
  8.0 km. The optional insets move the effective sampling region slightly
  inward to better match the actual contents of the frame.
"""
from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import List

import pandas as pd

from xrain.fov_sampling import FOVSamplePoint, compute_trapezoid_sampling_points

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT_CSV = Path("xrain/livecam_with_amedas_onehot.csv")
OUTPUT_DIR = Path("analysis/camera_sampling_points")
OUTPUT_AGGREGATE = Path("analysis/camera_sampling_points.csv")

FOV_DEGREES = 60.0
UPPER_DISTANCE_KM = 2.0
LOWER_DISTANCE_KM = 8.0
RADIAL_INSET_TOP_KM = 0.5
RADIAL_INSET_BOTTOM_KM = 0.5
HORIZONTAL_SCALE = 0.6

REQUIRED_COLUMNS = {
    "Location",
    "CameraID",
    "Latitude",
    "Longitude",
    "Direction_deg",
}


def normalize_direction(value) -> float:
    """Convert the direction angle into the [0, 360) range."""

    if pd.isna(value):
        raise ValueError("Direction_deg is missing")
    try:
        deg = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Direction_deg must be numeric, got {value!r}") from exc
    return deg % 360.0


def points_to_records(
    camera_row: pd.Series, points: List[FOVSamplePoint]
) -> List[dict]:
    """Convert sampling points to flat dictionaries enriched with camera metadata."""

    records = []
    for point in points:
        record = {
            "Location": camera_row["Location"],
            "CameraID": camera_row["CameraID"],
            "Latitude_camera": float(camera_row["Latitude"]),
            "Longitude_camera": float(camera_row["Longitude"]),
            "Direction_deg": float(camera_row["Direction_deg"]),
            "point_id": point.identifier,
            "point_row": point.row,
            "point_column": point.column,
            "point_latitude": point.latitude,
            "point_longitude": point.longitude,
            "point_distance_km": point.distance_km,
            "point_bearing_deg": point.bearing_deg,
        }
        records.append(record)
    return records


def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")

    # Deduplicate by CameraID to avoid repeated processing if CSV contains multiples
    df = df.drop_duplicates(subset=["CameraID"], keep="first").reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_records: List[dict] = []

    for row in df.itertuples(index=False):
        try:
            direction = normalize_direction(row.Direction_deg)
        except ValueError as exc:
            print(f"Skipping CameraID={row.CameraID}: {exc}")
            continue

        points = compute_trapezoid_sampling_points(
            lat=float(row.Latitude),
            lon=float(row.Longitude),
            direction_deg=direction,
            fov_deg=FOV_DEGREES,
            upper_distance_km=UPPER_DISTANCE_KM,
            lower_distance_km=LOWER_DISTANCE_KM,
            radial_inset_top_km=RADIAL_INSET_TOP_KM,
            radial_inset_bottom_km=RADIAL_INSET_BOTTOM_KM,
            horizontal_scale=HORIZONTAL_SCALE,
        )

        records = points_to_records(pd.Series(row._asdict()), points)
        all_records.extend(records)

        camera_df = pd.DataFrame(records)
        output_path = OUTPUT_DIR / f"camera_{row.CameraID}.csv"
        camera_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    if not all_records:
        raise RuntimeError("No camera records were generated.")

    aggregate_df = pd.DataFrame(all_records)
    aggregate_df.to_csv(OUTPUT_AGGREGATE, index=False, encoding="utf-8-sig")

    summary = (
        aggregate_df.groupby("CameraID")["point_id"].count().rename("points_per_camera")
    )
    invalid_counts = summary[summary != 9]
    if not invalid_counts.empty:
        raise RuntimeError(
            "Some cameras do not have exactly 9 sampling points:"
            f"\n{invalid_counts.to_string()}"
        )

    print(
        f"Generated {len(all_records)} sampling coordinates for {summary.size} cameras."
    )
    print(f"Aggregate CSV: {OUTPUT_AGGREGATE}")
    print(f"Per-camera CSV directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

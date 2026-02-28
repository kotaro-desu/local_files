#!/usr/bin/env python3
"""Report JMA 10-minute stations with missing rainfall values near a camera."""

from __future__ import annotations

import argparse
import csv
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from run_wradlib_correction import decode_rainfall_value, load_stations_metadata


DEFAULT_STATIONS_JSON = "JMA/legacy_parsed/stations_legacy_normalized_20250914_094552.json"
DEFAULT_SAMPLES_CSV = "analysis/camera_sampling_points.csv"
DEFAULT_JMA_DIR = "JMA/tenmin_all_fixed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export stations with absent rainfall values to CSV."
    )
    parser.add_argument(
        "--camera-id",
        help="Camera ID present in the sampling CSV. Required unless --all-stations is specified.",
    )
    parser.add_argument(
        "--samples-csv",
        default=DEFAULT_SAMPLES_CSV,
        help=f"Camera sampling CSV (default: {DEFAULT_SAMPLES_CSV}).",
    )
    parser.add_argument(
        "--stations-json",
        default=DEFAULT_STATIONS_JSON,
        help=f"AMeDAS station metadata JSON (default: {DEFAULT_STATIONS_JSON}).",
    )
    parser.add_argument(
        "--jma-dir",
        default=DEFAULT_JMA_DIR,
        help=f"Directory containing JMA 10-minute CSV files (default: {DEFAULT_JMA_DIR}).",
    )
    parser.add_argument(
        "--output",
        default="analysis/missing_jma_rainfall.csv",
        help="Destination CSV for the report (default: analysis/missing_jma_rainfall.csv).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.1,
        help="Extra degree margin applied to both longitude and latitude bounds (default: 0.1).",
    )
    parser.add_argument(
        "--dynamic-factor",
        type=float,
        default=0.1,
        help="Fraction of the camera extent used as additional margin (default: 0.1).",
    )
    parser.add_argument(
        "--min-dynamic-margin",
        type=float,
        default=0.05,
        help="Minimum dynamic margin applied when the extent is tiny (default: 0.05).",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Include stations that contain rainfall data (default: only missing ones).",
    )
    parser.add_argument(
        "--all-stations",
        action="store_true",
        help="Ignore camera bounds and scan every station in the metadata set.",
    )
    return parser.parse_args()


def read_camera_points(camera_id: str, samples_csv: Path) -> Sequence[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    with samples_csv.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("CameraID") != camera_id:
                continue
            try:
                lon = float(row["point_longitude"])
                lat = float(row["point_latitude"])
            except (KeyError, TypeError, ValueError):
                continue
            points.append((lon, lat))
    return points


def compute_bounds(
    points: Sequence[Tuple[float, float]],
    margin: float,
    dynamic_factor: float,
    min_dynamic_margin: float,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    lons = [lon for lon, _ in points]
    lats = [lat for _, lat in points]
    lon_min = min(lons)
    lon_max = max(lons)
    lat_min = min(lats)
    lat_max = max(lats)
    lon_dynamic = max(min_dynamic_margin, (lon_max - lon_min) * dynamic_factor)
    lat_dynamic = max(min_dynamic_margin, (lat_max - lat_min) * dynamic_factor)
    lon_bounds = (lon_min - lon_dynamic - margin, lon_max + lon_dynamic + margin)
    lat_bounds = (lat_min - lat_dynamic - margin, lat_max + lat_dynamic + margin)
    return lon_bounds, lat_bounds


def resolve_coordinates(entry: Dict[str, object]) -> Optional[Tuple[float, float]]:
    lon_value = entry.get("lon")
    lat_value = entry.get("lat")
    if lon_value is None or lat_value is None:
        lon_deg = entry.get("lon_deg")
        lon_minute = entry.get("lon_min")
        lat_deg = entry.get("lat_deg")
        lat_minute = entry.get("lat_min")
        if None not in (lon_deg, lon_minute, lat_deg, lat_minute):
            try:
                lon_value = float(lon_deg) + float(lon_minute) / 60.0
                lat_value = float(lat_deg) + float(lat_minute) / 60.0
            except (TypeError, ValueError):
                lon_value = None
                lat_value = None
    try:
        lon = float(lon_value)
        lat = float(lat_value)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return None
    return lon, lat


def station_filename(prec_no: int, block_no: int) -> Tuple[str, str, str]:
    block_no_str = f"{block_no:04d}" if block_no < 10000 else str(block_no)
    prec_token = str(prec_no)
    csv_name = f"10min_prec{prec_token}_block{block_no_str}.csv"
    station_slug = f"prec{prec_token}_block{block_no_str}"
    station_id = f"{prec_no:02d}-{block_no_str}" if prec_no < 100 else f"{prec_no}-{block_no_str}"
    return csv_name, station_slug, station_id


def analyze_station_file(path: Path) -> Dict[str, object]:
    result: Dict[str, object] = {
        "exists": path.exists(),
        "rows": 0,
        "non_missing": 0,
        "start": None,
        "end": None,
        "station_name": None,
    }
    if not result["exists"]:
        return result
    datetime_col: Optional[str] = None
    rainfall_cols: List[str] = []
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        headers = reader.fieldnames or []
        for candidate in ("datetime", "Datetime", "time", "Time"):
            if candidate in headers:
                datetime_col = candidate
                break
        if datetime_col is None and headers:
            datetime_col = headers[0]
        for header in headers:
            lowered = header.lower()
            if "降水" in header or "rain" in lowered or "precip" in lowered:
                rainfall_cols.append(header)
        for row in reader:
            result["rows"] = int(result["rows"]) + 1
            raw_dt = (row.get(datetime_col) or "").strip() if datetime_col else ""
            if raw_dt:
                try:
                    dt = datetime.fromisoformat(raw_dt)
                except ValueError:
                    dt = None
                if dt is not None:
                    start = result["start"]
                    end = result["end"]
                    if start is None or (isinstance(start, datetime) and dt < start):
                        result["start"] = dt
                    if end is None or (isinstance(end, datetime) and dt > end):
                        result["end"] = dt
            if result["station_name"] is None:
                candidate = (row.get("station_name") or row.get("name") or "").strip()
                if candidate:
                    result["station_name"] = candidate
            for col in rainfall_cols:
                raw_val = (row.get(col) or "").strip()
                rainfall = decode_rainfall_value(raw_val)
                if rainfall is None:
                    continue
                result["non_missing"] = int(result["non_missing"]) + 1
                break
    return result


def main() -> None:
    args = parse_args()
    samples_csv = Path(args.samples_csv)
    station_json = Path(args.stations_json)
    jma_dir = Path(args.jma_dir)
    output_path = Path(args.output)

    if not args.all_stations and not args.camera_id:
        raise SystemExit("Either specify --camera-id or pass --all-stations.")

    if not args.all_stations and not samples_csv.exists():
        raise SystemExit(f"Sampling CSV not found: {samples_csv}")
    if not station_json.exists():
        raise SystemExit(f"Station metadata JSON not found: {station_json}")
    if not jma_dir.exists():
        raise SystemExit(f"JMA directory not found: {jma_dir}")

    if args.all_stations:
        lon_bounds = lat_bounds = None
    else:
        points = read_camera_points(args.camera_id, samples_csv)
        if not points:
            raise SystemExit(f"No sample points found for camera {args.camera_id}.")
        lon_bounds, lat_bounds = compute_bounds(
            points, args.margin, args.dynamic_factor, args.min_dynamic_margin
        )
    metadata = load_stations_metadata(station_json)
    camera_value = args.camera_id if args.camera_id else ("ALL" if args.all_stations else "")

    rows: List[Dict[str, object]] = []
    for (prec_key, block_key), entry in sorted(metadata.items()):
        coords = resolve_coordinates(entry)
        if coords is None:
            continue
        lon, lat = coords
        if lon_bounds is not None and lat_bounds is not None:
            if not (lon_bounds[0] <= lon <= lon_bounds[1] and lat_bounds[0] <= lat <= lat_bounds[1]):
                continue
        try:
            prec_no = int(entry.get("prec_no", prec_key))
        except (TypeError, ValueError):
            continue
        try:
            block_no = int(entry.get("block_no", block_key))
        except (TypeError, ValueError):
            continue
        csv_name, station_slug, station_id = station_filename(prec_no, block_no)
        report = analyze_station_file(jma_dir / csv_name)
        status = "FILE_NOT_FOUND"
        if report["exists"]:
            status = "MISSING_VALUES" if not report["non_missing"] else "HAS_DATA"
        if status == "HAS_DATA" and not args.include_all:
            continue
        start_iso = report["start"].isoformat() if isinstance(report["start"], datetime) else ""
        end_iso = report["end"].isoformat() if isinstance(report["end"], datetime) else ""
        rows.append(
            {
                "camera_id": camera_value,
                "station_slug": station_slug,
                "station_id": station_id,
                "prec_no": prec_no,
                "block_no": block_no,
                "status": status,
                "filename": csv_name,
                "exists": report["exists"],
                "rows": report["rows"],
                "non_missing": report["non_missing"],
                "start": start_iso,
                "end": end_iso,
                "metadata_name": entry.get("name", ""),
                "metadata_lon": lon,
                "metadata_lat": lat,
                "file_station_name": report["station_name"] or "",
            }
        )

    rows.sort(key=lambda item: item["station_slug"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "camera_id",
                "station_slug",
                "station_id",
                "prec_no",
                "block_no",
                "status",
                "filename",
                "exists",
                "rows",
                "non_missing",
                "start",
                "end",
                "metadata_name",
                "metadata_lon",
                "metadata_lat",
                "file_station_name",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Wrote {len(rows)} station records to {output_path}")
    if not rows:
        print("No stations matched the selection criteria.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Assess which cameras can be bias-corrected using available JMA stations.

Outputs CSV `analysis/camera_correction_feasibility.csv` with per-camera
feasibility based on nearby station counts and missing-station lists.

Assumptions (configurable via CLI):
- radius_km: consider JMA stations within this great-circle radius of camera centroid.
- min_valid: need at least this many stations with `non_missing >= min_overlap`.
- min_overlap: minimum non-missing samples (from `missing_jma_rainfall.csv`) to
treat a station as usable for fitting (default 10, matching apply_wradlib_adjustment).

"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple


def haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    # a, b = (lon, lat)
    lon1, lat1 = math.radians(a[0]), math.radians(a[1])
    lon2, lat2 = math.radians(b[0]), math.radians(b[1])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    r = 6371.0
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def load_camera_centroids(path: Path) -> Dict[str, Tuple[float, float]]:
    cams: Dict[str, List[Tuple[float, float]]] = {}
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cid = row.get("CameraID")
            if not cid:
                continue
            try:
                lon = float(row.get("point_longitude"))
                lat = float(row.get("point_latitude"))
            except Exception:
                continue
            cams.setdefault(cid, []).append((lon, lat))
    centroids: Dict[str, Tuple[float, float]] = {}
    for cid, pts in cams.items():
        lons = [p[0] for p in pts]
        lats = [p[1] for p in pts]
        centroids[cid] = (sum(lons) / len(lons), sum(lats) / len(lats))
    return centroids


def load_station_metadata(json_path: Path) -> Dict[str, Tuple[float, float, str]]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    out: Dict[str, Tuple[float, float, str]] = {}
    for entry in data.get("data", []) if isinstance(data, dict) else data:
        try:
            prec = int(entry.get("prec_no"))
            block = int(entry.get("block_no"))
        except Exception:
            continue
        if block < 10000:
            block_str = f"{block:04d}"
        else:
            block_str = str(block)
        slug = f"prec{prec}_block{block_str}"
        lon = entry.get("lon")
        lat = entry.get("lat")
        if lon is None or lat is None:
            # attempt deg/min
            try:
                lon = float(entry.get("lon_deg")) + float(entry.get("lon_min")) / 60.0
                lat = float(entry.get("lat_deg")) + float(entry.get("lat_min")) / 60.0
            except Exception:
                continue
        try:
            out[slug] = (float(lon), float(lat), str(entry.get("name", "")))
        except Exception:
            continue
    return out


def load_missing_report(path: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            slug = row.get("station_slug")
            if not slug:
                continue
            out[slug] = row
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--camera-samples", default=Path("analysis/camera_sampling_points.csv"))
    p.add_argument("--stations-json", default=Path("JMA/legacy_parsed/stations_legacy_normalized_20250914_094552.json"))
    p.add_argument("--missing-report", default=Path("analysis/missing_jma_rainfall.csv"))
    p.add_argument("--radius-km", type=float, default=25.0)
    p.add_argument("--min-valid", type=int, default=3)
    p.add_argument("--min-overlap", type=int, default=10)
    p.add_argument("--output", default=Path("analysis/camera_correction_feasibility.csv"))
    args = p.parse_args()

    cams = load_camera_centroids(Path(args.camera_samples))
    stations = load_station_metadata(Path(args.stations_json))
    missing = load_missing_report(Path(args.missing_report))

    out_rows: List[dict] = []
    for cam_id, (clon, clat) in sorted(cams.items()):
        nearby: List[Tuple[str, float, str]] = []  # slug, dist_km, name
        for slug, (slon, slat, sname) in stations.items():
            dist = haversine_km((clon, clat), (slon, slat))
            if dist <= args.radius_km:
                nearby.append((slug, dist, sname))
        total_near = len(nearby)
        valid = []
        missing_list = []
        for slug, dist, sname in sorted(nearby, key=lambda x: x[1]):
            rep = missing.get(slug)
            if rep is None:
                # If station not in missing report, assume it's present and usable
                valid.append((slug, dist, sname))
            else:
                status = rep.get("status", "")
                try:
                    non_missing = int(rep.get("non_missing") or 0)
                except Exception:
                    non_missing = 0
                exists = (rep.get("exists", "False").strip().lower() == "true")
                if exists and non_missing >= args.min_overlap:
                    valid.append((slug, dist, sname))
                else:
                    missing_list.append((slug, dist, sname, status, non_missing, exists))
        can_correct = len(valid) >= args.min_valid
        out_rows.append({
            "camera_id": cam_id,
            "lon": f"{clon:.6f}",
            "lat": f"{clat:.6f}",
            "radius_km": f"{args.radius_km}",
            "nearby_total": total_near,
            "valid_stations": len(valid),
            "missing_stations": len(missing_list),
            "can_correct": str(can_correct),
            "missing_list": ";".join([f"{m[0]}({m[1]:.1f}km):{m[3]}:non_missing={m[4]}" for m in missing_list[:50]]),
        })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = [
            "camera_id",
            "lon",
            "lat",
            "radius_km",
            "nearby_total",
            "valid_stations",
            "missing_stations",
            "can_correct",
            "missing_list",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in out_rows:
            writer.writerow(r)

    ok = sum(1 for r in out_rows if r["can_correct"] == "True")
    total = len(out_rows)
    print(f"Processed {total} cameras: {ok} can be corrected, {total-ok} may lack sufficient JMA stations")


if __name__ == "__main__":
    main()

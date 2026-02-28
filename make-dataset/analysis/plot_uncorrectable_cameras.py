#!/usr/bin/env python3
"""Plot non-correctable camera locations on an interactive map."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

try:
    import folium
except ImportError as exc:  # pragma: no cover - user must install dependency
    raise SystemExit(
        "This script requires folium. Install it with 'pip install folium' and rerun."
    ) from exc


def load_camera_records(csv_path: Path) -> List[dict]:
    with csv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader)


def compute_center(records: List[dict]) -> Tuple[float, float]:
    lons = [float(row["camera_lon"]) for row in records]
    lats = [float(row["camera_lat"]) for row in records]
    return sum(lats) / len(lats), sum(lons) / len(lons)


def build_map(records: List[dict], radius_km: float) -> folium.Map:
    center_lat, center_lon = compute_center(records)
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=5, tiles="OpenStreetMap")

    for row in records:
        lat = float(row["camera_lat"])
        lon = float(row["camera_lon"])
        camera_id = row["camera_id"]
        status = row["status"]
        nearby_total = row.get("nearby_total")
        valid = row.get("valid_stations")
        notes = row.get("notes", "")
        popup_lines = [
            f"<strong>{camera_id}</strong>",
            f"Status: {status}",
        ]
        if nearby_total:
            popup_lines.append(f"Stations within radius: {nearby_total} (valid: {valid})")
        if notes:
            popup_lines.append(notes.replace(";", "<br>"))
        popup_html = "<br>".join(popup_lines)

        marker_color = "red" if status == "missing_stations" else "orange"
        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=400),
            icon=folium.Icon(color=marker_color, icon="camera", prefix="fa"),
        ).add_to(fmap)

        folium.Circle(
            location=[lat, lon],
            radius=radius_km * 1000,
            color="#3388ff",
            fill=False,
            weight=1,
        ).add_to(fmap)

    return fmap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=Path("analysis/uncorrectable_camera_coords.csv"),
        type=Path,
        help="CSV produced by merging the non-correctable camera list.",
    )
    parser.add_argument(
        "--output",
        default=Path("analysis/uncorrectable_cameras_map.html"),
        type=Path,
        help="Output HTML file for the folium map.",
    )
    parser.add_argument(
        "--radius-km",
        default=25.0,
        type=float,
        help="Circle radius (km) to visualize the search radius.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_camera_records(args.input)
    if not records:
        raise SystemExit(f"No records found in {args.input}")

    fmap = build_map(records, args.radius_km)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(args.output))
    print(f"Saved map with {len(records)} cameras to {args.output}")


if __name__ == "__main__":
    main()

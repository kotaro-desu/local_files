#!/usr/bin/env python3
"""Attach rainfall labels to archived JPEG images.

Reads the master CSV, looks up rainfall intensity for each image, optionally renames the
images inside the tar.gz archives, and always emits a manifest CSV.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import re
import tarfile
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

# Regular expression to split "<location>_<YYYYmmddHHMMSS>.jpg"
NAME_PATTERN = re.compile(
    r"^(?P<location>.+)_(?P<timestamp>\d{14})(?:_(?P<dup>\d+))?\.jpg$"
)

# Default rainfall columns (9 points around the camera)
DEFAULT_VALUE_FIELDS = [
    "rain_T_left",
    "rain_T_center",
    "rain_T_right",
    "rain_M_left",
    "rain_M_center",
    "rain_M_right",
    "rain_B_left",
    "rain_B_center",
    "rain_B_right",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attach rainfall labels to archived images.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("/home/student/e20/e205748/eff/M2/wni_image_with_rainfall.csv"),
        help="Path to wni_image_with_rainfall.csv",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("/home/student/e20/e205748/eff/M2/Image_data"),
        help="Directory containing rain.tar.gz / suspect_rain.tar.gz / clear.tar.gz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Destination for labeled archives / manifest (defaults to <archive-dir>/labeled)",
    )
    parser.add_argument(
        "--value-fields",
        nargs="+",
        default=DEFAULT_VALUE_FIELDS,
        help="CSV columns to attach as rainfall labels (default: 9 point columns)",
    )
    parser.add_argument(
        "--rename-fields",
        nargs="+",
        help="Subset of columns to embed in filenames (default: value-fields)",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=1,
        help="Number of decimals when embedding rainfall values",
    )
    parser.add_argument(
        "--mode",
        choices=["manifest", "rename"],
        default="rename",
        help="manifest: only write CSV manifest, rename: also write new tar.gz archives",
    )
    parser.add_argument(
        "--manifest-name",
        default="image_rain_labels.csv",
        help="Filename for the manifest CSV",
    )
    return parser.parse_args()


def sanitise_fieldnames(names: Iterable[str]) -> Dict[str, str]:
    return {name: name.strip() for name in names}


def split_csv_path(csv_path: str) -> Tuple[Optional[str], Optional[str]]:
    if not csv_path:
        return None, None
    path_obj = Path(csv_path)
    parts = list(path_obj.parts)
    if "wni_all_image_final" in parts:
        idx = parts.index("wni_all_image_final")
        relevant = parts[idx + 1 :]
    else:
        relevant = parts
    if not relevant:
        return None, None
    location = relevant[0]
    timestamp = Path(relevant[-1]).stem
    return location, timestamp


def build_rainfall_lookup(
    csv_path: Path, value_fields: list[str]
) -> Tuple[Dict[Tuple[str, str], Dict[str, Optional[float]]], dict]:
    lookup: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {}
    stats = defaultdict(int)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError("CSV header is missing")
        field_map = sanitise_fieldnames(reader.fieldnames)
        norm_fields = [field.strip() for field in value_fields]
        raw_field_names: Dict[str, str] = {}
        for raw_key, stripped in field_map.items():
            if stripped in norm_fields:
                raw_field_names[stripped] = raw_key
        missing_columns = [name for name in norm_fields if name not in raw_field_names]
        if missing_columns:
            raise KeyError(f"Columns not found in CSV header: {missing_columns}")
        stats["value_fields"] = norm_fields
        for raw_row in reader:
            row = {field_map[key]: (value if value is not None else "") for key, value in raw_row.items()}
            location, timestamp = split_csv_path(row.get("path", ""))
            if not location or not timestamp:
                stats["missing_path"] += 1
                continue
            key = (location, timestamp)
            entry = lookup.setdefault(key, {})
            valid_value_found = False
            for norm_field in norm_fields:
                raw_value = row.get(norm_field, "").strip()
                if raw_value == "":
                    stats[f"missing_value:{norm_field}"] += 1
                    entry[norm_field] = None
                    continue
                try:
                    rainfall = float(raw_value)
                except ValueError:
                    stats[f"invalid_value:{norm_field}"] += 1
                    entry[norm_field] = None
                    continue
                entry[norm_field] = rainfall
                valid_value_found = True
            if valid_value_found:
                stats["processed"] += 1
            else:
                stats["missing_all_values"] += 1
    return lookup, stats


def format_rainfall(value: Optional[float], decimals: int) -> str:
    if value is None or not math.isfinite(value):
        return "unknown"
    fmt = f"{{:.{decimals}f}}"
    return fmt.format(value)


def label_archive(
    archive_path: Path,
    lookup: Dict[Tuple[str, str], Dict[str, Optional[float]]],
    value_fields: list[str],
    rename_fields: list[str],
    decimals: int,
    mode: str,
    output_dir: Path,
) -> Tuple[list, list]:
    manifest_rows = []
    missing_entries = []
    rename = mode == "rename"
    output_tar = output_dir / archive_path.name if rename else None
    with tarfile.open(archive_path, "r:gz") as src:
        dest_ctx = tarfile.open(output_tar, "w:gz") if rename else nullcontext()
        with dest_ctx as dest:
            for member in src.getmembers():
                if not member.isfile():
                    continue
                original_name = Path(member.name).name
                match = NAME_PATTERN.match(original_name)
                if not match:
                    missing_entries.append((original_name, "name_pattern"))
                    location = None
                    timestamp = None
                    rainfall = None
                    labeled_name = original_name
                else:
                    location = match.group("location")
                    timestamp = match.group("timestamp")
                    dup_suffix = f"_{match.group('dup')}" if match.group("dup") else ""
                    rainfall_map = lookup.get((location, timestamp))
                    if rainfall_map is None:
                        missing_entries.append((original_name, "lookup"))
                        rainfall_map = {}
                    name_fragments = []
                    for field in rename_fields:
                        value = rainfall_map.get(field)
                        name_fragments.append(f"{field}-{format_rainfall(value, decimals)}")
                    label_fragment = "_".join(name_fragments) if name_fragments else "rain"
                    labeled_name = f"{location}_{timestamp}{dup_suffix}_{label_fragment}.jpg"
                if rename and dest is not None:
                    extracted = src.extractfile(member)
                    if extracted is None:
                        missing_entries.append((original_name, "extract"))
                        continue
                    data = extracted.read()
                    extracted.close()
                    info = tarfile.TarInfo(name=labeled_name)
                    info.size = len(data)
                    info.mode = member.mode
                    info.mtime = member.mtime
                    dest.addfile(info, io.BytesIO(data))
                manifest_entry = {
                    "archive": archive_path.name,
                    "original_name": original_name,
                    "labeled_name": labeled_name,
                    "location": location or "",
                    "timestamp": timestamp or "",
                }
                rainfall_map = lookup.get((location, timestamp)) if location and timestamp else None
                for field in value_fields:
                    value = None if rainfall_map is None else rainfall_map.get(field)
                    manifest_entry[field] = (
                        format_rainfall(value, decimals)
                        if value is not None and math.isfinite(value)
                        else ""
                    )
                manifest_rows.append(manifest_entry)
    return manifest_rows, missing_entries


def write_manifest(manifest_rows: list, manifest_path: Path) -> None:
    if not manifest_rows:
        print(f"No rows written to {manifest_path}")
        return
    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = list(manifest_rows[0].keys())
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"Manifest written: {manifest_path} ({len(manifest_rows):,} rows)")


def main() -> None:
    args = parse_args()
    archive_dir = args.archive_dir.resolve()
    csv_path = args.csv.resolve()
    output_dir = (args.output_dir or (archive_dir / "labeled")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading rainfall lookup from {csv_path} (value_fields={args.value_fields})")
    lookup, stats = build_rainfall_lookup(csv_path, args.value_fields)
    print(
        "Lookup entries: {processed:,} (missing_path={missing_path:,}, missing_all_values={missing_all_values:,})".format(
            processed=stats.get("processed", 0),
            missing_path=stats.get("missing_path", 0),
            missing_all_values=stats.get("missing_all_values", 0),
        )
    )
    for field in args.value_fields:
        missing_count = stats.get(f"missing_value:{field}", 0)
        invalid_count = stats.get(f"invalid_value:{field}", 0)
        if missing_count or invalid_count:
            print(
                f"  Field {field}: missing={missing_count:,}, invalid={invalid_count:,}"
            )

    manifest_rows = []
    missing_summary = defaultdict(int)
    archives = sorted(archive_dir.glob("*.tar.gz"))
    if not archives:
        print(f"No *.tar.gz archives found in {archive_dir}")
        return

    for archive_path in archives:
        print(f"Processing {archive_path.name} (mode={args.mode})")
        rows, missing = label_archive(
            archive_path,
            lookup,
            args.value_fields,
            args.rename_fields or args.value_fields,
            args.decimals,
            args.mode,
            output_dir,
        )
        manifest_rows.extend(rows)
        for _, reason in missing:
            missing_summary[reason] += 1

    manifest_path = output_dir / args.manifest_name
    write_manifest(manifest_rows, manifest_path)

    if missing_summary:
        print("Warnings:")
        for reason, count in missing_summary.items():
            print(f"  - {reason}: {count:,}")
    else:
        print("All images labeled successfully.")

    if args.mode == "rename":
        print(f"Labeled archives available in {output_dir}")
    else:
        print("Original archives were left untouched (manifest-only mode).")


if __name__ == "__main__":
    main()

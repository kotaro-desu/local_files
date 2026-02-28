#!/usr/bin/env python3
"""Split rain/clear images into train/val/test (8:1:1) with leak prevention and stratified rainfall bins.

Input: image_rain_labels.csv (from labeling step)
Output: split_assignment.csv, train.csv, val.csv, test.csv, distribution_summary.json, leak_report.txt

Approach:
 1. Load manifest rows (only rain+clear) streaming.
 2. Build segments per (location) by timestamp ordered; gap_minutes separates segments.
 3. Compute segment stats (max_rain, mean_rain, bin, count, time range).
 4. Allocate rare high-rain bins first round-robin ensuring each split has at least one.
 5. Greedy stratified assignment for remainder (minimizing deviation from target ratios & bin distribution).
 6. Leak check: ensure no timestamps within leak_threshold minutes across splits for same location.
 7. Export CSVs and summary.

Parameters can be tweaked by environment variables.
"""
from __future__ import annotations

import csv
import json
import math
import os
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MANIFEST_PATH = Path(os.environ.get("SPLIT_MANIFEST", "/home/student/e20/e205748/eff/M2/Image_data_manifest_trial/image_rain_labels.csv"))
OUTPUT_DIR = Path(os.environ.get("SPLIT_OUTPUT_DIR", str(MANIFEST_PATH.parent)))
SEED = int(os.environ.get("SPLIT_SEED", 42))
GAP_MINUTES = int(os.environ.get("SPLIT_GAP_MINUTES", 5))
BUFFER_MINUTES = int(os.environ.get("SPLIT_BUFFER_MINUTES", 2))
LEAK_THRESHOLD_MINUTES = int(os.environ.get("SPLIT_LEAK_THRESHOLD", 1))
MAX_ADJUST_ITER = int(os.environ.get("SPLIT_MAX_ADJUST", 10))

# Rainfall bins: boundaries (upper inclusive except last open-ended)
# 0, (0,0.5], (0.5,1], (1,5], (5,10], (10,20], (20,30], (30,40], (40,50], (>50]
BIN_BOUNDARIES = [0, 0.5, 1, 5, 10, 20, 30, 40, 50]  # last bin is >50
TARGET_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
SPLITS = ["train", "val", "test"]
RAIN_PREFIX = "rain_"  # columns start with rain_T_left etc.

@dataclass
class ImageRow:
    archive: str
    original_name: str
    labeled_name: str
    location: str
    timestamp: datetime
    rains: Dict[str, Optional[float]]
    is_rain: bool

@dataclass
class Segment:
    location: str
    index: int
    image_indices: List[int]
    start_ts: datetime
    end_ts: datetime
    max_rain: float
    mean_rain: float
    count: int
    bin_id: int
    split: Optional[str] = None


def parse_timestamp(ts: str) -> Optional[datetime]:
    ts = ts.strip()
    if not ts:
        return None
    for fmt in ("%Y%m%d%H%M%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            continue
    return None


def assign_bin(val: float) -> int:
    if val <= 0:
        return 0
    for i, boundary in enumerate(BIN_BOUNDARIES[1:], start=1):
        if val <= boundary:
            return i
    return len(BIN_BOUNDARIES)  # last bin (>50)


def load_manifest(path: Path) -> List[ImageRow]:
    rows: List[ImageRow] = []
    rain_cols: List[str] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for field in reader.fieldnames or []:
            if field.startswith("rain_"):
                rain_cols.append(field)
        for raw in reader:
            location = raw.get("location", "").strip()
            ts_raw = raw.get("timestamp", "")
            ts = parse_timestamp(ts_raw)
            if not location or ts is None:
                continue
            # Determine class: rain vs clear (ignore suspect)
            # We rely on original archive or rainfall values.
            rains: Dict[str, Optional[float]] = {}
            max_rain_val = 0.0
            rain_valid = False
            for col in rain_cols:
                val_raw = raw.get(col, "").strip()
                if not val_raw:
                    rains[col] = None
                    continue
                try:
                    val = float(val_raw)
                except ValueError:
                    rains[col] = None
                    continue
                rains[col] = val
                if math.isfinite(val):
                    max_rain_val = max(max_rain_val, val)
                    rain_valid = True
            is_rain = rain_valid and max_rain_val > 0.5  # threshold from earlier config
            # Exclude suspect_rain archive entirely from split for now
            archive = raw.get("archive", "")
            if archive == "suspect_rain.tar.gz":
                continue
            # Keep both rain and clear.
            rows.append(
                ImageRow(
                    archive=archive,
                    original_name=raw.get("original_name", ""),
                    labeled_name=raw.get("labeled_name", ""),
                    location=location,
                    timestamp=ts,
                    rains=rains,
                    is_rain=is_rain,
                )
            )
    return rows


def build_segments(rows: List[ImageRow]) -> List[Segment]:
    by_loc: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_loc[r.location].append(idx)
    segments: List[Segment] = []
    for loc, indices in by_loc.items():
        indices.sort(key=lambda i: rows[i].timestamp)
        current_start = indices[0]
        seg_indices = [indices[0]]
        seg_id = 0
        for prev_i, next_i in zip(indices, indices[1:]):
            prev_ts = rows[prev_i].timestamp
            next_ts = rows[next_i].timestamp
            diff = (next_ts - prev_ts).total_seconds() / 60.0
            if diff > GAP_MINUTES:
                # finalize segment
                seg_rows = [rows[i] for i in seg_indices]
                max_rain = max((max(v for v in [r.rains[c] for c in r.rains if r.rains[c] is not None] + [0.0])), 0.0)
                rain_values_flat: List[float] = []
                for r in seg_rows:
                    for v in r.rains.values():
                        if v is not None and math.isfinite(v):
                            rain_values_flat.append(v)
                mean_rain = statistics.mean(rain_values_flat) if rain_values_flat else 0.0
                bin_id = assign_bin(max_rain)
                segments.append(
                    Segment(
                        location=loc,
                        index=seg_id,
                        image_indices=seg_indices.copy(),
                        start_ts=rows[current_start].timestamp,
                        end_ts=rows[seg_indices[-1]].timestamp,
                        max_rain=max_rain,
                        mean_rain=mean_rain,
                        count=len(seg_indices),
                        bin_id=bin_id,
                    )
                )
                seg_id += 1
                current_start = next_i
                seg_indices = [next_i]
            else:
                seg_indices.append(next_i)
        # last segment finalize
        seg_rows = [rows[i] for i in seg_indices]
        max_rain = max((max(v for v in [r.rains[c] for c in r.rains if r.rains[c] is not None] + [0.0])), 0.0)
        rain_values_flat: List[float] = []
        for r in seg_rows:
            for v in r.rains.values():
                if v is not None and math.isfinite(v):
                    rain_values_flat.append(v)
        mean_rain = statistics.mean(rain_values_flat) if rain_values_flat else 0.0
        bin_id = assign_bin(max_rain)
        segments.append(
            Segment(
                location=loc,
                index=seg_id,
                image_indices=seg_indices.copy(),
                start_ts=rows[current_start].timestamp,
                end_ts=rows[seg_indices[-1]].timestamp,
                max_rain=max_rain,
                mean_rain=mean_rain,
                count=len(seg_indices),
                bin_id=bin_id,
            )
        )
    return segments


def allocate_rare(segments: List[Segment]) -> None:
    """Seed minimal presence of high bins across splits.

    For each bin from highest to lower, assign at most one segment per split if available.
    This avoids over-assignment while guaranteeing coverage.
    """
    by_bin: Dict[int, List[Segment]] = defaultdict(list)
    for s in segments:
        by_bin[s.bin_id].append(s)
    for b in sorted(by_bin.keys(), reverse=True):
        # consider bins >= 6 (>=20mm) as "rare" for seeding
        if b < 6:
            continue
        pool = sorted([s for s in by_bin[b] if s.split is None], key=lambda s: (-s.max_rain, -s.count))
        if not pool:
            continue
        pi = 0
        for split in SPLITS:
            # pick next available segment
            while pi < len(pool) and pool[pi].split is not None:
                pi += 1
            if pi >= len(pool):
                break
            pool[pi].split = split
            pi += 1


def current_stats(segments: List[Segment]) -> Dict[str, Dict[str, int]]:
    stats = {split: defaultdict(int) for split in SPLITS}
    for seg in segments:
        if seg.split:
            stats[seg.split][seg.bin_id] += seg.count
    return stats


def greedy_assign(segments: List[Segment]) -> None:
    """Greedy assignment towards 8:1:1 with per-bin targets.

    Score = alpha * total_count_deviation + beta * bin_count_deviation for seg's bin.
    """
    remaining = [s for s in segments if s.split is None]
    import random
    random.seed(SEED)
    random.shuffle(remaining)

    total_images = sum(s.count for s in segments)
    target_counts = {split: TARGET_RATIOS[split] * total_images for split in SPLITS}

    # Global bin totals
    bin_totals = defaultdict(int)
    for s in segments:
        bin_totals[s.bin_id] += s.count
    bin_targets = {split: {} for split in SPLITS}
    for split in SPLITS:
        for b, tot in bin_totals.items():
            bin_targets[split][b] = TARGET_RATIOS[split] * tot

    assigned_counts = {split: sum(s.count for s in segments if s.split == split) for split in SPLITS}
    bin_distribution = {split: defaultdict(int) for split in SPLITS}
    for s in segments:
        if s.split:
            bin_distribution[s.split][s.bin_id] += s.count

    def choose_split(seg: Segment) -> str:
        # Prefer the split with the largest remaining deficit; break ties by bin deficit
        best_split = None
        best_key = None
        b = seg.bin_id
        for sp in SPLITS:
            deficit = max(target_counts[sp] - assigned_counts[sp], 0)
            b_deficit = max(bin_targets[sp][b] - bin_distribution[sp][b], 0)
            key = (deficit, b_deficit)
            if best_key is None or key > best_key:
                best_key = key
                best_split = sp
        return best_split

    for seg in remaining:
        sp = choose_split(seg)
        seg.split = sp
        assigned_counts[sp] += seg.count
        bin_distribution[sp][seg.bin_id] += seg.count


def leak_check(segments: List[Segment], rows: List[ImageRow]) -> List[str]:
    # For each location, gather timestamps by split and check minimal cross-split differences.
    issues: List[str] = []
    by_loc_split: Dict[str, Dict[str, List[datetime]]] = defaultdict(lambda: defaultdict(list))
    for seg in segments:
        if not seg.split:
            continue
        for idx in seg.image_indices:
            by_loc_split[rows[idx].location][seg.split].append(rows[idx].timestamp)
    for loc, split_map in by_loc_split.items():
        splits_present = list(split_map.keys())
        for i in range(len(splits_present)):
            for j in range(i + 1, len(splits_present)):
                a = splits_present[i]
                b = splits_present[j]
                ta = sorted(split_map[a])
                tb = sorted(split_map[b])
                ia = ib = 0
                min_diff = float("inf")
                while ia < len(ta) and ib < len(tb):
                    diff = abs((ta[ia] - tb[ib]).total_seconds()) / 60.0
                    min_diff = min(min_diff, diff)
                    if ta[ia] < tb[ib]:
                        ia += 1
                    else:
                        ib += 1
                if min_diff < LEAK_THRESHOLD_MINUTES:
                    issues.append(f"LEAK {loc} {a}-{b} min_diff={min_diff:.2f}")
    return issues


def export_results(segments: List[Segment], rows: List[ImageRow]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Assignment CSV
    assign_path = OUTPUT_DIR / "split_assignment.csv"
    with assign_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "segment_id","location","split","start_ts","end_ts","count","max_rain","mean_rain","bin_id"
        ])
        for s in segments:
            writer.writerow([
                f"{s.location}__{s.index}",s.location,s.split,s.start_ts.isoformat(),s.end_ts.isoformat(),s.count,f"{s.max_rain:.2f}",f"{s.mean_rain:.2f}",s.bin_id
            ])
    # Split CSVs
    split_rows = {split: [] for split in SPLITS}
    for s in segments:
        for idx in s.image_indices:
            split_rows[s.split].append(rows[idx])
    for split in SPLITS:
        out_path = OUTPUT_DIR / f"{split}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["archive","original_name","labeled_name","location","timestamp","is_rain"])
            for r in split_rows[split]:
                writer.writerow([
                    r.archive,r.original_name,r.labeled_name,r.location,r.timestamp.isoformat(),int(r.is_rain)
                ])
    # Distribution summary
    summary = {split: {"images": 0, "bins": defaultdict(int), "locations": set()} for split in SPLITS}
    for s in segments:
        summary[s.split]["images"] += s.count
        summary[s.split]["bins"][s.bin_id] += s.count
        summary[s.split]["locations"].add(s.location)
    summary_out = {}
    total_images = sum(summary[split]["images"] for split in SPLITS)
    for split in SPLITS:
        split_info = summary[split]
        summary_out[split] = {
            "images": split_info["images"],
            "ratio": split_info["images"] / total_images if total_images else 0,
            "bins": split_info["bins"],
            "locations": len(split_info["locations"]),
        }
    with (OUTPUT_DIR / "distribution_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary_out, fh, ensure_ascii=False, indent=2)
    # Leak report
    leak_path = OUTPUT_DIR / "leak_report.txt"
    issues = leak_check(segments, rows)
    with leak_path.open("w", encoding="utf-8") as fh:
        if not issues:
            fh.write("NO LEAK\n")
        else:
            for line in issues:
                fh.write(line + "\n")
    print(f"Exported results to {OUTPUT_DIR}")


def main() -> None:
    print("Loading manifest...")
    rows = load_manifest(MANIFEST_PATH)
    print(f"Loaded {len(rows):,} image rows (rain+clear, suspect excluded)")
    print("Building segments...")
    segments = build_segments(rows)
    print(f"Segments: {len(segments):,}")
    print("Allocating rare bins...")
    allocate_rare(segments)
    print("Greedy stratified assignment...")
    greedy_assign(segments)
    print("Exporting results...")
    export_results(segments, rows)
    print("Done.")

if __name__ == "__main__":
    main()

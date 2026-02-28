#!/usr/bin/env python3
"""Generate rainfall intensity histograms for train/val/test splits.

Outputs:
  split_rain_histogram.csv  (counts per bin per split)
  split_rain_histogram.json (same in JSON)
  split_rain_histogram.txt  (human-readable table)

Definition:
  Per image: rainfall_intensity = max of available rain_* columns.
  Bins: 0, (0,0.5], (0.5,1], (1,5], (5,10], (10,20], (20,30], (30,40], (40,50], (>50]

Only rain+clear considered (suspect excluded by earlier step).

Usage:
  python3 histogram_split_distribution.py \
    --manifest /path/to/image_rain_labels.csv \
    --split-dir /path/to/splits (contains train.csv val.csv test.csv)
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

BIN_BOUNDARIES = [0, 0.5, 1, 5, 10, 20, 30, 40, 50]  # last bin open (>50)
SPLITS = ["train", "val", "test"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rainfall histogram per split")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, required=True, help="Directory containing train.csv/val.csv/test.csv")
    p.add_argument("--output-dir", type=Path, help="Where to write histogram outputs (default: split-dir)")
    return p.parse_args()


def assign_bin(val: float) -> int:
    if val <= 0:
        return 0
    for i, boundary in enumerate(BIN_BOUNDARIES[1:], start=1):
        if val <= boundary:
            return i
    return len(BIN_BOUNDARIES)  # last bin


def load_split_sets(split_dir: Path) -> Dict[str, set]:
    result: Dict[str, set] = {}
    for split in SPLITS:
        path = split_dir / f"{split}.csv"
        ids = set()
        if not path.exists():
            raise FileNotFoundError(f"Missing split file: {path}")
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                # Use labeled_name as unique key
                ids.add(row.get("labeled_name", row.get("original_name", "")))
        result[split] = ids
    return result


def stream_manifest(manifest: Path, split_sets: Dict[str, set]) -> Dict[str, Dict[int, int]]:
    counts: Dict[str, Dict[int, int]] = {split: defaultdict(int) for split in SPLITS}
    total: Dict[str, int] = {split: 0 for split in SPLITS}
    rain_cols: List[str] = []
    with manifest.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for f in reader.fieldnames or []:
            if f.startswith("rain_"):
                rain_cols.append(f)
        for row in reader:
            labeled = row.get("labeled_name", "")
            target_split: Optional[str] = None
            for split in SPLITS:
                if labeled in split_sets[split]:
                    target_split = split
                    break
            if target_split is None:
                continue
            max_val = 0.0
            for rc in rain_cols:
                raw = row.get(rc, "").strip()
                if not raw:
                    continue
                try:
                    val = float(raw)
                except ValueError:
                    continue
                if math.isfinite(val):
                    max_val = max(max_val, val)
            b = assign_bin(max_val)
            counts[target_split][b] += 1
            total[target_split] += 1
    return counts


def write_outputs(output_dir: Path, counts: Dict[str, Dict[int, int]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    # CSV
    csv_path = output_dir / "split_rain_histogram.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        header = ["bin_id", "bin_range"] + [f"{s}_count" for s in SPLITS] + [f"{s}_ratio" for s in SPLITS]
        writer.writerow(header)
        totals = {s: sum(counts[s].values()) for s in SPLITS}
        for b in range(len(BIN_BOUNDARIES) + 1):
            if b == 0:
                rng = "0"
            elif b < len(BIN_BOUNDARIES):
                rng = f"({BIN_BOUNDARIES[b-1]},{BIN_BOUNDARIES[b]}]"
            else:
                rng = f">{BIN_BOUNDARIES[-1]}"
            row = [b, rng]
            for s in SPLITS:
                row.append(counts[s].get(b, 0))
            for s in SPLITS:
                tot = totals[s] or 1
                row.append(round(counts[s].get(b, 0) / tot, 6))
            writer.writerow(row)
    # JSON
    json_path = output_dir / "split_rain_histogram.json"
    import json
    data = {
        "bins": {},
        "totals": {s: sum(counts[s].values()) for s in SPLITS},
    }
    for b in range(len(BIN_BOUNDARIES) + 1):
        if b == 0:
            rng = "0"
        elif b < len(BIN_BOUNDARIES):
            rng = f"({BIN_BOUNDARIES[b-1]},{BIN_BOUNDARIES[b]}]"
        else:
            rng = f">{BIN_BOUNDARIES[-1]}"
        data["bins"][str(b)] = {
            "range": rng,
            **{s: counts[s].get(b, 0) for s in SPLITS},
        }
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    # TXT
    txt_path = output_dir / "split_rain_histogram.txt"
    with txt_path.open("w", encoding="utf-8") as fh:
        totals = {s: sum(counts[s].values()) for s in SPLITS}
        fh.write("Rainfall histogram per split\n")
        fh.write("bin_id\trange\t" + "\t".join([f"{s}_count" for s in SPLITS]) + "\t" + "\t".join([f"{s}_ratio" for s in SPLITS]) + "\n")
        for b in range(len(BIN_BOUNDARIES) + 1):
            if b == 0:
                rng = "0"
            elif b < len(BIN_BOUNDARIES):
                rng = f"({BIN_BOUNDARIES[b-1]},{BIN_BOUNDARIES[b]}]"
            else:
                rng = f">{BIN_BOUNDARIES[-1]}"
            counts_row = [counts[s].get(b, 0) for s in SPLITS]
            ratios_row = [f"{(counts[s].get(b, 0) / (totals[s] or 1)):.6f}" for s in SPLITS]
            fh.write(f"{b}\t{rng}\t" + "\t".join(map(str, counts_row)) + "\t" + "\t".join(ratios_row) + "\n")
    print(f"Histogram written to {output_dir}")


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir or args.split_dir
    split_sets = load_split_sets(args.split_dir)
    counts = stream_manifest(args.manifest, split_sets)
    write_outputs(out_dir, counts)

if __name__ == "__main__":
    main()

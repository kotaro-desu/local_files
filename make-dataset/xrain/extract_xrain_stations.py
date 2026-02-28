#!/usr/bin/env python3
"""
Unified XRAIN station extractor supporting:
 - 8-bit pre-expanded frames (current dataset form)
 - 16-bit composite frames with QF (full-frame)
 - Placeholder for block-compressed 16-bit frames per official spec (needs block layout details)

Outputs per-station CSV:
 datetime,rainfall_[modes...],qf(optional),pixel_x,pixel_y

Notes:
 - If --cx16 specified and frame size matches H*W*2 (+/- header), rainfall decoded as 0.1 mm/h units.
 - If frame appears block-compressed (size not matching), currently skipped with warning (TODO implement block expansion once block header spec (offset, run-length fields) is provided).
 - 8-bit path treats value 128 as nodata and returns NaN if --replace-nodata.
"""
from __future__ import annotations
import tarfile, gzip, csv, sys, math, time, json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Set
from datetime import datetime
import argparse
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from geo import latlon_to_xy, neighborhood_values  # type: ignore

# National full grid per spec
FULL_H = 3712
FULL_W = 4757
HEADER_LEN_DEFAULT = 64
NODATA_U8 = 128

@dataclass
class Station:
    name: str
    lat: float
    lon: float
    prec_no: int
    block_no: int
    px: int
    py: int

    @staticmethod
    def from_legacy(row: dict) -> 'Station':
        lat = float(row['lat_deg']) + float(row['lat_min'])/60.0
        lon = float(row['lon_deg']) + float(row['lon_min'])/60.0
        px, py = latlon_to_xy(lon, lat, FULL_W, FULL_H)
        return Station(
            name=row['name'], lat=lat, lon=lon,
            prec_no=int(row['prec_no']), block_no=int(row['block_no']),
            px=px, py=py
        )


def load_stations_legacy(path: Path) -> List[Station]:
    data = json.loads(path.read_text(encoding='utf-8'))['data']
    return [Station.from_legacy(r) for r in data]


def parse_dt_from_member(name: str) -> Optional[datetime]:
    base = name.split('/')[-1]
    parts = base.split('-')
    if len(parts) < 3:
        return None
    try:
        d = parts[1]
        t = parts[2]
        return datetime(int(d[0:4]), int(d[4:6]), int(d[6:8]), int(t[0:2]), int(t[2:4]))
    except Exception:
        return None


def decode_u8(raw: bytes) -> Optional[np.ndarray]:
    body = raw[HEADER_LEN_DEFAULT:]
    need = FULL_H * FULL_W
    if len(body) == need:
        try:
            return np.frombuffer(body, dtype=np.uint8).reshape(FULL_H, FULL_W)
        except ValueError:
            return None
    if len(raw) == need:  # no header
        try:
            return np.frombuffer(raw, dtype=np.uint8).reshape(FULL_H, FULL_W)
        except ValueError:
            return None
    # Try factor inference (regional cropped) — simplified: reject for station extraction reliability
    return None


def decode_cx16(raw: bytes, qf_mask: int = 0) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """Decode 16-bit composite frame.
    Returns (rain_mm_per_h (float32), qf(uint8), status)
    status: 'ok' | 'skip' | 'block-compressed'.
    """
    # Attempt full-frame with 64B header
    body = raw[HEADER_LEN_DEFAULT:]
    need = FULL_H * FULL_W * 2
    candidate = None
    if len(body) == need:
        candidate = body
    elif len(raw) == need:  # assume header absent
        candidate = raw
    else:
        # Heuristic: if size clearly not matching full-frame => likely block-compressed
        return None, None, 'block-compressed'
    try:
        u16 = np.frombuffer(candidate, dtype='>u2').reshape(FULL_H, FULL_W)
    except ValueError:
        return None, None, 'skip'
    qf = ((u16 >> 12) & 0xF).astype(np.uint8)
    raw12 = (u16 & 0x0FFF).astype(np.int32)
    rain = raw12.astype(np.float32) * 0.1
    # Special values
    rain[raw12 == 0xFFA] = 409.0
    mask_nan = (raw12 == 0xFFB) | (raw12 == 0xFFC)
    rain[mask_nan] = np.nan
    if qf_mask:
        rain[(qf & qf_mask) == 0] = np.nan
    return rain, qf, 'ok'


def ensure_header(csv_path: Path, modes: Tuple[str, ...], include_qf: bool):
    if not csv_path.exists():
        return False
    first = csv_path.read_text(encoding='utf-8', errors='ignore').splitlines()[:1]
    if not first:
        return False
    expected_cols = ['datetime', *[f'rainfall_{m}' for m in modes]]
    if include_qf:
        expected_cols.append('qf')
    expected_cols += ['pixel_x', 'pixel_y']
    if first[0].startswith('datetime') and all(c in first[0] for c in ['pixel_x','pixel_y']):
        return True
    # Repair: prepend header line
    content = csv_path.read_text(encoding='utf-8')
    tmp = csv_path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as w:
        w.write(','.join(expected_cols) + '\n')
        for line in content.splitlines():
            if line.strip():
                if line.startswith('datetime'):
                    continue
                w.write(line + ('\n' if not line.endswith('\n') else ''))
    tmp.replace(csv_path)
    return True


def extract(
    tar_path: Path,
    stations: List[Station],
    out_dir: Path,
    modes: Tuple[str, ...],
    start: Optional[datetime],
    end: Optional[datetime],
    resume: bool,
    replace_nodata: bool,
    cx16: bool,
    qf_mask: int,
) -> Dict[str, int]:
    # Open writers
    dedupe: Dict[Tuple[int,int], Set[str]] = {}
    writers: Dict[Tuple[int,int], csv.writer] = {}
    files: Dict[Tuple[int,int], any] = {}
    include_qf = cx16
    header_cols = ['datetime', *[f'rainfall_{m}' for m in modes]] + (['qf'] if include_qf else []) + ['pixel_x','pixel_y']

    for st in stations:
        key = (st.prec_no, st.block_no)
        path = out_dir / f"xrain_prec{st.prec_no}_block{st.block_no:05d}.csv"
        exists = path.exists()
        if resume and exists:
            dedupe[key] = set()
            # Load existing timestamps (first column)
            with path.open('r', encoding='utf-8') as rf:
                r = csv.reader(rf)
                first = next(r, None)
                for i, row in enumerate(r):
                    if not row:
                        continue
                    dedupe[key].add(row[0])
                    if i > 200000:  # safety cap
                        break
        f = path.open('a', encoding='utf-8', newline='')
        w = csv.writer(f)
        if not exists:
            w.writerow(header_cols)
        else:
            ensure_header(path, modes, include_qf)
        writers[key] = w
        files[key] = f
        if key not in dedupe:
            dedupe[key] = set()

    stats = dict(processed=0, frames_ok=0, frames_block=0, frames_skip=0, rows=0, dup=0)
    with tarfile.open(tar_path, 'r') as tf:
        members = [m for m in tf.getmembers() if m.name.endswith('.gz')]
        for m in members:
            dt = parse_dt_from_member(m.name)
            if dt is None:
                continue
            if start and dt < start:
                continue
            if end and dt > end:
                continue
            ex = tf.extractfile(m)
            if ex is None:
                continue
            raw = gzip.decompress(ex.read())
            stats['processed'] += 1
            if cx16:
                rain, qf, status = decode_cx16(raw, qf_mask=qf_mask)
                if status == 'block-compressed':
                    stats['frames_block'] += 1
                    continue  # placeholder until implemented
                if rain is None:
                    stats['frames_skip'] += 1
                    continue
                stats['frames_ok'] += 1
                # For neighborhood sampling treat rain as float32 mm/h
                frame = rain
            else:
                u8 = decode_u8(raw)
                if u8 is None:
                    stats['frames_skip'] += 1
                    continue
                stats['frames_ok'] += 1
                if replace_nodata:
                    frame = u8.astype(np.float32)
                    frame[frame == NODATA_U8] = np.nan
                else:
                    frame = u8
                qf = None
            # Sample stations
            for st in stations:
                # Skip if out-of-bounds (unlikely full frame) 
                if st.py >= frame.shape[0] or st.px >= frame.shape[1]:
                    continue
                key = (st.prec_no, st.block_no)
                ts = dt.isoformat()
                if ts in dedupe[key]:
                    stats['dup'] += 1
                    continue
                dedupe[key].add(ts)
                row_vals = []
                for mname in modes:
                    v = neighborhood_values(frame, st.px, st.py, mode=mname, nodata=NODATA_U8)
                    row_vals.append(v)
                if cx16:
                    # Simple approach: store the n1 pixel QF; could be extended to per-mode
                    qf_val = float(qf[st.py, st.px]) if qf is not None else ''
                else:
                    qf_val = None
                out_row = [ts, *row_vals]
                if cx16:
                    out_row.append(qf_val)
                out_row += [st.px, st.py]
                writers[key].writerow(out_row)
                stats['rows'] += 1
    for f in files.values():
        f.close()
    return stats


def main():
    ap = argparse.ArgumentParser(description="Extract XRAIN per-station time-series (8-bit & 16-bit)")
    ap.add_argument('--xrain-tar', type=Path, help='Single composite tar file (if set overrides --xrain-dir scanning)')
    ap.add_argument('--xrain-dir', type=Path, default=Path('xrain_data_segmented'))
    ap.add_argument('--stations-json', type=Path, default=Path('JMA/legacy_parsed/stations_legacy_normalized_20250914_094552.json'))
    ap.add_argument('--out-dir', type=Path, default=Path('xrain_extracted'))
    ap.add_argument('--only-prec', type=int, nargs='*')
    ap.add_argument('--only-block', type=int, nargs='*')
    ap.add_argument('--limit-stations', type=int)
    ap.add_argument('--modes', type=str, default='n1,n4,n8')
    ap.add_argument('--start', type=str)
    ap.add_argument('--end', type=str)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--replace-nodata', action='store_true')
    ap.add_argument('--cx16', action='store_true', help='Decode 16-bit frames (full-frame only; block-compressed skipped)')
    ap.add_argument('--qf-mask', type=int, default=0, help='Bit mask for QF filtering (non-matching => NaN)')
    ap.add_argument('--max-tars', type=int)
    args = ap.parse_args()

    modes = tuple([m.strip() for m in args.modes.split(',') if m.strip()])
    start_dt = datetime.strptime(args.start, '%Y-%m-%dT%H:%M') if args.start else None
    end_dt = datetime.strptime(args.end, '%Y-%m-%dT%H:%M') if args.end else None
    stations = load_stations_legacy(args.stations_json)
    if args.only_prec:
        stations = [s for s in stations if s.prec_no in set(args.only_prec)]
    if args.only_block:
        stations = [s for s in stations if s.block_no in set(args.only_block)]
    if args.limit_stations:
        stations = stations[:args.limit_stations]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.xrain_tar:
        tar_list = [args.xrain_tar]
    else:
        tar_list = sorted(args.xrain_dir.glob('*/cx_*.tar'))
        if args.max_tars:
            tar_list = tar_list[:args.max_tars]
    agg = dict(processed=0, frames_ok=0, frames_block=0, frames_skip=0, rows=0, dup=0)
    for i, tar_path in enumerate(tar_list, 1):
        print(f"[{i}/{len(tar_list)}] {tar_path}")
        st = extract(
            tar_path, stations, args.out_dir, modes,
            start=start_dt, end=end_dt, resume=args.resume,
            replace_nodata=args.replace_nodata, cx16=args.cx16, qf_mask=args.qf_mask
        )
        for k,v in st.items():
            agg[k] += v
        print(f"  stats: {st}")
    print("TOTAL:", agg)
    if agg['frames_block']>0 and args.cx16:
        print("WARNING: Some frames skipped as block-compressed. Provide block layout spec to implement expansion.")

if __name__ == '__main__':
    main()

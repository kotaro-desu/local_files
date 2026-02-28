#!/usr/bin/env python3
"""
PyXRAIN を用いて公式 16bit (ブロック圧縮含む) XRAIN 合成レーダ雨量を展開し、
指定観測所地点の時系列 (近傍集約) を CSV に書き出すスクリプト。

特長:
 - PyXRAIN.composite による 16bit + ブロック構造復号 (ライブラリに委譲)
 - tar 内 .gz ファイルを逐次展開して一時ファイル経由で解析
 - 各フレームごとに (lon, lat) メッシュを用いて観測所最近傍セルを検索
 - 近傍モード: n1 / n4 / n8 (必要最小限)。加えたい場合は引数で拡張可
 - 欠測は PyXRAIN が NaN 化済み (rainfall 配列)

注意:
 - PyXRAIN は import できる Singularity / コンテナ環境内で実行してください:
   singularity exec transformers-pytorch-gpu_latest.sif \
       python3 xrain/extract_xrain_stations_pyxrain.py (...args...)
 - 1フレーム毎に一時ファイル I/O が発生します。高速化したい場合は PyXRAIN 側が
   bytes 直接受け取れるか調査またはパッチが必要です。
 - 地域サブセット (全国フルでない切り出し) でも lon/lat から動的にインデクス逆算します。

出力列:
 datetime, rainfall_n1, rainfall_n4, rainfall_n8, pixel_x, pixel_y, lon, lat
 (モードは --modes の順。pixel_x/pixel_y はフレーム内インデクス)
"""
from __future__ import annotations
import tarfile, gzip, csv, sys, math, tempfile, os, time
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Set
from datetime import datetime
import argparse
import json
import numpy as np

try:
    from PyXRAIN import composite  # type: ignore
except Exception as e:  # pragma: no cover
    print("[WARN] PyXRAIN import failed. Run inside container with library installed.", file=sys.stderr)
    composite = None  # type: ignore


@dataclass
class Station:
    name: str
    prec_no: int
    block_no: int
    lat: float  # decimal degrees
    lon: float

    @staticmethod
    def from_legacy(row: dict) -> 'Station':
        lat = float(row['lat_deg']) + float(row['lat_min']) / 60.0
        lon = float(row['lon_deg']) + float(row['lon_min']) / 60.0
        return Station(
            name=row['name'],
            prec_no=int(row['prec_no']),
            block_no=int(row['block_no']),
            lat=lat,
            lon=lon,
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


def nearest_index_1d(coord_axis: np.ndarray, value: float) -> Optional[int]:
    """Monotonic axis に対し value に最も近いインデクスを返す。
    coord_axis: shape (N,) or (N+1,)  (edges の場合は中心へ変換)
    """
    if coord_axis.ndim != 1 or len(coord_axis) < 2:
        return None
    # edges の可能性: mesh lon/lat は (H+1, W+1) -> axis は edges
    # ここではそのまま searchsorted し、最終的に clip
    idx = np.searchsorted(coord_axis, value)
    if idx <= 0:
        return 0
    if idx >= len(coord_axis):
        return len(coord_axis) - 2  # edge配列なら -2 でセル左上
    # 近い方を採用 (value が axis[idx-1] と axis[idx] のどちらに近いか)
    left = coord_axis[idx - 1]
    right = coord_axis[idx]
    if abs(value - left) <= abs(value - right):
        return idx - 1
    else:
        return idx - 1  # セル左上に揃える（中心より上/左参照）


def neighborhood(frame: np.ndarray, x: int, y: int, mode: str) -> float:
    H, W = frame.shape
    if x < 0 or y < 0 or x >= W or y >= H:
        return float('nan')
    if mode == 'n1':
        return float(frame[y, x])
    coords: List[Tuple[int, int]]
    if mode == 'n4':
        coords = [(x, y), (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
    elif mode == 'n8':
        coords = [
            (x, y), (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1),
            (x - 1, y - 1), (x + 1, y - 1), (x - 1, y + 1), (x + 1, y + 1),
        ]
    elif mode == 'n4corners':
        coords = [(x - 1, y - 1), (x + 1, y - 1), (x - 1, y + 1), (x + 1, y + 1)]
    else:
        return float('nan')
    vals = []
    for cx, cy in coords:
        if 0 <= cx < W and 0 <= cy < H:
            vals.append(frame[cy, cx])
    if not vals:
        return float('nan')
    arr = np.asarray(vals, dtype=float)
    return float(np.nanmean(arr))


def open_radar_from_bytes(raw: bytes, tmp_dir: Path) -> Optional[object]:
    if composite is None:
        return None
    # Write to NamedTemporaryFile (persist until read)
    # Using deterministic reuse to reduce filesystem churn
    with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix='.bin', delete=False) as tf:
        tf.write(raw)
        tmp_path = tf.name
    try:
        radar = composite(tmp_path, False)
    except Exception as e:
        radar = None
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    return radar


def extract_from_tar(
    tar_path: Path,
    stations: List[Station],
    out_dir: Path,
    modes: Tuple[str,...],
    start: Optional[datetime],
    end: Optional[datetime],
    resume: bool,
    flush_interval: int,
    tmp_dir: Path,
    interval_minutes: int,
) -> Dict[str,int]:
    stats = dict(frames=0, decoded=0, skipped_time=0, skipped_interval=0, station_rows=0, dup=0)
    # Prepare writers
    key_to_writer: Dict[Tuple[int,int], csv.writer] = {}
    key_to_file: Dict[Tuple[int,int], any] = {}
    seen: Dict[Tuple[int,int], Set[str]] = {}
    header = ['datetime', *[f'rainfall_{m}' for m in modes], 'pixel_x','pixel_y','lon','lat']

    for st in stations:
        key = (st.prec_no, st.block_no)
        path = out_dir / f"xrain_prec{st.prec_no}_block{st.block_no:05d}.csv"
        exists = path.exists()
        if resume and exists:
            seen[key] = set()
            try:
                with path.open('r', encoding='utf-8') as rf:
                    r = csv.reader(rf)
                    first = next(r, None)
                    for i, row in enumerate(r):
                        if not row: continue
                        seen[key].add(row[0])
                        if i > 200000: break
            except Exception:
                pass
        else:
            seen[key] = set()
        f = path.open('a', encoding='utf-8', newline='')
        w = csv.writer(f)
        if not exists:
            w.writerow(header)
        key_to_writer[key] = w
        key_to_file[key] = f

    with tarfile.open(tar_path, 'r') as tf:
        members = [m for m in tf.getmembers() if m.name.endswith('.gz')]
        for idx, m in enumerate(members):
            dt = parse_dt_from_member(m.name)
            if dt is None:
                continue
            if start and dt < start:
                stats['skipped_time'] += 1; continue
            if end and dt > end:
                stats['skipped_time'] += 1; continue
            if interval_minutes > 1:
                if dt.minute % interval_minutes != 0 or dt.second != 0:
                    stats['skipped_interval'] += 1
                    continue
            ex = tf.extractfile(m)
            if ex is None: continue
            raw = gzip.decompress(ex.read())
            stats['frames'] += 1
            radar = open_radar_from_bytes(raw, tmp_dir)
            if radar is None:
                continue
            stats['decoded'] += 1
            rain = radar.comp  # 2D float array with NaN
            # Mesh: lon, lat edges shape (H+1, W+1)
            lon_edges, lat_edges = radar.mesh
            # 1D axes (take one row / one column)
            # Assume monotonic increasing
            lon_axis = lon_edges[0, :]
            lat_axis = lat_edges[:, 0]
            H = rain.shape[0]; W = rain.shape[1]

            for st in stations:
                key = (st.prec_no, st.block_no)
                ts = dt.isoformat()
                if ts in seen[key]:
                    stats['dup'] += 1
                    continue
                xi = nearest_index_1d(lon_axis, st.lon)
                yi = nearest_index_1d(lat_axis, st.lat)
                if xi is None or yi is None:
                    continue
                if yi < 0 or yi >= H or xi < 0 or xi >= W:
                    continue
                vals = []
                for mode in modes:
                    vals.append(neighborhood(rain, xi, yi, mode))
                key_to_writer[key].writerow([ts, *vals, xi, yi, st.lon, st.lat])
                seen[key].add(ts)
                stats['station_rows'] += 1
            if flush_interval and (idx + 1) % flush_interval == 0:
                for f in key_to_file.values():
                    f.flush()
    for f in key_to_file.values():
        f.close()
    return stats


def main():
    ap = argparse.ArgumentParser(description="Extract station time-series using PyXRAIN")
    ap.add_argument('--xrain-tar', type=Path, required=True)
    ap.add_argument('--stations-json', type=Path, default=Path('JMA/legacy_parsed/stations_legacy_normalized_20250914_094552.json'))
    ap.add_argument('--out-dir', type=Path, default=Path('xrain_extracted_pyxrain'))
    ap.add_argument('--only-prec', type=int, nargs='*')
    ap.add_argument('--only-block', type=int, nargs='*')
    ap.add_argument('--limit-stations', type=int)
    ap.add_argument('--modes', type=str, default='n1,n4,n8,n4corners')
    ap.add_argument('--start', type=str)
    ap.add_argument('--end', type=str)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--flush-interval', type=int, default=500)
    ap.add_argument('--tmp-dir', type=Path, default=Path('/tmp/xrain_tmp'))
    ap.add_argument('--interval-minutes', type=int, default=1, help='Keep only frames aligned to this minute interval (default 1 = every minute)')
    args = ap.parse_args()

    if composite is None:
        raise SystemExit("PyXRAIN not available. Run inside appropriate container.")

    modes = tuple([m.strip() for m in args.modes.split(',') if m.strip()])
    if args.interval_minutes <= 0:
        raise SystemExit('--interval-minutes must be positive')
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
    args.tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"Stations: {len(stations)}  Modes: {modes}")
    stats = extract_from_tar(
        args.xrain_tar, stations, args.out_dir, modes,
        start=start_dt, end=end_dt, resume=args.resume,
        flush_interval=args.flush_interval, tmp_dir=args.tmp_dir,
        interval_minutes=args.interval_minutes,
    )
    print("DONE stats:", stats)
    if stats['decoded'] == 0:
        print("WARNING: No frames decoded. Verify PyXRAIN + data format.")

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
XRAINデータ（8ビット形式）から各AMeDAS観測所の地点データを抽出してCSVに保存

目的：
- 評価時に毎回tar.gzを展開するのは遅いため、事前に必要な地点のデータを抽出
- 各観測所につき1つのCSVファイルを生成（xrain_prec{prec_no}_block{block_no:05d}.csv）
- 複数の近傍サンプリング手法のデータを同時に保存

出力形式：
datetime,rainfall_n1,rainfall_n4,rainfall_n8,rainfall_n4ring,rainfall_n4corners,pixel_x,pixel_y

注意：
- このXRAINデータは8ビット/ピクセル形式です（シグネチャ0x8001でも実データは8ビット）
- nodata値は128です
"""

import tarfile
import gzip
import csv
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Tuple, Set
import numpy as np
import json
import argparse
import time

sys.path.insert(0, str(Path(__file__).parent))
from geo import latlon_to_xy, neighborhood_values


# XRAINデータ形式パラメータ（8ビット形式）
HEADER_LEN = 64  # 64バイト固定ヘッダー
HEIGHT = 3712
WIDTH = 4757
NODATA_VALUE = 128  # 8ビット形式での欠測値


class Station:
    """AMeDAS観測所情報とピクセル座標"""
    def __init__(self, name: str, lat: float, lon: float, prec_no: int, block_no: int):
        self.name = name
        self.lat = lat
        self.lon = lon
        self.prec_no = prec_no
        self.block_no = block_no
        # ピクセル座標を事前計算（lon, lat順序に注意）
        self.px, self.py = latlon_to_xy(lon, lat, WIDTH, HEIGHT)


def load_stations(json_path: Path) -> List[Station]:
    """stations.jsonから観測所リストを読み込み（legacy形式）"""
    data = json.loads(json_path.read_text(encoding='utf-8'))
    
    stations = []
    for item in data['data']:
        # 緯度経度を度分形式から小数度に変換
        lat = float(item['lat_deg']) + float(item['lat_min']) / 60.0
        lon = float(item['lon_deg']) + float(item['lon_min']) / 60.0
        
        station = Station(
            name=item['name'],
            lat=lat,
            lon=lon,
            prec_no=int(item['prec_no']),
            block_no=int(item['block_no'])
        )
        stations.append(station)
    
    return stations


def filter_stations(
    stations: List[Station],
    only_prec: Optional[List[int]] = None,
    only_block: Optional[List[int]] = None,
    limit: Optional[int] = None,
) -> List[Station]:
    """Filter stations by prec_no / block_no and optionally limit count."""
    out = stations
    if only_prec:
        s = set(only_prec)
        out = [st for st in out if st.prec_no in s]
    if only_block:
        s = set(only_block)
        out = [st for st in out if st.block_no in s]
    if limit is not None:
        out = out[:limit]
    return out


def decode_u8_frame(gz_bytes: bytes) -> Optional[np.ndarray]:
    """
    8ビットXRAINフレームをデコード
    
    Args:
        gz_bytes: gzip圧縮されたバイト列
    
    Returns:
        (H, W)のuint8配列、または失敗時None
    """
    try:
        raw = gzip.decompress(gz_bytes)
    except Exception:
        return None
    
    body = raw[HEADER_LEN:]
    full_expected = HEIGHT * WIDTH
    n = len(body)
    # Fast path: full national grid
    if n == full_expected:
        try:
            return np.frombuffer(body, dtype=np.uint8).reshape((HEIGHT, WIDTH))
        except ValueError:
            return None
    # If raw (no header) matches full grid
    if len(raw) == full_expected and n != full_expected:
        try:
            return np.frombuffer(raw, dtype=np.uint8).reshape((HEIGHT, WIDTH))
        except ValueError:
            pass
    # Attempt to infer sub-grid (regional crop) by factoring
    # Heuristic: look for factor pairs within plausible dimension bounds
    # to keep runtime small, iterate possible heights around sqrt(n)
    import math
    candidates: list[Tuple[int,int]] = []
    # Acceptable dimension range (empirical): 500..6000
    lower, upper = 500, 6000
    root = int(math.isqrt(n))
    span = 500  # search window
    h_start = max(lower, root - span)
    h_end = min(upper, root + span)
    for h in range(h_start, h_end + 1):
        if n % h != 0:
            continue
        w = n // h
        if w < lower or w > upper:
            continue
        candidates.append((h, w))
    # Rank candidates: prefer height close to HEIGHT, then width close to WIDTH
    if candidates:
        candidates.sort(key=lambda hw: (abs(hw[0]-HEIGHT) + abs(hw[1]-WIDTH)))
        h, w = candidates[0]
        try:
            return np.frombuffer(body, dtype=np.uint8).reshape((h, w))
        except ValueError:
            return None
    return None


def parse_datetime_from_filename(filename: str) -> Optional[datetime]:
    """
    ファイル名から日時を抽出
    例: HOKAIDO001-20250511-1040-G000-EL000000.gz -> 2025-05-11 10:40
    """
    try:
        parts = filename.split('-')
        if len(parts) < 3:
            return None
        date_str = parts[1]  # 20250511
        time_str = parts[2]  # 1040
        
        year = int(date_str[0:4])
        month = int(date_str[4:6])
        day = int(date_str[6:8])
        hour = int(time_str[0:2])
        minute = int(time_str[2:4])
        
        return datetime(year, month, day, hour, minute)
    except Exception:
        return None


def extract_station_data_from_tar(
    tar_path: Path,
    stations: List[Station],
    output_dir: Path,
    start_dt: Optional[datetime] = None,
    end_dt: Optional[datetime] = None,
    dedupe_cache: Optional[Dict[Tuple[int,int], Set[str]]] = None,
    flush_interval: int = 500,
    modes = ('n1','n4','n8','n4ring','n4corners'),
) -> Tuple[int,int]:
    """
    1つのtarファイルから全観測所のデータを抽出してCSVに追記
    """
    # 各観測所のCSVファイルを開く（追記モード）
    csv_files = {}
    csv_writers = {}
    
    for station in stations:
        csv_path = output_dir / f"xrain_prec{station.prec_no}_block{station.block_no:05d}.csv"
        file_exists = csv_path.exists()
        # Initialize dedupe set per station
        if dedupe_cache is not None and (station.prec_no, station.block_no) not in dedupe_cache:
            dedupe_cache[(station.prec_no, station.block_no)] = set()
        # If file exists ensure header present; if missing, repair in-place
        if file_exists:
            need_repair = False
            try:
                with csv_path.open('r', encoding='utf-8') as rfchk:
                    first_line = rfchk.readline().strip()
                    if first_line and not first_line.startswith('datetime'):
                        need_repair = True
            except Exception:
                pass
            if need_repair:
                tmp_path = csv_path.with_suffix('.tmp')
                try:
                    with csv_path.open('r', encoding='utf-8') as rfo, tmp_path.open('w', encoding='utf-8', newline='') as wfo:
                        w = csv.writer(wfo)
                        w.writerow(['datetime', *[f'rainfall_{m}' for m in modes], 'pixel_x', 'pixel_y'])
                        for line in rfo:
                            line_stripped = line.strip()
                            if not line_stripped:
                                continue
                            # avoid duplicating header if somehow present later
                            if line_stripped.startswith('datetime'):
                                continue
                            wfo.write(line if line.endswith('\n') else line + '\n')
                    tmp_path.replace(csv_path)
                except Exception:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)  # type: ignore
        # If file exists and we want dedupe, load existing datetimes (first column) after potential repair
        if file_exists and dedupe_cache is not None:
            try:
                with csv_path.open('r', encoding='utf-8') as rf:
                    reader = csv.reader(rf)
                    header = next(reader, None)
                    for i, row in enumerate(reader):
                        if not row:
                            continue
                        # Limit size of cached timestamps to avoid memory blow-up
                        if i > 200000:  # safeguard
                            break
                        dedupe_cache[(station.prec_no, station.block_no)].add(row[0])
            except Exception:
                pass
        f = csv_path.open('a', encoding='utf-8', newline='')
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['datetime', *[f'rainfall_{m}' for m in modes], 'pixel_x', 'pixel_y'])
        csv_files[station] = f
        csv_writers[station] = writer
    
    try:
        # tarファイル内の全フレームを処理
        with tarfile.open(tar_path, 'r') as tar:
            members = [m for m in tar.getmembers() if m.name.endswith('.gz')]
            total = len(members)
            print(f"  Processing {total} frames in {tar_path.name}...")
            written = 0
            skipped_time = 0
            skipped_dup = 0
            t0 = time.time()
            for i, member in enumerate(members):
                dt = parse_datetime_from_filename(member.name)
                if dt is None:
                    continue
                if start_dt and dt < start_dt:
                    skipped_time += 1
                    continue
                if end_dt and dt > end_dt:
                    skipped_time += 1
                    continue
                gz = tar.extractfile(member)
                if gz is None:
                    continue
                rain_frame = decode_u8_frame(gz.read())
                if rain_frame is None:
                    continue
                # Per station sampling
                for st in stations:
                    # Skip if station pixel outside current frame bounds
                    if st.py >= rain_frame.shape[0] or st.px >= rain_frame.shape[1]:
                        continue
                    ts_iso = dt.isoformat()
                    # Dedupe check
                    if dedupe_cache is not None:
                        key = (st.prec_no, st.block_no)
                        if ts_iso in dedupe_cache[key]:
                            skipped_dup += 1
                            continue
                        dedupe_cache[key].add(ts_iso)
                    vals = {}
                    for m in modes:
                        vals[m] = neighborhood_values(
                            rain_frame, st.px, st.py,
                            mode=m, nodata=NODATA_VALUE
                        )
                    csv_writers[st].writerow([
                        ts_iso,
                        *[vals.get(m, '') for m in modes],
                        st.px, st.py
                    ])
                    written += 1
                if (i + 1) % 500 == 0:
                    elapsed = time.time() - t0
                    fps = (i+1)/elapsed if elapsed>0 else 0
                    print(f"    {i+1}/{total} frames ({fps:.1f} fps) written_rows={written} skipped_time={skipped_time} skipped_dup={skipped_dup}")
                if flush_interval and (i + 1) % flush_interval == 0:
                    for f in csv_files.values():
                        f.flush()
            return written, skipped_dup
    
    finally:
        for f in csv_files.values():
            f.close()


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M")


def main():
    ap = argparse.ArgumentParser(description="Extract per-station XRAIN (8-bit) time-series to CSV")
    ap.add_argument('--xrain-dir', type=Path, default=Path('xrain_data_segmented'))
    ap.add_argument('--stations-json', type=Path, default=Path('JMA/legacy_parsed/stations_legacy_normalized_20250914_094552.json'))
    ap.add_argument('--out-dir', type=Path, default=Path('xrain_extracted'))
    ap.add_argument('--only-prec', type=int, nargs='*')
    ap.add_argument('--only-block', type=int, nargs='*')
    ap.add_argument('--limit-stations', type=int)
    ap.add_argument('--start', type=str, help='ISO-like (YYYY-MM-DDTHH:MM) inclusive')
    ap.add_argument('--end', type=str, help='ISO-like (YYYY-MM-DDTHH:MM) inclusive')
    ap.add_argument('--max-tars', type=int, help='Process at most this many tar files')
    ap.add_argument('--resume', action='store_true', help='Skip already present timestamps')
    ap.add_argument('--flush-interval', type=int, default=500)
    ap.add_argument('--modes', type=str, default='n1,n4,n8,n4ring,n4corners')
    ap.add_argument('--repair-headers', action='store_true', help='Scan out-dir and repair missing headers only, then exit')
    args = ap.parse_args()

    modes = tuple([m.strip() for m in args.modes.split(',') if m.strip()])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading stations from {args.stations_json} ...")
    stations = filter_stations(
        load_stations(args.stations_json),
        only_prec=args.only_prec,
        only_block=args.only_block,
        limit=args.limit_stations,
    )
    print(f"Using {len(stations)} stations")

    start_dt = parse_dt(args.start) if args.start else None
    end_dt = parse_dt(args.end) if args.end else None
    if end_dt and start_dt and end_dt < start_dt:
        raise SystemExit("end < start")

    # Header repair mode
    if getattr(args, 'repair_headers', False):
        repaired = 0
        for f in args.out_dir.glob('xrain_prec*_block*.csv'):
            try:
                with f.open('r', encoding='utf-8') as rf:
                    first = rf.readline().strip()
                if first and not first.startswith('datetime'):
                    # Reuse minimal repair logic
                    lines = f.read_text(encoding='utf-8').splitlines()
                    tmp = f.with_suffix('.tmp')
                    with tmp.open('w', encoding='utf-8', newline='') as wfo:
                        w = csv.writer(wfo)
                        w.writerow(['datetime', *[f'rainfall_{m}' for m in modes], 'pixel_x', 'pixel_y'])
                        for line in lines:
                            if line.startswith('datetime') or not line.strip():
                                continue
                            wfo.write(line if line.endswith('\n') else line + '\n')
                    tmp.replace(f)
                    repaired += 1
            except Exception:
                continue
        print(f"Repaired headers in {repaired} files.")
        return

    tar_files = sorted(args.xrain_dir.glob('*/cx_*.tar'))
    if args.max_tars:
        tar_files = tar_files[:args.max_tars]
    print(f"Found {len(tar_files)} tar files to process")

    dedupe_cache: Optional[Dict[Tuple[int,int], Set[str]]] = {} if args.resume else None

    total_rows = 0
    total_dup = 0
    for i, tar_path in enumerate(tar_files, 1):
        print(f"\n[{i}/{len(tar_files)}] {tar_path.relative_to(args.xrain_dir)}")
        try:
            w, d = extract_station_data_from_tar(
                tar_path, stations, args.out_dir,
                start_dt=start_dt, end_dt=end_dt,
                dedupe_cache=dedupe_cache,
                flush_interval=args.flush_interval,
                modes=modes,
            )
            total_rows += w
            total_dup += d
        except KeyboardInterrupt:
            print("Interrupted. Writing summary...")
            break
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
    print(f"\nDone. rows_written={total_rows} skipped_duplicates={total_dup}")


if __name__ == '__main__':
    main()

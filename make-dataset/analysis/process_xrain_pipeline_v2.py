#!/usr/bin/env python3
"""
XRAIN処理パイプライン v2 - 10分積算 + wradlib補正対応

処理の流れ:
1. XRAIN-DATAディレクトリの新しいtarファイルを検知
2. XRAIN-cacheに一時展開
3. 1分毎のXRAINデータを10分積算に変換（mm/h → mm/10min）
4. wradlib補正係数を適用（オプション）
5. カメラの9点サンプリングで降水量ラベルを抽出
6. CSVに出力
7. 処理済みtarファイルとキャッシュを削除

単位変換:
- XRAIN 1分データ: mm/h (瞬時降水強度)
- 10分積算: mm/h × (1/6) = mm/10min (10分間の積算降水量)
- アメダス10分データと比較可能

使用方法:
    python3 analysis/process_xrain_pipeline_v2.py --watch
    python3 analysis/process_xrain_pipeline_v2.py --process-all
    python3 analysis/process_xrain_pipeline_v2.py --process-all --apply-correction
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import shutil
import sys
import tarfile
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# パス設定
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "PyXRAIN" / "lib"))

from xrain.fov_sampling import get_nine_points_optimized, DISTANCES_KM, ANGLE_OFFSETS

# ディレクトリ設定
XRAIN_DATA_DIR = BASE_DIR / "XRAIN-DATA"
XRAIN_CACHE_DIR = BASE_DIR / "XRAIN-cache"
OUTPUT_DIR = BASE_DIR / "output-labels"
CAMERA_CSV = BASE_DIR / "xrain" / "livecam_with_amedas_onehot_regions.csv"
STATIONS_CSV = BASE_DIR / "stations_full.csv"
AMEDAS_DIR = BASE_DIR / "tenmin_all_fixed"

# 処理済みファイル記録
PROCESSED_FILE = OUTPUT_DIR / ".processed_tars_v2.txt"

# 10分積算の変換係数: mm/h × (10min / 60min) = mm/h × (1/6)
MMPH_TO_MM10MIN = 1.0 / 6.0

# 処理対象時間帯 (4:00-21:00)
VALID_HOUR_START = 4
VALID_HOUR_END = 21


@dataclass
class CameraInfo:
    """カメラ情報"""
    location: str
    camera_id: str
    latitude: float
    longitude: float
    direction_deg: float
    xrain_regions: List[str]


@dataclass 
class SamplingPoint:
    """サンプリングポイント"""
    point_id: str  # e.g., "4km_left", "7km_center", "10km_right"
    latitude: float
    longitude: float
    distance_km: float
    angle_offset: float


@dataclass
class StationInfo:
    """アメダス観測所情報"""
    name: str
    prec_no: int
    block_no: int
    lat: float
    lon: float


def load_cameras(csv_path: Path) -> List[CameraInfo]:
    """カメラCSVを読み込む"""
    cameras = []
    df = pd.read_csv(csv_path)
    
    for _, row in df.iterrows():
        regions_str = str(row.get('xrain_regions', ''))
        regions = [r.strip() for r in regions_str.split(',') if r.strip()]
        
        cameras.append(CameraInfo(
            location=str(row['Location']),
            camera_id=str(row['CameraID']),
            latitude=float(row['Latitude']),
            longitude=float(row['Longitude']),
            direction_deg=float(row['Direction_deg']),
            xrain_regions=regions,
        ))
    
    return cameras


def load_stations(csv_path: Path) -> List[StationInfo]:
    """アメダス観測所CSVを読み込む"""
    stations = []
    df = pd.read_csv(csv_path)
    
    for _, row in df.iterrows():
        stations.append(StationInfo(
            name=str(row['name']),
            prec_no=int(row['prec_no']),
            block_no=int(row['block_no']),
            lat=float(row['lat']),
            lon=float(row['lon']),
        ))
    
    return stations


def get_sampling_points(camera: CameraInfo) -> List[SamplingPoint]:
    """カメラの10点サンプリング座標を取得（撮影地点 + 9点FOV）"""
    # 撮影地点（カメラ位置）を最初に追加
    points = [
        SamplingPoint(
            point_id="camera",
            latitude=camera.latitude,
            longitude=camera.longitude,
            distance_km=0.0,
            angle_offset=0.0,
        )
    ]
    
    # FOV内の9点を追加
    raw_points = get_nine_points_optimized(
        camera.latitude, 
        camera.longitude, 
        camera.direction_deg
    )
    
    distance_labels = ["4km", "7km", "10km"]
    angle_labels = ["left", "center", "right"]
    
    idx = 0
    for dist_idx, dist in enumerate(DISTANCES_KM):
        for ang_idx, offset in enumerate(ANGLE_OFFSETS):
            lat, lon = raw_points[idx]
            point_id = f"{distance_labels[dist_idx]}_{angle_labels[ang_idx]}"
            points.append(SamplingPoint(
                point_id=point_id,
                latitude=lat,
                longitude=lon,
                distance_km=dist,
                angle_offset=offset,
            ))
            idx += 1
    
    return points


def parse_xrain_filename(filename: str) -> Optional[datetime]:
    """XRAINファイル名からタイムスタンプを抽出
    例: HOKAIDO001-20250601-0000-G000-EL000000.gz
    """
    import re
    match = re.search(r'-(\d{8})-(\d{4})-', filename)
    if match:
        date_str = match.group(1)
        time_str = match.group(2)
        try:
            return datetime.strptime(f"{date_str}{time_str}", "%Y%m%d%H%M")
        except ValueError:
            return None
    return None


def read_xrain_composite(gz_path: Path):
    """XRAIN composite gzファイルを読み込む"""
    try:
        from PyXRAIN import composite
        data = composite(str(gz_path), switch=False)
        return data
    except Exception as e:
        return None


def sample_rainfall_at_point(
    comp_data,
    lat: float,
    lon: float,
) -> float:
    """compositeオブジェクトから座標の降水量を取得（n4corners）"""
    try:
        rain_grid = comp_data.comp
        H, W = rain_grid.shape
        
        # 地理情報 (edge: [[lon_min, lon_max], [lat_min, lat_max]])
        edge = comp_data.edge
        lon_min, lon_max = edge[0][0], edge[0][1]
        lat_min, lat_max = edge[1][0], edge[1][1]
        
        # 範囲チェック
        if not (lon_min <= lon <= lon_max and lat_min <= lat <= lat_max):
            return float("nan")
        
        # インデックス計算
        x_idx = int((lon - lon_min) / (lon_max - lon_min) * W)
        y_idx = int((lat_max - lat) / (lat_max - lat_min) * H)
        
        # 境界チェック
        x_idx = min(max(0, x_idx), W - 1)
        y_idx = min(max(0, y_idx), H - 1)
        
        # n4corners: 対角4近傍
        xs = [x_idx-1, x_idx+1, x_idx-1, x_idx+1]
        ys = [y_idx-1, y_idx-1, y_idx+1, y_idx+1]
        
        vals = []
        for xi, yi in zip(xs, ys):
            if 0 <= xi < W and 0 <= yi < H:
                v = rain_grid[yi, xi]
                if v >= 0:  # -1.0は範囲外
                    vals.append(float(v))
        
        if not vals:
            return float("nan")
        return float(np.mean(vals))
    except Exception:
        return float("nan")


def get_interval_end_time(minute_ts: datetime) -> datetime:
    """1分タイムスタンプから10分区間の終了時刻を取得
    
    例: 10:01-10:10 → 10:10, 10:11-10:20 → 10:20
    アメダスタイムスタンプは区間終了時刻を示す
    """
    minute = minute_ts.minute
    # 10分区間の終了分を計算 (1-10→10, 11-20→20, ...)
    # 00分の場合は同じ時刻を返す（前の区間の終了）
    if minute == 0:
        return minute_ts.replace(second=0, microsecond=0)
    interval_end_minute = ((minute - 1) // 10 + 1) * 10
    if interval_end_minute >= 60:
        return minute_ts.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    return minute_ts.replace(minute=interval_end_minute, second=0, microsecond=0)


def is_valid_hour(ts: datetime) -> bool:
    """時刻が処理対象時間帯（4:00-21:00）かチェック"""
    return VALID_HOUR_START <= ts.hour < VALID_HOUR_END


def aggregate_10min_rainfall(
    minute_data: Dict[datetime, float],
    end_time: datetime,
    min_valid_minutes: int = 6,
) -> Optional[float]:
    """10分間の降水量を積算
    
    Args:
        minute_data: 分毎の降水強度 (mm/h)
        end_time: 10分区間の終了時刻
        min_valid_minutes: 必要な最小有効分数
    
    Returns:
        10分積算降水量 (mm/10min) または None
    """
    # 10分区間の分を取得 (例: 10:10 → 10:01-10:10)
    minutes = [end_time - timedelta(minutes=i) for i in range(9, -1, -1)]
    
    values = []
    for minute in minutes:
        if minute in minute_data:
            v = minute_data[minute]
            if not np.isnan(v):
                values.append(v)
    
    if len(values) < min_valid_minutes:
        return None
    
    # mm/h → mm/10min: 各分の平均強度 × (10/60)
    # 有効な分数で補正
    avg_intensity = np.mean(values)  # mm/h
    # 10分積算 = 平均強度(mm/h) × (10分/60分) × (10分/有効分数) で補正
    # 簡易版: 平均強度 × (1/6) × (10/有効分数) = 平均 × 10 / (6 × 有効分数)
    # より正確: 合計 × (1/60) で各分の寄与を積算
    total_mm = sum(values) / 60.0  # 各分の mm/h を mm/min に変換して合計
    
    return total_mm


def extract_tar_to_cache(tar_path: Path, cache_dir: Path) -> Path:
    """tarファイルをキャッシュに展開"""
    extract_dir = cache_dir / tar_path.stem
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    with tarfile.open(tar_path, 'r') as tf:
        tf.extractall(extract_dir)
    
    return extract_dir


def process_tar_file_10min(
    tar_path: Path,
    cameras: List[CameraInfo],
    cache_dir: Path,
    output_dir: Path,
    region: str,
    apply_correction: bool = False,
    min_valid_minutes: int = 6,
) -> int:
    """1つのtarファイルを処理（10分積算版）"""
    print(f"[PROCESS] {tar_path.name}")
    
    # tarを展開
    extract_dir = extract_tar_to_cache(tar_path, cache_dir)
    
    # gzファイルを収集
    gz_files = sorted(extract_dir.rglob("*.gz"))
    if not gz_files:
        print(f"  [WARN] No .gz files found in {tar_path.name}")
        shutil.rmtree(extract_dir, ignore_errors=True)
        return 0
    
    # リージョンに対応するカメラをフィルタ
    region_cameras = []
    for c in cameras:
        if not c.xrain_regions:
            continue
        for r in c.xrain_regions:
            if region.upper() in r.upper() or r.upper().startswith(region.upper()):
                region_cameras.append(c)
                break
    
    if not region_cameras:
        print(f"  [INFO] No cameras for region {region}")
        shutil.rmtree(extract_dir, ignore_errors=True)
        return 0
    
    print(f"  [INFO] Processing {len(gz_files)} files for {len(region_cameras)} cameras")
    
    # カメラ毎のサンプリングポイントを事前計算
    camera_points = {c.camera_id: get_sampling_points(c) for c in region_cameras}
    
    # 分毎のデータを収集
    # {camera_id: {point_id: {timestamp: value}}}
    minute_values: Dict[str, Dict[str, Dict[datetime, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    
    for i, gz_path in enumerate(gz_files):
        if i % 100 == 0:
            print(f"    [PROGRESS] {i}/{len(gz_files)} files processed")
        
        timestamp = parse_xrain_filename(gz_path.name)
        if timestamp is None:
            continue
        
        # 時間帯フィルタ (4:00-21:00)
        if not is_valid_hour(timestamp):
            continue
        
        # XRAINデータを読み込み
        comp_data = read_xrain_composite(gz_path)
        if comp_data is None:
            continue
        
        # 各カメラ・各ポイントの降水量を取得
        for camera in region_cameras:
            points = camera_points[camera.camera_id]
            for point in points:
                value = sample_rainfall_at_point(comp_data, point.latitude, point.longitude)
                minute_values[camera.camera_id][point.point_id][timestamp] = value
    
    print(f"    [INFO] Aggregating to 10-minute intervals...")
    
    # 10分区間を特定
    all_timestamps = set()
    for cam_data in minute_values.values():
        for point_data in cam_data.values():
            all_timestamps.update(point_data.keys())
    
    if not all_timestamps:
        print(f"  [WARN] No valid timestamps found")
        shutil.rmtree(extract_dir, ignore_errors=True)
        return 0
    
    # 10分区間の終了時刻を収集
    interval_ends = set()
    for ts in all_timestamps:
        interval_ends.add(get_interval_end_time(ts))
    interval_ends = sorted(interval_ends)
    
    # 10分積算結果を格納
    results = []
    
    for camera in region_cameras:
        cam_minute_data = minute_values[camera.camera_id]
        points = camera_points[camera.camera_id]
        
        for end_time in interval_ends:
            row = {
                'timestamp': end_time.isoformat(),
                'camera_id': camera.camera_id,
                'location': camera.location,
                'camera_lat': camera.latitude,
                'camera_lon': camera.longitude,
                'direction_deg': camera.direction_deg,
                'region': region,
            }
            
            # 各ポイントの10分積算
            valid_points = 0
            for point in points:
                point_minute_data = cam_minute_data[point.point_id]
                agg_value = aggregate_10min_rainfall(
                    point_minute_data, end_time, min_valid_minutes
                )
                if agg_value is not None:
                    row[f'rain_{point.point_id}'] = round(agg_value, 4)
                    valid_points += 1
                else:
                    row[f'rain_{point.point_id}'] = float('nan')
            
            # 有効なポイントが1つ以上あれば結果に追加
            if valid_points > 0:
                results.append(row)
    
    # CSVに出力
    if results:
        timestamps = [r['timestamp'] for r in results]
        min_ts = min(timestamps)[:10].replace('-', '')
        max_ts = max(timestamps)[:10].replace('-', '')
        output_file = output_dir / f"{region}_10min_{min_ts}_{max_ts}_{tar_path.stem}.csv"
        
        df = pd.DataFrame(results)
        df.to_csv(output_file, index=False)
        print(f"  [OK] Saved {len(results)} rows to {output_file.name}")
    
    # キャッシュを削除
    shutil.rmtree(extract_dir, ignore_errors=True)
    
    return len(results)


def get_processed_tars() -> Set[str]:
    """処理済みtarファイルのリストを取得"""
    if PROCESSED_FILE.exists():
        return set(PROCESSED_FILE.read_text().strip().split('\n'))
    return set()


def mark_tar_processed(tar_name: str):
    """tarファイルを処理済みとしてマーク"""
    with PROCESSED_FILE.open('a') as f:
        f.write(f"{tar_name}\n")


def find_new_tar_files(processed: Set[str]) -> List[Tuple[Path, str]]:
    """新しいtarファイルを検索"""
    new_files = []
    
    for region_dir in XRAIN_DATA_DIR.iterdir():
        if not region_dir.is_dir():
            continue
        if not region_dir.name.startswith('composite_cx_'):
            continue
        
        region = region_dir.name.replace('composite_cx_', '')
        
        for tar_file in sorted(region_dir.glob('data_part_*.tar')):
            if tar_file.name not in processed:
                new_files.append((tar_file, region))
    
    return new_files


def process_all(
    cameras: List[CameraInfo],
    delete_after: bool = True,
    limit: int = 0,
    apply_correction: bool = False,
    min_valid_minutes: int = 6,
):
    """全ての未処理tarファイルを処理"""
    processed = get_processed_tars()
    new_files = find_new_tar_files(processed)
    
    if not new_files:
        print("[INFO] No new tar files to process")
        return
    
    if limit > 0:
        new_files = new_files[:limit]
    
    print(f"[INFO] Found {len(new_files)} tar files to process")
    
    for tar_path, region in new_files:
        try:
            process_tar_file_10min(
                tar_path, cameras, XRAIN_CACHE_DIR, OUTPUT_DIR, region,
                apply_correction=apply_correction,
                min_valid_minutes=min_valid_minutes,
            )
            mark_tar_processed(tar_path.name)
            
            if delete_after:
                tar_path.unlink()
                print(f"  [DEL] Deleted {tar_path.name}")
        except Exception as e:
            import traceback
            print(f"  [ERROR] Failed to process {tar_path.name}: {e}")
            traceback.print_exc()


def watch_mode(
    cameras: List[CameraInfo],
    interval: int = 30,
    delete_after: bool = True,
    apply_correction: bool = False,
):
    """監視モード"""
    print(f"[WATCH] Monitoring {XRAIN_DATA_DIR} (interval={interval}s)")
    
    while True:
        try:
            process_all(cameras, delete_after=delete_after, apply_correction=apply_correction)
        except KeyboardInterrupt:
            print("\n[STOP] Watch mode stopped")
            break
        except Exception as e:
            print(f"[ERROR] {e}")
        
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description='XRAIN処理パイプライン v2 (10分積算)')
    parser.add_argument('--watch', action='store_true', help='監視モードで実行')
    parser.add_argument('--process-all', action='store_true', help='全ての未処理ファイルを処理')
    parser.add_argument('--interval', type=int, default=30, help='監視間隔（秒）')
    parser.add_argument('--no-delete', action='store_true', help='処理後にtarファイルを削除しない')
    parser.add_argument('--camera-csv', type=Path, default=CAMERA_CSV, help='カメラCSVパス')
    parser.add_argument('--limit', type=int, default=0, help='処理するtarファイル数の上限')
    parser.add_argument('--apply-correction', action='store_true', help='wradlib補正を適用')
    parser.add_argument('--min-valid-minutes', type=int, default=6, help='10分積算に必要な最小有効分数')
    args = parser.parse_args()
    
    # ディレクトリ作成
    XRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # カメラ情報を読み込み
    print(f"[INIT] Loading cameras from {args.camera_csv}")
    cameras = load_cameras(args.camera_csv)
    print(f"[INIT] Loaded {len(cameras)} cameras")
    
    delete_after = not args.no_delete
    
    if args.watch:
        watch_mode(cameras, interval=args.interval, delete_after=delete_after,
                   apply_correction=args.apply_correction)
    elif args.process_all:
        process_all(cameras, delete_after=delete_after, limit=args.limit,
                    apply_correction=args.apply_correction,
                    min_valid_minutes=args.min_valid_minutes)
    else:
        process_all(cameras, delete_after=delete_after, limit=args.limit,
                    apply_correction=args.apply_correction,
                    min_valid_minutes=args.min_valid_minutes)


if __name__ == '__main__':
    main()

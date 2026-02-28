#!/usr/bin/env python3
"""
XRAIN処理パイプライン

処理の流れ:
1. XRAIN-DATAディレクトリの新しいtarファイルを検知
2. XRAIN-cacheに一時展開
3. カメラの9点サンプリングで降水量ラベルを抽出
4. CSVに出力
5. 処理済みtarファイルとキャッシュを削除

使用方法:
    python3 analysis/process_xrain_pipeline.py --watch
    python3 analysis/process_xrain_pipeline.py --process-all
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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# パス設定
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "PyXRAIN" / "lib"))

from xrain.fov_sampling import get_nine_points_optimized, DISTANCES_KM, ANGLE_OFFSETS
# geo.pyは使用しなくなった（PyXRAINの座標変換を使用）

# ディレクトリ設定
XRAIN_DATA_DIR = BASE_DIR / "XRAIN-DATA"
XRAIN_CACHE_DIR = BASE_DIR / "XRAIN-cache"
OUTPUT_DIR = BASE_DIR / "output-labels"
CAMERA_CSV = BASE_DIR / "xrain" / "livecam_with_amedas_onehot_regions.csv"

# 処理済みファイル記録
PROCESSED_FILE = OUTPUT_DIR / ".processed_tars.txt"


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


def get_sampling_points(camera: CameraInfo) -> List[SamplingPoint]:
    """カメラの9点サンプリング座標を取得"""
    raw_points = get_nine_points_optimized(
        camera.latitude, 
        camera.longitude, 
        camera.direction_deg
    )
    
    points = []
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
    例: composite_cx_HOKAIDO001-20250601-0000-G001-EL000000.gz
    """
    import re
    # パターン: YYYYMMDD-HHMM
    match = re.search(r'-(\d{8})-(\d{4})-', filename)
    if match:
        date_str = match.group(1)
        time_str = match.group(2)
        try:
            return datetime.strptime(f"{date_str}{time_str}", "%Y%m%d%H%M")
        except ValueError:
            return None
    return None


def read_xrain_composite(gz_path: Path) -> Optional[Tuple[np.ndarray, object]]:
    """XRAIN composite gzファイルを読み込む
    Returns: (rain_grid, composite_object) または None
    """
    try:
        from PyXRAIN import composite
        data = composite(str(gz_path), switch=False)
        # comp属性が降水量データ (mm/h)
        # -1.0 は観測範囲外を示す
        rain = data.comp.copy()
        rain[rain < 0] = np.nan  # 範囲外をNaNに
        return rain, data
    except Exception as e:
        print(f"  [WARN] Failed to read {gz_path.name}: {e}")
        return None


def sample_rainfall_at_point_pyxrain(
    comp_data: object,
    lat: float,
    lon: float,
) -> float:
    """PyXRAINのcompositeオブジェクトを使って座標から降水量を取得（n4corners）"""
    try:
        rain_grid = comp_data.comp
        H, W = rain_grid.shape
        
        # compositeの地理情報を取得
        # edge: [lon_min, lon_max, lat_min, lat_max]
        # nmesh: [num_lon, num_lat]
        lon_min, lon_max = comp_data.edge[0], comp_data.edge[1]
        lat_min, lat_max = comp_data.edge[2], comp_data.edge[3]
        
        # 範囲チェック
        if not (lon_min <= lon <= lon_max and lat_min <= lat <= lat_max):
            return float("nan")
        
        # インデックス計算
        x_idx = int((lon - lon_min) / (lon_max - lon_min) * W)
        y_idx = int((lat_max - lat) / (lat_max - lat_min) * H)  # 緯度は上から下
        
        # 範囲チェック
        if not (0 <= y_idx < H and 0 <= x_idx < W):
            return float("nan")
        
        # n4corners: 対角4近傍（左上、右上、左下、右下）
        xs = [x_idx-1, x_idx+1, x_idx-1, x_idx+1]
        ys = [y_idx-1, y_idx-1, y_idx+1, y_idx+1]
        
        vals = []
        for xi, yi in zip(xs, ys):
            if 0 <= xi < W and 0 <= yi < H:
                v = rain_grid[yi, xi]
                if v >= 0:  # -1.0 は範囲外
                    vals.append(float(v))
        
        if not vals:
            return float("nan")
        return float(np.mean(vals))
    except Exception:
        return float("nan")


def extract_tar_to_cache(tar_path: Path, cache_dir: Path) -> Path:
    """tarファイルをキャッシュに展開"""
    extract_dir = cache_dir / tar_path.stem
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    with tarfile.open(tar_path, 'r') as tf:
        tf.extractall(extract_dir)
    
    return extract_dir


def process_tar_file(
    tar_path: Path,
    cameras: List[CameraInfo],
    cache_dir: Path,
    output_dir: Path,
    region: str,
) -> int:
    """1つのtarファイルを処理"""
    print(f"[PROCESS] {tar_path.name}")
    
    # tarを展開
    extract_dir = extract_tar_to_cache(tar_path, cache_dir)
    
    # gzファイルを収集
    gz_files = sorted(extract_dir.rglob("*.gz"))
    if not gz_files:
        print(f"  [WARN] No .gz files found in {tar_path.name}")
        shutil.rmtree(extract_dir, ignore_errors=True)
        return 0
    
    # このリージョンに対応するカメラをフィルタ
    # CSVのリージョン名は HOKAIDO001 形式、ディレクトリは HOKAIDO 形式
    # 部分一致でマッチング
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
    
    # 各カメラのサンプリングポイントを事前計算
    camera_points = {c.camera_id: get_sampling_points(c) for c in region_cameras}
    
    # 結果を格納
    results = []
    processed_count = 0
    
    for i, gz_path in enumerate(gz_files):
        if i % 100 == 0:
            print(f"    [PROGRESS] {i}/{len(gz_files)} files processed")
        
        timestamp = parse_xrain_filename(gz_path.name)
        if timestamp is None:
            continue
        
        # XRAINデータを読み込み
        read_result = read_xrain_composite(gz_path)
        if read_result is None:
            continue
        rain_grid, comp_data = read_result
        
        # 各カメラについてサンプリング
        for camera in region_cameras:
            points = camera_points[camera.camera_id]
            
            row = {
                'timestamp': timestamp.isoformat(),
                'camera_id': camera.camera_id,
                'location': camera.location,
                'camera_lat': camera.latitude,
                'camera_lon': camera.longitude,
                'direction_deg': camera.direction_deg,
                'region': region,
            }
            
            # 9点の降水量を追加（PyXRAINの座標変換を使用）
            for point in points:
                value = sample_rainfall_at_point_pyxrain(
                    comp_data, point.latitude, point.longitude
                )
                row[f'rain_{point.point_id}'] = value if not np.isnan(value) else 0.0
            
            results.append(row)
        
        processed_count += 1
    
    # CSVに出力
    if results:
        # 出力ファイル名: region_YYYYMMDD_YYYYMMDD.csv
        timestamps = [r['timestamp'] for r in results]
        min_ts = min(timestamps)[:10].replace('-', '')
        max_ts = max(timestamps)[:10].replace('-', '')
        output_file = output_dir / f"{region}_{min_ts}_{max_ts}_{tar_path.stem}.csv"
        
        df = pd.DataFrame(results)
        df.to_csv(output_file, index=False)
        print(f"  [OK] Saved {len(results)} rows to {output_file.name}")
    
    # キャッシュを削除
    shutil.rmtree(extract_dir, ignore_errors=True)
    
    return processed_count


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


def process_all(cameras: List[CameraInfo], delete_after: bool = True, limit: int = 0):
    """全ての未処理tarファイルを処理
    
    Args:
        cameras: カメラ情報リスト
        delete_after: 処理後にtarファイルを削除するか
        limit: 処理するファイル数の上限 (0=無制限)
    """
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
            process_tar_file(tar_path, cameras, XRAIN_CACHE_DIR, OUTPUT_DIR, region)
            mark_tar_processed(tar_path.name)
            
            if delete_after:
                tar_path.unlink()
                print(f"  [DEL] Deleted {tar_path.name}")
        except Exception as e:
            print(f"  [ERROR] Failed to process {tar_path.name}: {e}")


def watch_mode(cameras: List[CameraInfo], interval: int = 30, delete_after: bool = True):
    """監視モード: 新しいtarファイルを検知して処理"""
    print(f"[WATCH] Monitoring {XRAIN_DATA_DIR} (interval={interval}s)")
    
    while True:
        try:
            process_all(cameras, delete_after=delete_after)
        except KeyboardInterrupt:
            print("\n[STOP] Watch mode stopped")
            break
        except Exception as e:
            print(f"[ERROR] {e}")
        
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description='XRAIN処理パイプライン')
    parser.add_argument('--watch', action='store_true', help='監視モードで実行')
    parser.add_argument('--process-all', action='store_true', help='全ての未処理ファイルを処理')
    parser.add_argument('--interval', type=int, default=30, help='監視間隔（秒）')
    parser.add_argument('--no-delete', action='store_true', help='処理後にtarファイルを削除しない')
    parser.add_argument('--camera-csv', type=Path, default=CAMERA_CSV, help='カメラCSVパス')
    parser.add_argument('--limit', type=int, default=0, help='処理するtarファイル数の上限 (0=無制限)')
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
        watch_mode(cameras, interval=args.interval, delete_after=delete_after)
    elif args.process_all:
        process_all(cameras, delete_after=delete_after, limit=args.limit)
    else:
        # デフォルト: 一度だけ処理
        process_all(cameras, delete_after=delete_after, limit=args.limit)


if __name__ == '__main__':
    main()

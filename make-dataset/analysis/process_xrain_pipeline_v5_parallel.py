#!/usr/bin/env python3
"""
XRAIN処理パイプライン v3 - 10分積算 + wradlib補正統合版

処理の流れ:
1. XRAIN-DATAディレクトリの新しいtarファイルを検知
2. XRAIN-cacheに一時展開
3. 1分毎のXRAINデータを10分積算に変換（mm/h → mm/10min）
4. wradlib補正を適用（External Drift Kriging）
   - AMeDAS観測データを読み込み
   - 観測値とレーダー値の比較でadditive/multiplicative補正を計算
   - 補正係数をグリッド全体に空間補間
5. カメラの10点サンプリングで降水量ラベルを抽出
6. CSVに出力
7. 処理済みtarファイルとキャッシュを削除

単位変換:
- XRAIN 1分データ: mm/h (瞬時降水強度)
- 10分積算: mm/h × (1/6) = mm/10min (10分間の積算降水量)
- アメダス10分データと比較可能

使用方法:
    python3 analysis/process_xrain_pipeline_v3.py --watch
    python3 analysis/process_xrain_pipeline_v3.py --process-all
    python3 analysis/process_xrain_pipeline_v3.py --process-all --apply-correction
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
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

# wradlib補正用
try:
    import wradlib.ipol as wrl_ipol
    WRADLIB_AVAILABLE = True
except ImportError:
    WRADLIB_AVAILABLE = False
    wrl_ipol = None

# ディレクトリ設定
XRAIN_DATA_DIR = BASE_DIR / "XRAIN-DATA"
XRAIN_CACHE_DIR = BASE_DIR / "XRAIN-cache"
OUTPUT_DIR = BASE_DIR / "output-labels"
CAMERA_CSV = BASE_DIR / "xrain" / "livecam_with_amedas_onehot_regions.csv"
STATIONS_CSV = BASE_DIR / "stations_full.csv"
AMEDAS_DIR = BASE_DIR / "tenmin_all_fixed"
COEFFICIENTS_DIR = OUTPUT_DIR / "correction_coefficients"

# 処理済みファイル記録
PROCESSED_FILE = OUTPUT_DIR / ".processed_tars_v5.txt"

# 10分積算の変換係数: mm/h × (10min / 60min) = mm/h × (1/6)
MMPH_TO_MM10MIN = 1.0 / 6.0

# 処理対象時間帯 (4:00-21:00)
VALID_HOUR_START = 4
VALID_HOUR_END = 21

# wradlib補正パラメータ
MIN_GAUGES = 8  # 補正に必要な最小観測点数
MIN_RAW_THRESHOLD = 0.1  # 補正係数計算に使用する最小レーダー値 (mm/10min)
MIN_OBS_THRESHOLD = 0.1  # 補正係数計算に使用する最小観測値 (mm/10min)
MIN_CORRECTION_THRESHOLD = 0.1  # この閾値以下のレーダー値は補正しない (mm/10min)
KED_COV = "1.0 Exp(20000.)"  # Kriging共分散モデル
KED_NNEAR = 12  # 最近傍点数
# 補正係数の範囲制限（0mm付近の不安定さ対策）
MULT_MIN = 0.2  # multiplicative係数の下限
MULT_MAX = 5.0  # multiplicative係数の上限
ADD_MIN = -5.0  # additive係数の下限 (mm/10min)
ADD_MAX = 5.0   # additive係数の上限 (mm/10min)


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
    rainfall: Dict[datetime, float]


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


def to_float(value: str) -> Optional[float]:
    """文字列を数値に変換（AMeDAS特有の形式対応）"""
    value = value.strip()
    if not value:
        return None
    if value == "--":
        return 0.0
    if value in {"×", "NaN", "nan", "NAN"}:
        return None
    if value == "0":
        return 0.5  # 微量
    if value in {"0.0", "0.00"}:
        return 0.25
    try:
        return float(value)
    except ValueError:
        return None


def load_stations(
    csv_path: Path,
    amedas_dir: Path,
    lon_bounds: Optional[Tuple[float, float]] = None,
    lat_bounds: Optional[Tuple[float, float]] = None,
) -> List[StationInfo]:
    """アメダス観測所CSVを読み込み、降水データも読み込む"""
    stations = []
    df = pd.read_csv(csv_path)
    
    for _, row in df.iterrows():
        lat = float(row['lat'])
        lon = float(row['lon'])
        
        # 範囲フィルタ
        if lon_bounds and not (lon_bounds[0] <= lon <= lon_bounds[1]):
            continue
        if lat_bounds and not (lat_bounds[0] <= lat <= lat_bounds[1]):
            continue
        
        prec_no = int(row['prec_no'])
        block_no = int(row['block_no'])
        
        # 降水データファイルを検索
        block_no_str = f"{block_no:04d}" if block_no < 10000 else str(block_no)
        csv_name = f"10min_prec{prec_no}_block{block_no_str}.csv"
        rain_path = amedas_dir / csv_name
        
        if not rain_path.exists():
            continue
        
        # 降水データを読み込み
        rainfall = load_station_rainfall(rain_path)
        if not rainfall:
            continue
        
        stations.append(StationInfo(
            name=str(row['name']),
            prec_no=prec_no,
            block_no=block_no,
            lat=lat,
            lon=lon,
            rainfall=rainfall,
        ))
    
    return stations


def load_station_rainfall(csv_path: Path) -> Dict[datetime, float]:
    """観測所の10分降水データを読み込む"""
    rainfall: Dict[datetime, float] = {}
    
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                return rainfall
            
            # 日時カラム検索
            datetime_col = None
            for candidate in ("datetime", "Datetime", "time", "Time"):
                if candidate in reader.fieldnames:
                    datetime_col = candidate
                    break
            if datetime_col is None:
                datetime_col = reader.fieldnames[0]
            
            # 降水カラム検索
            rain_col: Optional[str] = None
            for header in reader.fieldnames:
                lowered = header.lower()
                if "降水" in header or "rain" in lowered or "precip" in lowered:
                    rain_col = header
                    break
            if rain_col is None:
                return rainfall
            
            for row in reader:
                raw_dt = (row.get(datetime_col) or "").strip()
                if not raw_dt:
                    continue
                try:
                    timestamp = datetime.fromisoformat(raw_dt)
                except ValueError:
                    continue
                value = to_float(row.get(rain_col, ""))
                if value is None:
                    continue
                rainfall[timestamp] = float(value)
    except FileNotFoundError:
        return rainfall
    
    return rainfall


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


def get_grid_info(comp_data) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float], Tuple[float, float]]:
    """compositeオブジェクトからグリッド情報を取得"""
    rain_grid = comp_data.comp
    H, W = rain_grid.shape
    
    # 地理情報 (edge: [[lon_min, lon_max], [lat_min, lat_max]])
    edge = comp_data.edge
    lon_min, lon_max = edge[0][0], edge[0][1]
    lat_min, lat_max = edge[1][0], edge[1][1]
    
    # 経度・緯度グリッド作成
    lon_vals = np.linspace(lon_min, lon_max, W)
    lat_vals = np.linspace(lat_max, lat_min, H)  # 北から南
    lon_grid, lat_grid = np.meshgrid(lon_vals, lat_vals)
    
    return lon_grid, lat_grid, (lon_min, lon_max), (lat_min, lat_max)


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


def sample_grid_at_point(
    grid: np.ndarray,
    lat: float,
    lon: float,
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
) -> float:
    """グリッドから座標の値を取得（n4corners）"""
    H, W = grid.shape
    lon_min, lon_max = lon_bounds
    lat_min, lat_max = lat_bounds
    
    if not (lon_min <= lon <= lon_max and lat_min <= lat <= lat_max):
        return float("nan")
    
    x_idx = int((lon - lon_min) / (lon_max - lon_min) * W)
    y_idx = int((lat_max - lat) / (lat_max - lat_min) * H)
    
    x_idx = min(max(0, x_idx), W - 1)
    y_idx = min(max(0, y_idx), H - 1)
    
    # n4corners
    xs = [x_idx-1, x_idx+1, x_idx-1, x_idx+1]
    ys = [y_idx-1, y_idx-1, y_idx+1, y_idx+1]
    
    vals = []
    for xi, yi in zip(xs, ys):
        if 0 <= xi < W and 0 <= yi < H:
            v = grid[yi, xi]
            if np.isfinite(v):
                vals.append(float(v))
    
    if not vals:
        return float("nan")
    return float(np.mean(vals))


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


def aggregate_10min_grid(
    minute_grids: Dict[datetime, np.ndarray],
    end_time: datetime,
    min_valid_minutes: int = 6,
) -> Optional[np.ndarray]:
    """10分間のグリッドデータを積算
    
    Args:
        minute_grids: 分毎の降水強度グリッド (mm/h)
        end_time: 10分区間の終了時刻
        min_valid_minutes: 必要な最小有効分数
    
    Returns:
        10分積算降水量グリッド (mm/10min) または None
    """
    # 10分区間の分を取得 (例: 10:10 → 10:01-10:10)
    minutes = [end_time - timedelta(minutes=i) for i in range(9, -1, -1)]
    
    grids = []
    for minute in minutes:
        if minute in minute_grids:
            grids.append(minute_grids[minute])
    
    if len(grids) < min_valid_minutes:
        return None
    
    # 積算: 各分のmm/hを合計して60で割る
    stacked = np.stack(grids, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        total_mm = np.nansum(stacked, axis=0) / 60.0
    
    return total_mm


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
    
    # mm/h → mm/10min
    total_mm = sum(values) / 60.0
    
    return total_mm


def compute_wradlib_correction(
    accum_grid: np.ndarray,
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
    stations: List[StationInfo],
    end_time: datetime,
    min_gauges: int = MIN_GAUGES,
    min_raw_threshold: float = MIN_RAW_THRESHOLD,
    min_obs_threshold: float = MIN_OBS_THRESHOLD,
    min_correction_threshold: float = MIN_CORRECTION_THRESHOLD,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """wradlib補正を計算（0mm付近の不安定さ対策済み）
    
    Args:
        accum_grid: 10分積算降水量グリッド (mm/10min)
        lon_grid: 経度グリッド
        lat_grid: 緯度グリッド
        stations: 観測所リスト（降水データ含む）
        end_time: 10分区間の終了時刻
        min_gauges: 最小観測点数
        min_raw_threshold: 補正係数計算に使用する最小レーダー値
        min_obs_threshold: 補正係数計算に使用する最小観測値
        min_correction_threshold: この閾値以下のレーダー値は補正しない
    
    Returns:
        (corrected_grid, multiplicative_field, additive_field)
    
    Note:
        wradlibの補正は0mm付近で不安定になるため、以下の対策を実施:
        1. 観測値・レーダー値の両方が閾値以上の場合のみ補正係数計算に使用
        2. 補正係数の範囲を制限 (multiplicative: 0.2-5.0)
        3. 低降水量領域では補正を適用しない
        4. 補正後の負値をゼロにクリップ
    """
    if not WRADLIB_AVAILABLE:
        return accum_grid, np.ones_like(accum_grid), np.zeros_like(accum_grid)
    
    grid_shape = accum_grid.shape
    raw_flat = accum_grid.ravel()
    
    # 観測座標をフラットに
    raw_coords = np.column_stack([lon_grid.ravel(), lat_grid.ravel()])
    
    # 観測所データを収集
    obs_values = np.array(
        [station.rainfall.get(end_time, math.nan) for station in stations],
        dtype=np.float32,
    )
    obs_coords = np.array(
        [[station.lon, station.lat] for station in stations],
        dtype=np.float64,
    )
    
    # 観測所位置でのレーダー値をサンプリング
    lon_min, lon_max = lon_grid.min(), lon_grid.max()
    lat_min, lat_max = lat_grid.min(), lat_grid.max()
    
    raw_at_obs = np.array([
        sample_grid_at_point(accum_grid, st.lat, st.lon, (lon_min, lon_max), (lat_min, lat_max))
        for st in stations
    ], dtype=np.float32)
    
    # 補正フィールドの初期化
    additive_field = np.zeros(grid_shape, dtype=np.float32)
    multiplicative_field = np.ones(grid_shape, dtype=np.float32)
    corrected_grid = accum_grid.astype(np.float32, copy=True)
    
    # ====== 0mm付近の不安定さ対策 ======
    # 観測値とレーダー値の両方が閾値以上のペアのみを使用
    # これにより、降雨なし/微量降雨の領域での不安定な補正を回避
    safe_mask = (
        np.isfinite(obs_values) 
        & np.isfinite(raw_at_obs)
        & (obs_values >= min_obs_threshold)
        & (raw_at_obs >= min_raw_threshold)
    )
    safe_ix = np.nonzero(safe_mask)[0]
    
    if safe_ix.size < min_gauges:
        # 有効な観測点が不足 - 補正なしで返す
        return corrected_grid, multiplicative_field, additive_field
    
    raw_safe = raw_at_obs[safe_ix]
    obs_safe = obs_values[safe_ix]
    
    # epsilon, deltaの計算
    # epsilon = (obs - raw) / (raw^2 + 1) ... additive成分
    # delta = (obs - epsilon) / raw - 1 ... multiplicative成分
    # raw_safeは既に閾値以上なのでゼロ除算の心配なし
    epsilon = (obs_safe - raw_safe) / (raw_safe**2 + 1.0)
    delta = ((obs_safe - epsilon) / raw_safe) - 1.0
    
    # 補正係数の範囲チェック（異常値除去）
    valid_coeff_mask = (
        np.isfinite(epsilon)
        & np.isfinite(delta)
        & (np.abs(delta) < 10.0)  # delta > 10 (multiplicative > 11) は異常
        & (np.abs(epsilon) < 10.0)  # 異常なadditive値を除去
    )
    
    if np.count_nonzero(valid_coeff_mask) < min_gauges:
        return corrected_grid, multiplicative_field, additive_field
    
    epsilon = epsilon[valid_coeff_mask]
    delta = delta[valid_coeff_mask]
    safe_ix = safe_ix[valid_coeff_mask]
    raw_safe = raw_safe[valid_coeff_mask]
    
    src_drift = raw_safe.astype(np.float64, copy=False)
    trg_drift = raw_flat.astype(np.float64, copy=True)
    
    # NaN補完（trg_driftのみ - 補間先グリッドにNaNがあると問題）
    trg_nan = ~np.isfinite(trg_drift)
    if np.any(trg_nan):
        fill_val = float(np.nanmean(trg_drift)) if np.isfinite(np.nanmean(trg_drift)) else 0.0
        trg_drift[trg_nan] = fill_val
    
    try:
        # External Drift Krigingで空間補間
        ked = wrl_ipol.ExternalDriftKriging(
            obs_coords[safe_ix],
            raw_coords,
            cov=KED_COV,
            nnearest=KED_NNEAR,
            src_drift=src_drift,
            trg_drift=trg_drift,
        )
        
        coeff_pairs = np.column_stack([
            epsilon.astype(np.float64, copy=False),
            delta.astype(np.float64, copy=False),
        ])
        
        interpolated = ked(coeff_pairs, src_drift=src_drift, trg_drift=trg_drift)
        ip_epsilon = interpolated[:, 0].astype(np.float32, copy=False)
        ip_delta = interpolated[:, 1].astype(np.float32, copy=False)
        
        # ====== 補正係数の範囲制限 ======
        # multiplicative = 1 + delta なので、delta の範囲を制限
        ip_delta = np.clip(ip_delta, MULT_MIN - 1.0, MULT_MAX - 1.0)
        ip_epsilon = np.clip(ip_epsilon, ADD_MIN, ADD_MAX)
        
        additive_field = ip_epsilon.reshape(grid_shape)
        multiplicative_field = (1.0 + ip_delta.reshape(grid_shape)).astype(np.float32)
        
        # ====== 低降水量領域の補正抑制 ======
        # 補正適用: 閾値以上の領域のみ補正、それ以下は元の値を維持
        corrected_flat = raw_flat.astype(np.float32, copy=True)
        
        # 閾値以上の領域で補正を適用
        apply_correction_mask = np.isfinite(raw_flat) & (raw_flat >= min_correction_threshold)
        corrected_flat[apply_correction_mask] = (
            multiplicative_field.ravel()[apply_correction_mask] * raw_flat[apply_correction_mask]
            + additive_field.ravel()[apply_correction_mask]
        )
        
        # ====== 負値のクリップ ======
        # 補正により負になった場合はゼロにクリップ
        corrected_flat = np.maximum(corrected_flat, 0.0)
        
        corrected_grid = corrected_flat.reshape(grid_shape)
        
    except Exception as exc:
        warnings.warn(
            f"KED adjustment failed for interval ending {end_time.isoformat()}: {exc}",
            RuntimeWarning,
        )
        corrected_grid = accum_grid.astype(np.float32, copy=True)
        additive_field = np.zeros(grid_shape, dtype=np.float32)
        multiplicative_field = np.ones(grid_shape, dtype=np.float32)
    
    return corrected_grid, multiplicative_field, additive_field


def extract_tar_to_cache(tar_path: Path, cache_dir: Path) -> Path:
    """tarファイルをキャッシュに展開"""
    extract_dir = cache_dir / tar_path.stem
    extract_dir.mkdir(parents=True, exist_ok=True)
    
    with tarfile.open(tar_path, 'r') as tf:
        tf.extractall(extract_dir)
    
    return extract_dir


def process_one_interval_parallel(args):
    """
    1つの10分区間を処理（並列ワーカー用）
    
    Returns:
        List[dict]: カメラごとの降水量データ
    """
    (end_time, minute_grids, lon_grid, lat_grid, lon_bounds, lat_bounds,
     stations, region_cameras, camera_points, min_valid_minutes,
     save_coefficients, output_dir, region) = args
    
    # 10分積算
    accum_grid = aggregate_10min_grid(minute_grids, end_time, min_valid_minutes)
    if accum_grid is None:
        return []
    
    # wradlib補正
    if stations:
        corrected_grid, mult_field, add_field = compute_wradlib_correction(
            accum_grid, lon_grid, lat_grid, stations, end_time
        )
        
        # 補正係数を保存（オプション）
        if save_coefficients:
            coeff_dir = output_dir / "correction_coefficients" / region
            coeff_dir.mkdir(parents=True, exist_ok=True)
            coeff_path = coeff_dir / f"coeff_{end_time.isoformat().replace(':', '-')}.npz"
            np.savez_compressed(
                coeff_path,
                multiplicative=mult_field,
                additive=add_field,
                lon_grid=lon_grid,
                lat_grid=lat_grid,
            )
    else:
        corrected_grid = accum_grid
    
    # 各カメラ・各ポイントの降水量を取得
    results = []
    for camera in region_cameras:
        points = camera_points[camera.camera_id]
        row = {
            'timestamp': end_time.isoformat(),
            'camera_id': camera.camera_id,
            'location': camera.location,
            'camera_lat': camera.latitude,
            'camera_lon': camera.longitude,
            'direction_deg': camera.direction_deg,
            'region': region,
        }
        
        valid_points = 0
        for point in points:
            value = sample_grid_at_point(
                corrected_grid, point.latitude, point.longitude,
                lon_bounds, lat_bounds
            )
            if np.isfinite(value):
                row[f'rain_{point.point_id}'] = round(value, 4)
                valid_points += 1
            else:
                row[f'rain_{point.point_id}'] = float('nan')
        
        if valid_points > 0:
            results.append(row)
    
    return results


def process_tar_file_10min(
    tar_path: Path,
    cameras: List[CameraInfo],
    cache_dir: Path,
    output_dir: Path,
    region: str,
    apply_correction: bool = False,
    min_valid_minutes: int = 6,
    stations: Optional[List[StationInfo]] = None,
    save_coefficients: bool = False,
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
    if apply_correction and stations:
        print(f"  [INFO] wradlib correction enabled with {len(stations)} stations")
    
    # カメラ毎のサンプリングポイントを事前計算
    camera_points = {c.camera_id: get_sampling_points(c) for c in region_cameras}
    
    # グリッド情報を取得（最初のファイルから）
    first_comp = None
    grid_info = None
    for gz_path in gz_files:
        first_comp = read_xrain_composite(gz_path)
        if first_comp is not None:
            grid_info = get_grid_info(first_comp)
            break
    
    if grid_info is None:
        print(f"  [WARN] Could not read any XRAIN files")
        shutil.rmtree(extract_dir, ignore_errors=True)
        return 0
    
    lon_grid, lat_grid, lon_bounds, lat_bounds = grid_info
    
    if apply_correction:
        # 分毎のグリッドデータを収集
        minute_grids: Dict[datetime, np.ndarray] = {}
        
        for i, gz_path in enumerate(gz_files):
            if i % 100 == 0:
                print(f"    [PROGRESS] {i}/{len(gz_files)} files processed")
            
            timestamp = parse_xrain_filename(gz_path.name)
            if timestamp is None:
                continue
            
            if not is_valid_hour(timestamp):
                continue
            
            comp_data = read_xrain_composite(gz_path)
            if comp_data is None:
                continue
            
            rain_grid = np.asarray(comp_data.comp, dtype=np.float32)
            rain_grid[rain_grid < 0] = np.nan
            minute_grids[timestamp] = rain_grid
        
        if not minute_grids:
            print(f"  [WARN] No valid timestamps found")
            shutil.rmtree(extract_dir, ignore_errors=True)
            return 0
        
        # 10分区間を特定
        interval_ends = set()
        for ts in minute_grids.keys():
            interval_ends.add(get_interval_end_time(ts))
        interval_ends = sorted(interval_ends)
        
        print(f"    [INFO] Aggregating {len(interval_ends)} intervals with correction (parallel)...")
        
        # 並列処理の準備
        interval_args = [
            (end_time, minute_grids, lon_grid, lat_grid, lon_bounds, lat_bounds,
             stations, region_cameras, camera_points, min_valid_minutes,
             save_coefficients, output_dir, region)
            for end_time in interval_ends
        ]
        
        # 並列実行（15ワーカー）
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=15) as executor:
            results_list = list(executor.map(process_one_interval_parallel, interval_args))
        
        # 結果を統合
        results = []
        for interval_results in results_list:
            results.extend(interval_results)
    else:
        # 補正なし：元のロジック（分毎サンプリング後に積算）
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
            
            if not is_valid_hour(timestamp):
                continue
            
            comp_data = read_xrain_composite(gz_path)
            if comp_data is None:
                continue
            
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
        
        interval_ends = set()
        for ts in all_timestamps:
            interval_ends.add(get_interval_end_time(ts))
        interval_ends = sorted(interval_ends)
        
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
                
                if valid_points > 0:
                    results.append(row)
    
    # CSVに出力
    if results:
        timestamps = [r['timestamp'] for r in results]
        min_ts = min(timestamps)[:10].replace('-', '')
        max_ts = max(timestamps)[:10].replace('-', '')
        suffix = "_corrected" if apply_correction else ""
        output_file = output_dir / f"{region}_10min_{min_ts}_{max_ts}_{tar_path.stem}{suffix}.csv"
        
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
    stations: Optional[List[StationInfo]] = None,
    save_coefficients: bool = False,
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
                stations=stations,
                save_coefficients=save_coefficients,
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
    stations: Optional[List[StationInfo]] = None,
):
    """監視モード"""
    print(f"[WATCH] Monitoring {XRAIN_DATA_DIR} (interval={interval}s)")
    
    while True:
        try:
            process_all(
                cameras, delete_after=delete_after,
                apply_correction=apply_correction, stations=stations
            )
        except KeyboardInterrupt:
            print("\n[STOP] Watch mode stopped")
            break
        except Exception as e:
            print(f"[ERROR] {e}")
        
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description='XRAIN処理パイプライン v3 (10分積算 + wradlib補正)')
    parser.add_argument('--watch', action='store_true', help='監視モードで実行')
    parser.add_argument('--process-all', action='store_true', help='全ての未処理ファイルを処理')
    parser.add_argument('--interval', type=int, default=30, help='監視間隔（秒）')
    parser.add_argument('--no-delete', action='store_true', help='処理後にtarファイルを削除しない')
    parser.add_argument('--camera-csv', type=Path, default=CAMERA_CSV, help='カメラCSVパス')
    parser.add_argument('--limit', type=int, default=0, help='処理するtarファイル数の上限')
    parser.add_argument('--apply-correction', action='store_true', help='wradlib補正を適用')
    parser.add_argument('--save-coefficients', action='store_true', help='補正係数をNPZで保存')
    parser.add_argument('--min-valid-minutes', type=int, default=6, help='10分積算に必要な最小有効分数')
    parser.add_argument('--stations-csv', type=Path, default=STATIONS_CSV, help='観測所CSVパス')
    parser.add_argument('--amedas-dir', type=Path, default=AMEDAS_DIR, help='AMeDAS 10分データディレクトリ')
    args = parser.parse_args()
    
    # ディレクトリ作成
    XRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # カメラ情報を読み込み
    print(f"[INIT] Loading cameras from {args.camera_csv}")
    cameras = load_cameras(args.camera_csv)
    print(f"[INIT] Loaded {len(cameras)} cameras")
    
    # wradlib補正時は観測所データも読み込み
    stations = None
    if args.apply_correction:
        if not WRADLIB_AVAILABLE:
            print("[ERROR] wradlib is not installed. Please install wradlib first.")
            sys.exit(1)
        
        print(f"[INIT] Loading stations from {args.stations_csv}")
        stations = load_stations(args.stations_csv, args.amedas_dir)
        print(f"[INIT] Loaded {len(stations)} stations with rainfall data")
    
    delete_after = not args.no_delete
    
    if args.watch:
        watch_mode(
            cameras, interval=args.interval, delete_after=delete_after,
            apply_correction=args.apply_correction, stations=stations
        )
    elif args.process_all:
        process_all(
            cameras, delete_after=delete_after, limit=args.limit,
            apply_correction=args.apply_correction,
            min_valid_minutes=args.min_valid_minutes,
            stations=stations,
            save_coefficients=args.save_coefficients,
        )
    else:
        process_all(
            cameras, delete_after=delete_after, limit=args.limit,
            apply_correction=args.apply_correction,
            min_valid_minutes=args.min_valid_minutes,
            stations=stations,
            save_coefficients=args.save_coefficients,
        )


if __name__ == '__main__':
    main()

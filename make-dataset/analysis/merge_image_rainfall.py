#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
画像パスCSVに降雨強度データを紐づけるスクリプト

画像パス: wni_all_image_final/田辺市/2025-06-02/20250601051000.webp
  → Location: 田辺市
  → Timestamp: 2025-06-01 05:10:00

降雨強度データ: camera_410000005.csv
  → location: 田辺市
  → camera_id: 410000005
  → 9ポイント: T_left, T_center, T_right, M_left, M_center, M_right, B_left, B_center, B_right
"""
from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# パス設定
IMAGE_PATHS_CSV = Path("/home/student/e20/e205748/eff/analysis/wni_all_image_paths.csv")
CAMERA_METADATA_CSV = Path("/home/student/e20/e205748/eff/xrain/livecam_with_amedas_onehot_regions.csv")
RAINFALL_DIR = Path("/home/student/e20/e205748/eff/analysis/camera_wradlib_corrected_production/camera_timeseries")
OUTPUT_CSV = Path("/home/student/e20/e205748/eff/analysis/wni_images_with_rainfall.csv")

# 9つのサンプリングポイント (順序固定)
POINT_IDS = ["T_left", "T_center", "T_right", "M_left", "M_center", "M_right", "B_left", "B_center", "B_right"]

# タイムスタンプ抽出パターン: YYYYMMDDHHmmSS.webp
TIMESTAMP_PATTERN = re.compile(r"(\d{14})\.\w+$")


def parse_timestamp_from_path(path: str) -> datetime | None:
    """画像パスからタイムスタンプを抽出
    
    例: 20250601051000.webp → 2025-06-01 05:10:00
    """
    match = TIMESTAMP_PATTERN.search(path)
    if not match:
        return None
    
    ts_str = match.group(1)
    try:
        return datetime.strptime(ts_str, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def extract_location_from_path(path: str) -> str | None:
    """画像パスからLocation名を抽出
    
    例: wni_all_image_final/田辺市/2025-06-02/20250601051000.webp → 田辺市
    """
    parts = path.split("/")
    if len(parts) >= 2 and parts[0] == "wni_all_image_final":
        return parts[1]
    return None


def load_camera_metadata() -> Dict[str, str]:
    """Location名 → CameraID のマッピングを作成
    
    Returns:
        {"田辺市": "410000005", ...}
    """
    df = pd.read_csv(CAMERA_METADATA_CSV)
    location_to_camera = {}
    
    for _, row in df.iterrows():
        location = str(row["Location"]).strip()
        camera_id = str(row["CameraID"]).strip()
        location_to_camera[location] = camera_id
    
    print(f"Loaded {len(location_to_camera)} location-camera mappings")
    return location_to_camera


def load_rainfall_data(camera_id: str) -> pd.DataFrame | None:
    """カメラIDに対応する降雨強度データを読み込み
    
    Args:
        camera_id: カメラID (例: "410000005")
    
    Returns:
        降雨強度DataFrame または None (ファイルが存在しない場合)
    """
    filepath = RAINFALL_DIR / f"camera_{camera_id}.csv"
    if not filepath.exists():
        return None
    
    try:
        df = pd.read_csv(filepath)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    except Exception as e:
        print(f"Warning: Failed to load {filepath}: {e}")
        return None


def get_rainfall_for_timestamp(
    df: pd.DataFrame,
    timestamp: datetime
) -> List[float | None]:
    """指定タイムスタンプの9ポイント降雨強度を取得
    
    Args:
        df: 降雨強度DataFrame
        timestamp: 対象タイムスタンプ
    
    Returns:
        9つの降雨強度値のリスト (corrected_mmh)
        順序: T_left, T_center, T_right, M_left, M_center, M_right, B_left, B_center, B_right
    """
    # タイムスタンプでフィルタ
    mask = df["timestamp"] == timestamp
    rows = df[mask]
    
    if len(rows) == 0:
        return [None] * 9
    
    # point_id順に並べ替え
    rainfall_values = []
    for point_id in POINT_IDS:
        point_row = rows[rows["point_id"] == point_id]
        if len(point_row) > 0:
            value = point_row.iloc[0]["corrected_mmh"]
            rainfall_values.append(value if pd.notna(value) else None)
        else:
            rainfall_values.append(None)
    
    return rainfall_values


def process_images() -> None:
    """画像パスCSVに降雨強度データを追加"""
    
    print("=" * 80)
    print("画像パスCSVに降雨強度データを紐づけ")
    print("=" * 80)
    
    # 1. カメラメタデータ読み込み
    print("\n[STEP 1] Loading camera metadata...")
    location_to_camera = load_camera_metadata()
    
    # 2. 画像パスCSV読み込み
    print("\n[STEP 2] Loading image paths...")
    df_images = pd.read_csv(IMAGE_PATHS_CSV)
    total_images = len(df_images)
    print(f"Total images: {total_images:,}")
    
    # 3. Location名とタイムスタンプを抽出
    print("\n[STEP 3] Extracting locations and timestamps...")
    df_images["location"] = df_images["path"].apply(extract_location_from_path)
    df_images["timestamp"] = df_images["path"].apply(parse_timestamp_from_path)
    
    # 有効な画像のみ抽出
    df_valid = df_images[df_images["location"].notna() & df_images["timestamp"].notna()].copy()
    print(f"Valid images with location & timestamp: {len(df_valid):,}")
    
    # 4. CameraIDを追加
    print("\n[STEP 4] Mapping locations to camera IDs...")
    df_valid["camera_id"] = df_valid["location"].map(location_to_camera)
    
    matched = df_valid["camera_id"].notna().sum()
    print(f"Images matched to cameras: {matched:,} / {len(df_valid):,}")
    
    # 5. 降雨強度データをカメラIDごとにロード (キャッシュ)
    print("\n[STEP 5] Loading rainfall data...")
    unique_cameras = df_valid["camera_id"].dropna().unique()
    rainfall_cache: Dict[str, pd.DataFrame] = {}
    
    for idx, camera_id in enumerate(unique_cameras, 1):
        if idx % 50 == 0 or idx == len(unique_cameras):
            print(f"  Loading camera {idx}/{len(unique_cameras)}...")
        df_rainfall = load_rainfall_data(camera_id)
        if df_rainfall is not None:
            rainfall_cache[camera_id] = df_rainfall
    
    print(f"Loaded rainfall data for {len(rainfall_cache)} cameras")
    
    # 6. 各画像に降雨強度を紐づけ
    print("\n[STEP 6] Matching rainfall data to images...")
    
    # 9つの降雨強度列を初期化
    for i, point_id in enumerate(POINT_IDS, 1):
        df_valid[f"rainfall_{i}_{point_id}"] = None
    
    # 行ごとに処理
    total_rows = len(df_valid)
    for row_num, idx in enumerate(df_valid.index, 1):
        if row_num % 10000 == 0 or row_num == total_rows:
            print(f"  Processing image {row_num:,}/{total_rows:,}...")
        
        camera_id = df_valid.at[idx, "camera_id"]
        timestamp = df_valid.at[idx, "timestamp"]
        
        if pd.isna(camera_id) or camera_id not in rainfall_cache:
            continue
        
        df_rainfall = rainfall_cache[camera_id]
        rainfall_values = get_rainfall_for_timestamp(df_rainfall, timestamp)
        
        # 9つの列に値を設定
        for i, (point_id, value) in enumerate(zip(POINT_IDS, rainfall_values), 1):
            df_valid.at[idx, f"rainfall_{i}_{point_id}"] = value
    
    # 7. 結果を保存
    print("\n[STEP 7] Saving results...")
    
    # 列順を整理: path, compressed, location, camera_id, timestamp, rainfall_1~9
    output_cols = ["path", "compressed", "location", "camera_id", "timestamp"]
    rainfall_cols = [f"rainfall_{i}_{point_id}" for i, point_id in enumerate(POINT_IDS, 1)]
    output_cols.extend(rainfall_cols)
    
    df_output = df_valid[output_cols].copy()
    
    # タイムスタンプをISO形式に変換
    df_output["timestamp"] = df_output["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    
    # CSV出力
    df_output.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    
    print(f"\n✅ Saved to: {OUTPUT_CSV}")
    print(f"   Total rows: {len(df_output):,}")
    
    # 統計情報
    print("\n" + "=" * 80)
    print("統計情報")
    print("=" * 80)
    
    # 降雨強度データがある画像の数
    has_rainfall = df_output["rainfall_1_T_left"].notna().sum()
    print(f"降雨強度データあり: {has_rainfall:,} / {len(df_output):,} ({has_rainfall/len(df_output)*100:.1f}%)")
    
    # カメラごとの画像数
    camera_counts = df_output["camera_id"].value_counts()
    print(f"\nカメラ数: {len(camera_counts)}")
    print(f"最多画像カメラ: {camera_counts.index[0]} ({camera_counts.iloc[0]:,} images)")
    print(f"最少画像カメラ: {camera_counts.index[-1]} ({camera_counts.iloc[-1]:,} images)")
    
    # 降雨強度の統計
    rainfall_cols_in_output = [col for col in df_output.columns if col.startswith("rainfall_")]
    all_rainfall = df_output[rainfall_cols_in_output].values.flatten()
    all_rainfall_valid = all_rainfall[pd.notna(all_rainfall)]
    
    if len(all_rainfall_valid) > 0:
        print(f"\n降雨強度統計:")
        print(f"  平均: {all_rainfall_valid.mean():.3f} mm/h")
        print(f"  中央値: {pd.Series(all_rainfall_valid).median():.3f} mm/h")
        print(f"  最大: {all_rainfall_valid.max():.3f} mm/h")
        print(f"  降雨イベント (>0.5mm/h): {(all_rainfall_valid > 0.5).sum():,} ({(all_rainfall_valid > 0.5).sum() / len(all_rainfall_valid) * 100:.1f}%)")
    
    print("=" * 80)


def main():
    process_images()


if __name__ == "__main__":
    main()

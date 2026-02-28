#!/usr/bin/env python3
"""Merge camera chunk files and validate data."""

import argparse
import pandas as pd
from pathlib import Path
from collections import defaultdict
import logging
import re

# 画像ファイル命名規則例: 000123_true2.25_pred0.81_overlay.png
IMAGE_ID_PATTERN = re.compile(r"^(\d{3,})_.*")

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
LOGGER = logging.getLogger(__name__)


def _build_image_index(image_dir: Path, pattern: str = "*_overlay.png", recursive: bool = False):
    """画像ディレクトリ内のファイルを走査して camera_id -> [画像パス] の辞書を返す。

    camera_id は先頭のゼロを除いた数値文字列（例: ファイル 000123_xxx.png -> '123'）。
    pattern は glob パターン。"""
    index = defaultdict(list)
    if not image_dir or not image_dir.exists():
        return index
    search_iter = image_dir.rglob(pattern) if recursive else image_dir.glob(pattern)
    for p in search_iter:
        m = IMAGE_ID_PATTERN.match(p.name)
        if not m:
            continue
        raw_id = m.group(1)
        norm_id = str(int(raw_id))  # ゼロ除去
        index[norm_id].append(p)
    return index


def merge_chunks(chunk_dir, output_dir, image_dir=None, image_pattern="*_overlay.png", recursive_images=False, multi_image=False):
    """Merge all chunk files into per-camera timeseries.

    image_dir が指定された場合: カメラIDに対応する画像ファイルを探索し image_path (or image_paths) 列を付与。
    multi_image=True の場合は複数パスを ';' 連結で格納。False の場合はソート最初の1枚。"""
    final_dir = output_dir / "camera_timeseries"
    final_dir.mkdir(parents=True, exist_ok=True)
    
    camera_chunks = defaultdict(list)
    
    LOGGER.info("Scanning chunk files...")
    for region_dir in chunk_dir.iterdir():
        if not region_dir.is_dir():
            continue
        for chunk_file in region_dir.glob("camera_*.csv"):
            parts = chunk_file.stem.split('_')
            if len(parts) >= 2:
                camera_id = parts[1]
                camera_chunks[camera_id].append(chunk_file)
    
    LOGGER.info(f"Found {len(camera_chunks)} cameras with {sum(len(v) for v in camera_chunks.values())} chunk files")
    
    # 画像インデックス作成
    image_index = {}
    if image_dir:
        LOGGER.info(f"Building image index from {image_dir} (pattern={image_pattern}, recursive={recursive_images})")
        image_index = _build_image_index(image_dir, image_pattern, recursive_images)
        LOGGER.info(f"Indexed {sum(len(v) for v in image_index.values())} images for {len(image_index)} camera IDs")

    merged_count = 0
    for camera_id, chunks in sorted(camera_chunks.items()):
        if not chunks:
            continue
        
        final_path = final_dir / f"camera_{camera_id}.csv"
        dfs = []
        for chunk_path in sorted(chunks):
            try:
                df = pd.read_csv(chunk_path)
                dfs.append(df)
            except Exception as e:
                LOGGER.warning(f"Failed to read {chunk_path}: {e}")
        
        if dfs:
            merged_df = pd.concat(dfs, ignore_index=True)
            merged_df['timestamp'] = pd.to_datetime(merged_df['timestamp'])
            merged_df = merged_df.sort_values('timestamp').drop_duplicates()
            # 画像紐付け処理
            if image_index:
                images = image_index.get(camera_id)
                if images:
                    images_sorted = sorted(images)
                    if multi_image:
                        img_value = ";".join(str(p) for p in images_sorted)
                    else:
                        img_value = str(images_sorted[0])
                else:
                    img_value = ""  # 見つからない場合は空文字
                merged_df["image_path" if not multi_image else "image_paths"] = img_value

            merged_df.to_csv(final_path, index=False)
            merged_count += 1
            
            if merged_count % 50 == 0:
                LOGGER.info(f"Merged {merged_count}/{len(camera_chunks)} cameras...")
    
    LOGGER.info(f"Merge complete: {merged_count} camera files created")
    return final_dir


def validate_data(timeseries_dir, start_date, end_date, daily_window_start="04:00", daily_window_end="21:00"):
    """Validate merged data for completeness."""
    LOGGER.info("Starting data validation...")
    
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    
    window_start_hour, window_start_min = map(int, daily_window_start.split(':'))
    window_end_hour, window_end_min = map(int, daily_window_end.split(':'))
    
    results = []
    csv_files = list(timeseries_dir.glob("camera_*.csv"))
    LOGGER.info(f"Validating {len(csv_files)} camera files...")
    
    for i, csv_file in enumerate(csv_files, 1):
        camera_id = csv_file.stem.replace('camera_', '')
        
        try:
            df = pd.read_csv(csv_file)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            timestamps = sorted(df['timestamp'].unique())
            
            xrain_count = len(df[df['minute_source'] == 'xrain'])
            gpv_count = len(df[df['minute_source'] == 'gpv'])
            total_rows = len(df)
            
            minutes_per_day = (window_end_hour * 60 + window_end_min) - (window_start_hour * 60 + window_start_min)
            days = (end - start).days + 1
            expected_minutes = minutes_per_day * days
            unique_minutes = len(timestamps)
            
            gaps_1min = 0
            if len(timestamps) > 1:
                for j in range(len(timestamps) - 1):
                    diff = (timestamps[j + 1] - timestamps[j]).total_seconds() / 60
                    if diff > 1.5:
                        gaps_1min += 1
            
            df_5min = df.copy()
            df_5min['minute'] = df_5min['timestamp'].dt.minute
            df_5min_intervals = df_5min[df_5min['minute'] % 5 == 0]
            unique_5min = df_5min_intervals['timestamp'].nunique()
            expected_5min = expected_minutes // 5
            
            results.append({
                'camera_id': camera_id,
                'total_rows': total_rows,
                'unique_minutes': unique_minutes,
                'expected_minutes': expected_minutes,
                'coverage_pct': (unique_minutes / expected_minutes * 100) if expected_minutes > 0 else 0,
                'xrain_count': xrain_count,
                'gpv_count': gpv_count,
                'xrain_pct': (xrain_count / total_rows * 100) if total_rows > 0 else 0,
                'gpv_pct': (gpv_count / total_rows * 100) if total_rows > 0 else 0,
                'gaps_1min': gaps_1min,
                'unique_5min': unique_5min,
                'expected_5min': expected_5min,
                'coverage_5min_pct': (unique_5min / expected_5min * 100) if expected_5min > 0 else 0,
            })
            
            if i % 50 == 0:
                LOGGER.info(f"Validated {i}/{len(csv_files)} cameras...")
        
        except Exception as e:
            LOGGER.error(f"Failed to validate {csv_file}: {e}")
    
    report_df = pd.DataFrame(results)
    report_path = timeseries_dir.parent / "validation_report.csv"
    report_df.to_csv(report_path, index=False)
    
    LOGGER.info(f"Validation report saved to {report_path}")
    LOGGER.info("=" * 60)
    LOGGER.info("VALIDATION SUMMARY")
    LOGGER.info("=" * 60)
    LOGGER.info(f"Total cameras validated: {len(results)}")
    LOGGER.info(f"Average 1-min coverage: {report_df['coverage_pct'].mean():.2f}%")
    LOGGER.info(f"Average 5-min coverage: {report_df['coverage_5min_pct'].mean():.2f}%")
    LOGGER.info(f"Average XRAIN usage: {report_df['xrain_pct'].mean():.2f}%")
    LOGGER.info(f"Average GPV usage: {report_df['gpv_pct'].mean():.2f}%")
    LOGGER.info(f"Cameras with <95%% coverage: {len(report_df[report_df['coverage_pct'] < 95])}")
    LOGGER.info(f"Cameras with gaps: {len(report_df[report_df['gaps_1min'] > 0])}")
    LOGGER.info("=" * 60)
    
    return report_df


def main():
    parser = argparse.ArgumentParser(description="Merge camera chunks and validate data (with optional image linking)")
    parser.add_argument("--chunk-dir", type=Path, required=True, help="camera_*.csv が入ったリージョン別チャンク親ディレクトリ")
    parser.add_argument("--output-dir", type=Path, required=True, help="出力ベースディレクトリ")
    parser.add_argument("--start-date", type=str, required=True)
    parser.add_argument("--end-date", type=str, required=True)
    parser.add_argument("--daily-window-start", type=str, default="04:00")
    parser.add_argument("--daily-window-end", type=str, default="21:00")
    parser.add_argument("--validate-only", action="store_true", help="マージをスキップして既存 timeseries を検証のみ")

    # 画像紐付け関連
    parser.add_argument("--image-dir", type=Path, default=None, help="画像(overlay)が格納されたルートディレクトリ")
    parser.add_argument("--image-pattern", type=str, default="*_overlay.png", help="画像ファイル glob パターン (デフォルト: *_overlay.png)")
    parser.add_argument("--image-recursive", action="store_true", help="画像探索で再帰的に rglob を使用")
    parser.add_argument("--multi-image", action="store_true", help="複数画像を ';' 連結で格納 (列名 image_paths)")

    args = parser.parse_args()

    if args.validate_only:
        timeseries_dir = args.output_dir / "camera_timeseries"
        if not timeseries_dir.exists():
            LOGGER.error(f"Timeseries directory not found: {timeseries_dir}")
            return
    else:
        timeseries_dir = merge_chunks(
            args.chunk_dir,
            args.output_dir,
            image_dir=args.image_dir,
            image_pattern=args.image_pattern,
            recursive_images=args.image_recursive,
            multi_image=args.multi_image,
        )

    validate_data(timeseries_dir, args.start_date, args.end_date,
                  args.daily_window_start, args.daily_window_end)

    LOGGER.info("Processing complete!")


if __name__ == "__main__":
    main()

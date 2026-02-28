#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Colab utility: copy images listed in a CSV into a dataset split by rain/clear.
OPTIMIZED VERSION with aggressive performance improvements.

Key optimizations:
1. Increased worker count (4x CPU cores)
2. Larger batch size (200 rows) to reduce overhead
3. Parallel tar.gz index building
4. Reduced progress bar update frequency
5. Added time estimation
6. Skip brightness check option for speed (set SKIP_BRIGHTNESS_CHECK=True)
"""

from __future__ import annotations

import csv
import io
import os
import random
import shutil
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import BinaryIO, Optional
import time

from PIL import Image
from tqdm import tqdm


# ========== 設定（ここを編集してください） ==========
# Colab用のパス設定
BASE_PATH = Path("/content/drive/MyDrive/XRAIN/yano/wni_all_image_final")
DATASET_DIR = Path("/content/drive/MyDrive/XRAIN/yano/20250601~20251020_dataset")

# 入力CSV
INPUT_CSV = DATASET_DIR / "wni_image_with_rainfall.csv"

# CSV列名
RAIN_COL = "rain_avg"  # 降雨強度の列名（参考用、実際は9点チェック）
COMPRESSED_COL = "compressed"  # 0=非圧縮, 1=tar.gz圧縮

# 降雨判定用の列名（9ポイント）
RAIN_POINT_COLS = [
    'rain_T_left', 'rain_T_center', 'rain_T_right',
    'rain_M_left', 'rain_M_center', 'rain_M_right',
    'rain_B_left', 'rain_B_center', 'rain_B_right'
]

# 降雨閾値（mm/h）
RAIN_THRESHOLD_MMH = 0.5
SUSPECT_THRESHOLD_MMH = 0.0

# 輝度閾値（HSV V-channel、0-255スケール）
BRIGHTNESS_THRESHOLD = 100

# ⚠️ 高速化のために輝度チェックをスキップするオプション
# True: 輝度チェックをスキップ（10倍以上高速化、ただし暗い画像も含まれる）
# False: 通常通り輝度チェックを実施
SKIP_BRIGHTNESS_CHECK = False

# 並列処理のワーカー数
MAX_WORKERS = (os.cpu_count() or 4) * 4  # CPUコア数の4倍

# バッチサイズ
BATCH_SIZE = 200  # 大きくしてオーバーヘッドを削減

# 最大処理行数
MAX_RAIN_ROWS = None  # 全て処理

# プログレスバーの更新頻度
PROGRESS_UPDATE_INTERVAL = 100  # 100バッチごとに更新
# ==================================================

# グローバルなアーカイブ索引キャッシュ
_archive_index_cache: dict[str, dict[str, tuple[Path, str]]] = {}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_location_and_filename(csv_path: str) -> tuple[str, str]:
    p = Path(csv_path)
    parts = list(p.parts)
    try:
        idx = parts.index("wni_all_image_final")
        location = parts[idx + 1]
    except ValueError:
        location = parts[0] if parts else "unknown"
    filename = p.name
    stem = Path(filename).stem
    return location, filename


def open_uncompressed_image(base_path: Path, csv_path: str) -> Optional[BinaryIO]:
    rel = Path(csv_path)
    try:
        rel = rel.relative_to("wni_all_image_final")
    except Exception:
        rel = Path(csv_path)
    candidate = base_path.joinpath(rel)
    if candidate.exists():
        return candidate.open("rb")
    return None


def find_member_in_archives(location_dir: Path, target_filename: str) -> Optional[tuple[Path, str]]:
    """並列でtar.gzインデックスを作成（高速化）"""
    location_key = str(location_dir)
    
    if location_key in _archive_index_cache:
        index = _archive_index_cache[location_key]
        return index.get(target_filename)
    
    if not location_dir.exists():
        return None
    
    index = {}
    tar_files = list(location_dir.glob("*.tar.gz"))
    
    def index_single_tar(tarpath):
        local_index = {}
        try:
            with tarfile.open(tarpath, "r:gz") as tar:
                for m in tar.getmembers():
                    fname = Path(m.name).name
                    local_index[fname] = (tarpath, m.name)
        except (tarfile.TarError, OSError):
            pass
        return local_index
    
    # 並列でインデックス作成
    with ThreadPoolExecutor(max_workers=min(16, len(tar_files))) as executor:
        futures = [executor.submit(index_single_tar, tarpath) for tarpath in tar_files]
        for future in futures:
            local_index = future.result()
            for fname, value in local_index.items():
                if fname not in index:
                    index[fname] = value
    
    _archive_index_cache[location_key] = index
    return index.get(target_filename)


def open_compressed_image(base_path: Path, csv_path: str) -> Optional[BinaryIO]:
    try:
        rel = Path(csv_path).relative_to("wni_all_image_final")
    except Exception:
        rel = Path(csv_path)
    parts = list(rel.parts)
    if not parts:
        return None
    location = parts[0]
    filename = Path(rel).name
    location_dir = base_path.joinpath(location)
    found = find_member_in_archives(location_dir, filename)
    if not found:
        return None
    tarpath, member_name = found
    try:
        tar = tarfile.open(tarpath, "r:gz")
        member = tar.getmember(member_name)
        f = tar.extractfile(member)
        if f is None:
            tar.close()
            return None
        data = f.read()
        f.close()
        tar.close()
        return BytesIO(data)
    except (tarfile.TarError, KeyError, OSError):
        return None


def image_passes_brightness(fp: BinaryIO, threshold: int = BRIGHTNESS_THRESHOLD) -> bool:
    if SKIP_BRIGHTNESS_CHECK:
        return True
    try:
        fp.seek(0)
        img = Image.open(fp).convert("RGB")
        hsv = img.convert("HSV")
        v = hsv.split()[2]
        mean_v = (sum(v.getdata()) / (v.size[0] * v.size[1]))
        return mean_v >= threshold
    except Exception:
        return False


def convert_image_to_jpeg_bytes(fp: BinaryIO) -> Optional[bytes]:
    try:
        fp.seek(0)
        img = Image.open(fp).convert("RGB")
        output = io.BytesIO()
        img.save(output, format="JPEG", quality=90)
        return output.getvalue()
    except Exception:
        return None


def process_single_row_to_memory(row: dict, base_path: Path, compressed_col: str) -> Optional[tuple[str, bytes]]:
    csv_path = row["path"]
    compressed = int(row.get(compressed_col, 0)) == 1
    location, filename = extract_location_and_filename(csv_path)
    stem = Path(filename).stem
    dest_name = f"{location}_{stem}.jpg"
    
    fp = None
    if not compressed:
        fp = open_uncompressed_image(base_path, csv_path)
    else:
        fp = open_compressed_image(base_path, csv_path)
    if fp is None:
        return None
    try:
        if not image_passes_brightness(fp):
            return None
        jpeg_bytes = convert_image_to_jpeg_bytes(fp)
        if jpeg_bytes is None:
            return None
        return (dest_name, jpeg_bytes)
    finally:
        try:
            fp.close()
        except Exception:
            pass


def process_batch(batch: list[dict], base_path: Path, compressed_col: str) -> dict[str, bytes]:
    results = {}
    for row in batch:
        result = process_single_row_to_memory(row, base_path, compressed_col)
        if result:
            filename, jpeg_bytes = result
            base_name = Path(filename).stem
            ext = Path(filename).suffix
            counter = 1
            unique_name = filename
            while unique_name in results:
                unique_name = f"{base_name}_{counter}{ext}"
                counter += 1
            results[unique_name] = jpeg_bytes
    return results


def create_tarball_from_memory(image_dict: dict[str, bytes], output_path: Path) -> None:
    with tarfile.open(output_path, "w:gz") as tar:
        for filename, data in tqdm(image_dict.items(), desc=f"アーカイブ作成中 ({output_path.name})"):
            tarinfo = tarfile.TarInfo(name=filename)
            tarinfo.size = len(data)
            tar.addfile(tarinfo, io.BytesIO(data))


def get_rain_category(row: dict, point_cols: list[str], rain_threshold: float, suspect_threshold: float) -> str:
    max_val = 0.0
    for col in point_cols:
        try:
            val = float(row.get(col, "0") or 0)
            max_val = max(max_val, val)
        except (ValueError, TypeError):
            continue
    
    if max_val >= rain_threshold:
        return "rain"
    elif max_val > suspect_threshold:
        return "suspect"
    else:
        return "clear"


def main() -> None:
    input_csv = INPUT_CSV
    base_path = BASE_PATH
    dataset_dir = DATASET_DIR
    compressed_col = COMPRESSED_COL
    brightness = BRIGHTNESS_THRESHOLD
    max_workers = MAX_WORKERS
    batch_size = BATCH_SIZE
    max_rain_rows = MAX_RAIN_ROWS
    rain_point_cols = RAIN_POINT_COLS
    rain_threshold = RAIN_THRESHOLD_MMH
    suspect_threshold = SUSPECT_THRESHOLD_MMH
    progress_interval = PROGRESS_UPDATE_INTERVAL

    print("=" * 60)
    print("画像コピー・フィルタリング処理開始 [最適化版]")
    print("=" * 60)
    print(f"入力CSV: {input_csv}")
    print(f"ベースパス: {base_path}")
    print(f"出力先: {dataset_dir}")
    print(f"降雨判定: 9ポイントの最大値が{rain_threshold}mm/h以上 → rain")
    print(f"疑惑判定: {suspect_threshold}mm/h超 〜 {rain_threshold}mm/h未満 → suspect_rain")
    print(f"非降雨判定: {suspect_threshold}mm/h以下 → clear")
    print(f"輝度閾値: {brightness} {'(スキップ)' if SKIP_BRIGHTNESS_CHECK else '(チェック有効)'}")
    print(f"並列ワーカー数: {max_workers}")
    print(f"バッチサイズ: {batch_size}行/バッチ")
    print(f"プログレス更新間隔: {progress_interval}バッチ")
    if max_rain_rows is None:
        print(f"降雨画像処理: 全て処理")
    else:
        print(f"最大降雨行数: {max_rain_rows}")
    print("=" * 60)

    if not input_csv.exists():
        print(f"エラー: 入力CSVが見つかりません: {input_csv}")
        return

    rain_images = {}
    suspect_images = {}
    clear_images = {}

    # PHASE 1: 収集
    print("\nフェーズ1: 降雨・疑惑画像を収集中...")
    rain_rows = []
    suspect_rows = []
    rain_candidates_count = 0
    suspect_candidates_count = 0
    
    start_time = time.time()
    with input_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in tqdm(reader, desc="CSV走査中"):
            category = get_rain_category(row, rain_point_cols, rain_threshold, suspect_threshold)
            if category == "rain":
                rain_candidates_count += 1
                if max_rain_rows is None or len(rain_rows) < max_rain_rows:
                    rain_rows.append(row)
            elif category == "suspect":
                suspect_candidates_count += 1
                suspect_rows.append(row)
    csv_scan_time = time.time() - start_time
    
    if max_rain_rows is None:
        print(f"降雨候補総数: {rain_candidates_count}行（全て処理）")
    else:
        print(f"降雨候補総数: {rain_candidates_count}行（処理対象: {len(rain_rows)}行）")
    print(f"疑惑候補総数: {suspect_candidates_count}行（全て処理）")
    print(f"CSV走査時間: {csv_scan_time:.1f}秒")
    
    # 降雨画像処理
    rain_batches = [rain_rows[i:i + batch_size] for i in range(0, len(rain_rows), batch_size)]
    print(f"\n降雨バッチ数: {len(rain_batches)}")
    
    # 最初の100バッチで処理速度を測定
    print("降雨画像をバッチ並列処理中...")
    start_time = time.time()
    completed_count = 0
    batch_times = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_batch, batch, base_path, compressed_col): idx 
                   for idx, batch in enumerate(rain_batches)}
        
        pbar = tqdm(total=len(futures), desc="降雨バッチ処理", mininterval=5.0, maxinterval=30.0)
        for future in as_completed(futures):
            batch_results = future.result()
            for filename, jpeg_bytes in batch_results.items():
                base_name = Path(filename).stem
                ext = Path(filename).suffix
                counter = 1
                unique_name = filename
                while unique_name in rain_images:
                    unique_name = f"{base_name}_{counter}{ext}"
                    counter += 1
                rain_images[unique_name] = jpeg_bytes
            
            completed_count += 1
            
            # 最初の100バッチで速度測定
            if completed_count <= 100:
                elapsed = time.time() - start_time
                batch_times.append(elapsed / completed_count)
                if completed_count == 100:
                    avg_time_per_batch = sum(batch_times) / len(batch_times)
                    remaining_batches = len(futures) - completed_count
                    estimated_remaining_time = remaining_batches * avg_time_per_batch
                    print(f"\n推定残り時間: {estimated_remaining_time/60:.1f}分 ({estimated_remaining_time/3600:.1f}時間)")
            
            if completed_count % progress_interval == 0 or completed_count == len(futures):
                pbar.update(progress_interval if completed_count % progress_interval == 0 else completed_count % progress_interval)
                pbar.set_postfix({"画像数": len(rain_images)})
        pbar.close()
    
    rain_process_time = time.time() - start_time
    print(f"降雨画像コピー成功: {len(rain_images)}枚 / {len(rain_rows)}行（成功率: {len(rain_images)/len(rain_rows)*100:.1f}%）")
    print(f"処理時間: {rain_process_time/60:.1f}分 ({rain_process_time/3600:.1f}時間)")
    
    # 疑惑画像処理
    suspect_batches = [suspect_rows[i:i + batch_size] for i in range(0, len(suspect_rows), batch_size)]
    print(f"\n疑惑バッチ数: {len(suspect_batches)}")
    
    print("疑惑画像をバッチ並列処理中...")
    start_time = time.time()
    completed_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_batch, batch, base_path, compressed_col): idx 
                   for idx, batch in enumerate(suspect_batches)}
        
        pbar = tqdm(total=len(futures), desc="疑惑バッチ処理", mininterval=5.0, maxinterval=30.0)
        for future in as_completed(futures):
            batch_results = future.result()
            for filename, jpeg_bytes in batch_results.items():
                base_name = Path(filename).stem
                ext = Path(filename).suffix
                counter = 1
                unique_name = filename
                while unique_name in suspect_images:
                    unique_name = f"{base_name}_{counter}{ext}"
                    counter += 1
                suspect_images[unique_name] = jpeg_bytes
            
            completed_count += 1
            if completed_count % progress_interval == 0 or completed_count == len(futures):
                pbar.update(progress_interval if completed_count % progress_interval == 0 else completed_count % progress_interval)
                pbar.set_postfix({"画像数": len(suspect_images)})
        pbar.close()
    
    suspect_process_time = time.time() - start_time
    print(f"疑惑画像コピー成功: {len(suspect_images)}枚 / {len(suspect_rows)}行（成功率: {len(suspect_images)/len(suspect_rows)*100:.1f}%）")
    print(f"処理時間: {suspect_process_time/60:.1f}分")

    # PHASE 2 & 3: Clear images
    if len(rain_images) == 0:
        print("降雨画像が0枚のため、非降雨画像の処理をスキップします。")
    else:
        print(f"\nフェーズ2: 非降雨画像を{len(rain_images)}枚ランダム選択中...")
        reservoir = []
        m = 0
        with input_csv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in tqdm(reader, desc="非降雨選択"):
                category = get_rain_category(row, rain_point_cols, rain_threshold, suspect_threshold)
                if category == "clear":
                    m += 1
                    if len(reservoir) < len(rain_images):
                        reservoir.append(row.copy())
                    else:
                        j = random.randrange(m)
                        if j < len(rain_images):
                            reservoir[j] = row.copy()
        print(f"リザーバに{len(reservoir)}個の候補を選択（非降雨画像総数: {m}）")

        print(f"\nフェーズ3: 非降雨画像をバッチ処理中...")
        clear_batches = [reservoir[i:i + batch_size] for i in range(0, len(reservoir), batch_size)]
        print(f"非降雨バッチ数: {len(clear_batches)}")
        
        start_time = time.time()
        completed_count = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_batch, batch, base_path, compressed_col): idx 
                       for idx, batch in enumerate(clear_batches)}
            
            pbar = tqdm(total=len(futures), desc="非降雨バッチ処理", mininterval=5.0, maxinterval=30.0)
            for future in as_completed(futures):
                batch_results = future.result()
                for filename, jpeg_bytes in batch_results.items():
                    if len(clear_images) >= len(rain_images):
                        break
                    base_name = Path(filename).stem
                    ext = Path(filename).suffix
                    counter = 1
                    unique_name = filename
                    while unique_name in clear_images:
                        unique_name = f"{base_name}_{counter}{ext}"
                        counter += 1
                    clear_images[unique_name] = jpeg_bytes
                
                completed_count += 1
                if completed_count % progress_interval == 0 or completed_count == len(futures):
                    pbar.update(progress_interval if completed_count % progress_interval == 0 else completed_count % progress_interval)
                    pbar.set_postfix({"画像数": len(clear_images)})
            pbar.close()
        
        clear_process_time = time.time() - start_time
        print(f"初期コピー: {len(clear_images)}/{len(rain_images)}枚")
        print(f"処理時間: {clear_process_time/60:.1f}分")

        # Fill remaining if needed
        if len(clear_images) < len(rain_images):
            print(f"\n不足分（{len(rain_images) - len(clear_images)}枚）を補充中...")
            attempted_keys = {row.get("path") for row in reservoir}
            remaining_rows = []
            needed = (len(rain_images) - len(clear_images)) * 2
            
            with input_csv.open("r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in tqdm(reader, desc="不足分収集"):
                    if len(remaining_rows) >= needed:
                        break
                    key = row.get("path")
                    if key in attempted_keys:
                        continue
                    category = get_rain_category(row, rain_point_cols, rain_threshold, suspect_threshold)
                    if category == "clear":
                        remaining_rows.append(row)
                        attempted_keys.add(key)
            
            remaining_batches = [remaining_rows[i:i + batch_size] for i in range(0, len(remaining_rows), batch_size)]
            
            completed_count = 0
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(process_batch, batch, base_path, compressed_col): idx 
                           for idx, batch in enumerate(remaining_batches)}
                
                pbar = tqdm(total=len(futures), desc="不足分補充", mininterval=5.0, maxinterval=30.0)
                for future in as_completed(futures):
                    if len(clear_images) >= len(rain_images):
                        break
                    batch_results = future.result()
                    for filename, jpeg_bytes in batch_results.items():
                        if len(clear_images) >= len(rain_images):
                            break
                        base_name = Path(filename).stem
                        ext = Path(filename).suffix
                        counter = 1
                        unique_name = filename
                        while unique_name in clear_images:
                            unique_name = f"{base_name}_{counter}{ext}"
                            counter += 1
                        clear_images[unique_name] = jpeg_bytes
                    
                    completed_count += 1
                    if completed_count % progress_interval == 0 or completed_count == len(futures):
                        pbar.update(progress_interval if completed_count % progress_interval == 0 else completed_count % progress_interval)
                        pbar.set_postfix({"画像数": len(clear_images)})
                pbar.close()
            
            print(f"最終的な非降雨画像: {len(clear_images)}/{len(rain_images)}枚")

    # PHASE 4: Create archives
    print("\n" + "=" * 60)
    print("メモリ上の画像データから圧縮アーカイブを作成中...")
    print("=" * 60)
    
    rain_archive = dataset_dir / "rain.tar.gz"
    suspect_archive = dataset_dir / "suspect_rain.tar.gz"
    clear_archive = dataset_dir / "clear.tar.gz"
    
    if rain_images:
        create_tarball_from_memory(rain_images, rain_archive)
        print(f"降雨画像アーカイブ作成完了: {rain_archive}")
    
    if suspect_images:
        create_tarball_from_memory(suspect_images, suspect_archive)
        print(f"疑惑画像アーカイブ作成完了: {suspect_archive}")
    
    if clear_images:
        create_tarball_from_memory(clear_images, clear_archive)
        print(f"非降雨画像アーカイブ作成完了: {clear_archive}")
    
    print("\n処理完了！")
    print(f"  降雨画像（≥{rain_threshold}mm/h）: {len(rain_images)}枚 → {rain_archive}")
    print(f"  疑惑画像（{suspect_threshold} < x < {rain_threshold}mm/h）: {len(suspect_images)}枚 → {suspect_archive}")
    print(f"  非降雨画像（≤{suspect_threshold}mm/h）: {len(clear_images)}枚 → {clear_archive}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Colab utility: build balanced rain/clear image archives with incremental saving."""

from __future__ import annotations

import csv
import io
import math
import os
import random
import re
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Optional

from PIL import Image
from tqdm import tqdm


# ============================================================================
# 設定値（必要に応じてColabで環境変数を上書きしてください）
# ============================================================================
BASE_PATH = Path(os.environ.get("COLAB_BASE_PATH", "/content/drive/MyDrive/XRAIN/yano/wni_all_image_final"))
DATASET_DIR = Path(os.environ.get("COLAB_DATASET_DIR", "/content/drive/MyDrive/XRAIN/yano/20250601~20251020_dataset"))
INPUT_CSV = Path(os.environ.get("COLAB_INPUT_CSV", str(DATASET_DIR / "wni_image_with_rainfall.csv")))

RAIN_POINT_COLS = [
    "rain_T_left",
    "rain_T_center",
    "rain_T_right",
    "rain_M_left",
    "rain_M_center",
    "rain_M_right",
    "rain_B_left",
    "rain_B_center",
    "rain_B_right",
]

COMPRESSED_COL = "compressed"
RAIN_THRESHOLD_MMH = float(os.environ.get("COLAB_RAIN_THRESHOLD", 0.5))
SUSPECT_THRESHOLD_MMH = float(os.environ.get("COLAB_SUSPECT_THRESHOLD", 0.0))
USE_AVERAGE_RAIN_CHECK = os.environ.get("COLAB_USE_AVERAGE", "1") == "1"

BRIGHTNESS_THRESHOLD = int(os.environ.get("COLAB_BRIGHTNESS_THRESHOLD", 100))
SKIP_BRIGHTNESS_CHECK = os.environ.get("COLAB_SKIP_BRIGHTNESS", "0") == "1"

MAX_WORKERS = int(os.environ.get("COLAB_MAX_WORKERS", max(4, (os.cpu_count() or 4) * 2)))
BATCH_SIZE = int(os.environ.get("COLAB_BATCH_SIZE", 200))
PROGRESS_UPDATE_INTERVAL = int(os.environ.get("COLAB_PROGRESS_INTERVAL", 20))
MAX_RAIN_ROWS: Optional[int] = (
    int(env_val) if (env_val := os.environ.get("COLAB_MAX_RAIN_ROWS")) else None
)

ENABLE_INCREMENTAL_SAVE = os.environ.get("COLAB_ENABLE_INCREMENTAL", "1") == "1"
MAX_MEMORY_GB = float(os.environ.get("COLAB_MAX_MEMORY_GB", 24.0))

ENABLE_SUSPECT_ARCHIVE = os.environ.get("COLAB_ENABLE_SUSPECT", "1") == "1"
CLEAR_SAMPLE_MULTIPLIER = int(os.environ.get("COLAB_CLEAR_MULTIPLIER", 2))

RAIN_DATA_START = datetime.strptime(
    os.environ.get("COLAB_RAIN_START", "2025-06-01 04:00:00"), "%Y-%m-%d %H:%M:%S"
)
RAIN_DATA_END = datetime.strptime(
    os.environ.get("COLAB_RAIN_END", "2025-10-19 21:00:00"), "%Y-%m-%d %H:%M:%S"
)


# ============================================================================
# 内部定数
# ============================================================================
MEMORY_SAMPLE_SIZE = 256
_PATH_TIMESTAMP_RE = re.compile(r"(20\d{12})")
_ARCHIVE_INDEX_CACHE: dict[str, dict[str, tuple[Path, str]]] = {}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_location_and_filename(csv_path: str) -> tuple[str, str]:
    path = Path(csv_path)
    parts = list(path.parts)
    if "wni_all_image_final" in parts:
        idx = parts.index("wni_all_image_final")
        location = parts[idx + 1] if idx + 1 < len(parts) else parts[-1]
    else:
        location = parts[0] if parts else "unknown"
    return location, path.name


def parse_timestamp_from_row(row: dict) -> Optional[datetime]:
    ts_text = (row.get("timestamp") or "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        if not ts_text:
            break
        try:
            return datetime.strptime(ts_text, fmt)
        except ValueError:
            continue
    path = row.get("path") or ""
    match = _PATH_TIMESTAMP_RE.search(path)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
        except ValueError:
            return None
    return None


def build_archive_index(location_dir: Path) -> dict[str, tuple[Path, str]]:
    cache_key = str(location_dir.resolve())
    cached = _ARCHIVE_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    index: dict[str, tuple[Path, str]] = {}
    for tar_path in sorted(location_dir.glob("*.tar.gz")):
        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                for member in tar.getmembers():
                    name = Path(member.name).name
                    index.setdefault(name, (tar_path, member.name))
        except (tarfile.TarError, OSError):
            continue

    _ARCHIVE_INDEX_CACHE[cache_key] = index
    return index


def load_image_bytes(csv_path: str, base_path: Path, is_compressed: bool) -> Optional[bytes]:
    if not csv_path:
        return None

    rel_path = Path(csv_path)
    try:
        rel_path = rel_path.relative_to("wni_all_image_final")
    except ValueError:
        pass

    if not is_compressed:
        candidate = base_path.joinpath(rel_path)
        if candidate.exists():
            try:
                return candidate.read_bytes()
            except OSError:
                return None
        return None

    parts = list(rel_path.parts)
    if not parts:
        return None
    location = parts[0]
    filename = rel_path.name
    location_dir = base_path.joinpath(location)
    index = build_archive_index(location_dir)
    target = index.get(filename)
    if not target:
        return None
    tar_path, member_name = target
    try:
        with tarfile.open(tar_path, "r:gz") as tar:
            try:
                member = tar.getmember(member_name)
            except KeyError:
                return None
            extracted = tar.extractfile(member)
            if extracted is None:
                return None
            data = extracted.read()
            extracted.close()
            return data
    except (tarfile.TarError, OSError):
        return None


def image_passes_brightness(buffer: BinaryIO, threshold: int = BRIGHTNESS_THRESHOLD) -> bool:
    if SKIP_BRIGHTNESS_CHECK:
        return True
    try:
        buffer.seek(0)
        img = Image.open(buffer).convert("HSV")
        _, _, v = img.split()
        mean_v = sum(v.getdata()) / (v.size[0] * v.size[1])
        return mean_v >= threshold
    except Exception:
        return False


def convert_image_to_jpeg_bytes(buffer: BinaryIO) -> Optional[bytes]:
    try:
        buffer.seek(0)
        img = Image.open(buffer).convert("RGB")
        output = io.BytesIO()
        img.save(output, format="JPEG", quality=90)
        return output.getvalue()
    except Exception:
        return None


def process_single_row_to_memory(row: dict, base_path: Path, compressed_col: str) -> Optional[tuple[str, bytes]]:
    csv_path = row.get("path") or ""
    is_compressed = str(row.get(compressed_col, "0")).strip() == "1"

    raw_bytes = load_image_bytes(csv_path, base_path, is_compressed)
    if raw_bytes is None:
        return None

    buffer = io.BytesIO(raw_bytes)
    if not image_passes_brightness(buffer):
        return None

    jpeg_bytes = convert_image_to_jpeg_bytes(buffer)
    if jpeg_bytes is None:
        return None

    location, filename = extract_location_and_filename(csv_path)
    dest_name = f"{location}_{Path(filename).stem}.jpg"
    return dest_name, jpeg_bytes


def process_batch_bulk(batch: list[dict], base_path: Path, compressed_col: str) -> dict[str, bytes]:
    results: dict[str, bytes] = {}
    for row in batch:
        processed = process_single_row_to_memory(row, base_path, compressed_col)
        if not processed:
            continue
        name, data = processed
        unique_name = name
        counter = 1
        stem = Path(name).stem
        suffix = Path(name).suffix
        while unique_name in results:
            unique_name = f"{stem}_{counter}{suffix}"
            counter += 1
        results[unique_name] = data
    return results


def estimate_memory_gb(images: dict[str, bytes]) -> float:
    if not images:
        return 0.0
    sample = list(images.values())[: min(len(images), MEMORY_SAMPLE_SIZE)]
    if not sample:
        return 0.0
    avg_size = sum(len(b) for b in sample) / len(sample)
    return (avg_size * len(images)) / (1024 ** 3)


def save_intermediate_archive(images: dict[str, bytes], output_path: Path, category_name: str) -> int:
    if not images:
        return 0

    print(f"\nWARNING: {category_name}画像の途中保存を実行します ({len(images):,}枚)")
    mode = "a:gz" if output_path.exists() else "w:gz"
    try:
        with tarfile.open(output_path, mode) as tar:
            for filename, data in images.items():
                tarinfo = tarfile.TarInfo(name=filename)
                tarinfo.size = len(data)
                tar.addfile(tarinfo, io.BytesIO(data))
    except (tarfile.TarError, OSError) as exc:
        print(f"   エラー: 途中保存に失敗しました ({exc})")
        return 0

    saved = len(images)
    images.clear()
    return saved


def create_tarball_from_memory(images: dict[str, bytes], output_path: Path) -> int:
    if not images:
        return 0

    mode = "a:gz" if ENABLE_INCREMENTAL_SAVE and output_path.exists() else "w:gz"
    with tarfile.open(output_path, mode) as tar:
        for filename, data in images.items():
            tarinfo = tarfile.TarInfo(name=filename)
            tarinfo.size = len(data)
            tar.addfile(tarinfo, io.BytesIO(data))

    saved = len(images)
    images.clear()
    return saved


def categorize_row(
    row: dict,
    point_cols: list[str],
    rain_threshold: float,
    suspect_threshold: float,
    use_average: bool,
) -> str:
    dt = parse_timestamp_from_row(row)
    if dt is None:
        return "skip_no_timestamp"
    if dt < RAIN_DATA_START or dt > RAIN_DATA_END:
        return "skip_outside_window"

    values: list[float] = []
    for col in point_cols:
        raw = row.get(col)
        if raw in (None, ""):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue
        values.append(val)

    if not values:
        return "skip_no_rain_data"

    metric = sum(values) / len(values) if use_average else max(values)
    if metric >= rain_threshold:
        return "rain"
    if metric > suspect_threshold:
        return "suspect"
    return "clear"


def sample_clear_rows(
    csv_path: Path,
    target_count: int,
    point_cols: list[str],
    rain_threshold: float,
    suspect_threshold: float,
    use_average: bool,
    already_selected: Optional[set[str]] = None,
) -> tuple[list[dict], int]:
    if target_count <= 0:
        return [], 0

    reservoir: list[dict] = []
    seen = 0
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            path = row.get("path") or ""
            if already_selected and path in already_selected:
                continue
            category = categorize_row(row, point_cols, rain_threshold, suspect_threshold, use_average)
            if category != "clear":
                continue
            seen += 1
            row_copy = row.copy()
            if len(reservoir) < target_count:
                reservoir.append(row_copy)
            else:
                j = random.randrange(seen)
                if j < target_count:
                    reservoir[j] = row_copy
    return reservoir, seen


def process_all_images_bulk(
    rows: list[dict],
    base_path: Path,
    compressed_col: str,
    category_name: str,
    output_archive: Path,
) -> tuple[int, dict[str, bytes]]:
    if not rows:
        return 0, {}

    images: dict[str, bytes] = {}
    total_saved = 0
    batches = [rows[i : i + BATCH_SIZE] for i in range(0, len(rows), BATCH_SIZE)]

    print(f"{category_name}画像を処理中: {len(rows):,}行 -> {len(batches):,}バッチ")
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_batch_bulk, batch, base_path, compressed_col) for batch in batches]
        pbar = tqdm(total=len(futures), desc=f"{category_name}バッチ", unit="batch")
        for future in as_completed(futures):
            try:
                batch_result = future.result()
            except Exception as exc:
                print(f"\nWARNING: {category_name}バッチでエラー: {exc}")
                batch_result = {}

            for filename, data in batch_result.items():
                unique_name = filename
                counter = 1
                stem = Path(filename).stem
                suffix = Path(filename).suffix
                while unique_name in images:
                    unique_name = f"{stem}_{counter}{suffix}"
                    counter += 1
                images[unique_name] = data

            if ENABLE_INCREMENTAL_SAVE and estimate_memory_gb(images) >= MAX_MEMORY_GB:
                saved_now = save_intermediate_archive(images, output_archive, category_name)
                total_saved += saved_now

            pbar.update(1)
            if pbar.n % PROGRESS_UPDATE_INTERVAL == 0 or pbar.n == pbar.total:
                total_in_memory = len(images)
                total_images = total_saved + total_in_memory
                elapsed = max(time.time() - start_time, 1e-6)
                pbar.set_postfix(
                    保存済=f"{total_saved:,}",
                    メモリ内=f"{total_in_memory:,}",
                    速度=f"{total_images/elapsed:,.1f}枚/秒",
                )
        pbar.close()

    elapsed_time = time.time() - start_time
    total_images = total_saved + len(images)
    print(
        f"{category_name}処理完了: {total_images:,}枚 (保存済 {total_saved:,} / メモリ内 {len(images):,}) | "
        f"時間: {elapsed_time/60:.1f}分"
    )
    return total_saved, images


def main() -> None:
    print("=" * 70)
    print("コラボ画像抽出ツールを起動します")
    print("=" * 70)
    print(f"入力CSV: {INPUT_CSV}")
    print(f"ベース画像パス: {BASE_PATH}")
    print(f"出力ディレクトリ: {DATASET_DIR}")
    print(f"降雨評価: {'平均値' if USE_AVERAGE_RAIN_CHECK else '最大値'} >= {RAIN_THRESHOLD_MMH} -> rain")
    print(f"疑惑判定: >{SUSPECT_THRESHOLD_MMH} 〜 <{RAIN_THRESHOLD_MMH}")
    print(f"輝度チェック: {'スキップ' if SKIP_BRIGHTNESS_CHECK else f'Threshold {BRIGHTNESS_THRESHOLD}'}")
    print(f"ワーカー数: {MAX_WORKERS} / バッチ: {BATCH_SIZE} / メモリ閾値: {MAX_MEMORY_GB}GB")
    print(f"対象時間帯: {RAIN_DATA_START} 〜 {RAIN_DATA_END}")
    print("=" * 70)

    if not INPUT_CSV.exists():
        print(f"✖ 入力CSVが存在しません: {INPUT_CSV}")
        return

    ensure_dir(DATASET_DIR)

    rain_archive = DATASET_DIR / "rain.tar.gz"
    suspect_archive = DATASET_DIR / "suspect_rain.tar.gz"
    clear_archive = DATASET_DIR / "clear.tar.gz"
    for archive in (rain_archive, suspect_archive, clear_archive):
        if archive.exists():
            archive.unlink()

    point_cols = RAIN_POINT_COLS
    skip_counts: defaultdict[str, int] = defaultdict(int)
    rain_rows: list[dict] = []
    suspect_rows: list[dict] = []
    total_rows = 0

    print("CSVを走査してカテゴリ分け中...")
    with INPUT_CSV.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in tqdm(reader, desc="カテゴリ抽出"):
            total_rows += 1
            category = categorize_row(
                row,
                point_cols,
                RAIN_THRESHOLD_MMH,
                SUSPECT_THRESHOLD_MMH,
                USE_AVERAGE_RAIN_CHECK,
            )
            if category == "rain":
                if MAX_RAIN_ROWS is None or len(rain_rows) < MAX_RAIN_ROWS:
                    rain_rows.append(row.copy())
            elif category == "suspect":
                suspect_rows.append(row.copy())
            elif category.startswith("skip_"):
                skip_counts[category] += 1

    print(f"総行数: {total_rows:,} / 降雨候補: {len(rain_rows):,} / 疑惑: {len(suspect_rows):,}")
    if skip_counts:
        print("スキップ理由内訳:")
        for reason, count in sorted(skip_counts.items()):
            print(f"  - {reason}: {count:,}")

    rain_saved, rain_images = process_all_images_bulk(
        rain_rows,
        BASE_PATH,
        COMPRESSED_COL,
        "降雨",
        rain_archive,
    )
    rain_written = create_tarball_from_memory(rain_images, rain_archive)
    rain_total = rain_saved + rain_written
    print(f"降雨アーカイブ完成: {rain_total:,}枚 -> {rain_archive}")

    suspect_total = 0
    if ENABLE_SUSPECT_ARCHIVE and suspect_rows:
        suspect_saved, suspect_images = process_all_images_bulk(
            suspect_rows,
            BASE_PATH,
            COMPRESSED_COL,
            "疑惑",
            suspect_archive,
        )
        suspect_written = create_tarball_from_memory(suspect_images, suspect_archive)
        suspect_total = suspect_saved + suspect_written
        print(f"疑惑アーカイブ完成: {suspect_total:,}枚 -> {suspect_archive}")
    else:
        print("疑惑画像の出力はスキップしました")

    if rain_total == 0:
        print("降雨画像が0枚のため、非降雨処理は行いません")
        return

    selected_paths: set[str] = set()
    clear_rows: list[dict] = []
    round_id = 0
    while len(clear_rows) < rain_total:
        remaining = rain_total - len(clear_rows)
        request = max(remaining, remaining * CLEAR_SAMPLE_MULTIPLIER)
        round_id += 1
        candidates, seen = sample_clear_rows(
            INPUT_CSV,
            request,
            point_cols,
            RAIN_THRESHOLD_MMH,
            SUSPECT_THRESHOLD_MMH,
            USE_AVERAGE_RAIN_CHECK,
            already_selected=selected_paths,
        )
        if not candidates:
            print(f"WARNING: 非降雨候補を追加できませんでした (round {round_id})")
            break
        for row in candidates:
            path = row.get("path")
            if path:
                selected_paths.add(path)
        clear_rows.extend(candidates)
        print(f"非降雨候補を追加: {len(candidates):,}行 (累計 {len(clear_rows):,}/{rain_total:,})")
        if seen == 0 or len(candidates) < request:
            break

    if len(clear_rows) > rain_total:
        clear_rows = clear_rows[:rain_total]

    clear_saved, clear_images = process_all_images_bulk(
        clear_rows,
        BASE_PATH,
        COMPRESSED_COL,
        "非降雨",
        clear_archive,
    )
    clear_written = create_tarball_from_memory(clear_images, clear_archive)
    clear_total = clear_saved + clear_written

    if clear_total < rain_total:
        warning_msg = (
            f"WARNING: 非降雨画像が不足しています: {clear_total:,}/{rain_total:,}枚。\n"
            "   輝度閾値を下げるかCLEAR_SAMPLE_MULTIPLIERを増やして再実行してください。"
        )
        print(warning_msg)
    else:
        print(f"非降雨アーカイブ完成: {clear_total:,}枚 -> {clear_archive}")

    print("=" * 70)
    print("処理完了")
    print("=" * 70)


if __name__ == "__main__":
    main()

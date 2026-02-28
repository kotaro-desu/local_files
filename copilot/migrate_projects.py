#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""project1~3 ディレクトリから wni_all_image_final への移行スクリプト

特徴:
- project1, project2, project3 のみを処理対象とする
- 構造: project*/場所/日時/画像 → wni_all_image_final/場所/日時/画像
- (n) 付き重複 (例: foo (1).jpg) は base が存在 or 既にDSTにある場合は削除
- 同名ファイルが既にDSTに存在する場合、ソース側を削除 (重複排除)
- 日付ディレクトリ内移動後に空なら削除
- ロケーションディレクトリも空になれば削除
- **完全同期処理**: 並列処理を行わず、ファイル操作ごとにサーバーの応答を待つ

設定:
- DRY_RUN を True にすると実際の操作は行わない（テスト用）
"""
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List

# ========= 設定 =========
SRC_ROOT = Path("/content/drive/MyDrive/yano/wni_image_storage")
DST_ROOT = Path("/content/drive/MyDrive/yano/wni_all_image_final")

# 処理対象のプロジェクトディレクトリ名
TARGET_PROJECTS = ["project1", "project2", "project3"]

# 正規表現パターン
loc_dup_suffix_pattern = re.compile(r" \(\d+\)$")
file_dup_pattern = re.compile(r"^(?P<stem>.+?) \((?P<num>\d+)\)(?P<ext>\.[^.]+)$")

# オプション
DRY_RUN = False
DELETE_SOURCE_DUP_SUFFIX = True
REMOVE_EMPTY_DATE = True
REMOVE_EMPTY_LOCATION = True
REMOVE_EMPTY_PROJECT = True

# リトライ設定
MAX_RETRIES = 3
RETRY_DELAY = 0.5  # リトライ間隔（秒）

# ========= 統計 =========

class Stats:
    def __init__(self):
        self.counters: Dict[str, int] = {}
        self.samples: Dict[str, List[str]] = {
            "deleted_variants": [],
            "deleted_duplicates": [],
            "moved_files": []
        }
    
    def inc(self, key: str, value: int = 1):
        self.counters[key] = self.counters.get(key, 0) + value
    
    def sample(self, key: str, value: str, limit: int = 20):
        lst = self.samples.get(key)
        if lst is not None and len(lst) < limit:
            lst.append(value)
    
    def dump(self):
        print("\n" + "=" * 60)
        print("統計情報")
        print("=" * 60)
        for key, count in sorted(self.counters.items()):
            print(f"{key:30s}: {count:6d}")
        
        for key, samples in self.samples.items():
            if samples:
                print(f"\n[{key}] (最大{len(samples)}件表示)")
                for sample in samples:
                    print(f"  {sample}")
        print("=" * 60)

# ========= ユーティリティ =========

def canonical_location_name(name: str) -> str:
    """場所名の正規化: ' (n)' サフィックスを除去"""
    return loc_dup_suffix_pattern.sub("", name.strip())

def wait_for_operation(path: Path, should_exist: bool, max_retries: int = MAX_RETRIES) -> bool:
    """
    ファイルシステム操作の完了を確認する
    
    Args:
        path: 確認対象のパス
        should_exist: 操作後に存在すべきか（True=移動/作成後、False=削除後）
        max_retries: 最大リトライ回数
    
    Returns:
        bool: 期待通りの状態になったか
    """
    if DRY_RUN:
        return True
    
    for attempt in range(max_retries):
        # バッファをフラッシュして確実に同期
        try:
            os.sync()
        except Exception:
            pass
        
        exists = path.exists()
        
        if exists == should_exist:
            return True
        
        if attempt < max_retries - 1:
            time.sleep(RETRY_DELAY)
    
    return False

# ========= ファイル処理 =========

def handle_file(src_file: Path, dst_parent: Path, stats: Stats) -> bool:
    """
    単一ファイルを処理する（移動 or 削除）
    
    Returns:
        bool: ファイルが削除された場合 True、移動された場合 False
    """
    fname = src_file.name
    dst_file = dst_parent / fname
    
    # (n) 付きバリアントの検出
    variant_match = file_dup_pattern.match(fname)
    if variant_match:
        stem = variant_match.group("stem")
        ext = variant_match.group("ext")
        base_name = f"{stem}{ext}"
        
        # ベースファイルが同じディレクトリまたは移動先に存在するか確認
        base_in_same = (src_file.parent / base_name).exists()
        base_in_dest = (dst_parent / base_name).exists()
        
        if base_in_same or base_in_dest:
            # バリアントファイルを削除
            if DRY_RUN:
                print(f"[DRY][DEL VARIANT] {src_file} (base: {base_name})")
            else:
                try:
                    src_file.unlink()
                    # 削除完了を確認
                    if not wait_for_operation(src_file, should_exist=False):
                        print(f"[WARNING] 削除確認失敗 {src_file}")
                    print(f"[DEL VARIANT] {src_file}")
                except FileNotFoundError:
                    # 既に削除済み
                    pass
                except Exception as e:
                    print(f"[ERROR] バリアント削除失敗 {src_file}: {e}")
                    stats.inc("errors")
                    return False
            
            stats.inc("variant_deleted")
            stats.sample("deleted_variants", str(src_file))
            return True
    
    # 移動先に同名ファイルが既に存在する場合、ソースを削除
    if dst_file.exists():
        if DRY_RUN:
            print(f"[DRY][DEL DUP] {src_file} (dst exists: {dst_file})")
        else:
            try:
                src_file.unlink()
                # 削除完了を確認
                if not wait_for_operation(src_file, should_exist=False):
                    print(f"[WARNING] 削除確認失敗 {src_file}")
                print(f"[DEL DUP] {src_file}")
            except FileNotFoundError:
                # 既に削除済み
                pass
            except Exception as e:
                print(f"[ERROR] 重複削除失敗 {src_file}: {e}")
                stats.inc("errors")
                return False
        
        stats.inc("duplicate_deleted")
        stats.sample("deleted_duplicates", str(src_file))
        return True
    
    # 通常の移動
    if DRY_RUN:
        print(f"[DRY][MOVE] {src_file} -> {dst_file}")
    else:
        try:
            shutil.move(str(src_file), str(dst_file))
            # 移動完了を確認（移動先に存在、移動元に存在しない）
            if not wait_for_operation(dst_file, should_exist=True):
                print(f"[WARNING] 移動先確認失敗 {dst_file}")
            if not wait_for_operation(src_file, should_exist=False):
                print(f"[WARNING] 移動元削除確認失敗 {src_file}")
            print(f"[MOVE] {src_file.name} -> {dst_file.parent.name}/{dst_file.name}")
        except FileNotFoundError:
            # 既に移動済み
            pass
        except Exception as e:
            print(f"[ERROR] 移動失敗 {src_file} -> {dst_file}: {e}")
            stats.inc("errors")
            return False
    
    stats.inc("files_moved")
    stats.sample("moved_files", f"{src_file} -> {dst_file}", limit=10)
    return False

# ========= ディレクトリ処理 =========

def process_date_directory(date_dir: Path, dst_loc: Path, stats: Stats):
    """日付ディレクトリ内のファイルを処理"""
    date_name = date_dir.name
    dst_date = dst_loc / date_name
    
    # 移動先の日付ディレクトリを作成
    if not DRY_RUN:
        try:
            dst_date.mkdir(parents=True, exist_ok=True)
            # ディレクトリ作成完了を確認
            if not wait_for_operation(dst_date, should_exist=True):
                print(f"[WARNING] ディレクトリ作成確認失敗 {dst_date}")
        except Exception as e:
            print(f"[ERROR] 日付ディレクトリ作成失敗 {dst_date}: {e}")
            stats.inc("errors")
            return
    
    stats.inc("date_dirs_processed")
    
    # 日付ディレクトリ内のファイルを処理
    try:
        files = sorted([f for f in date_dir.iterdir() if f.is_file()])
    except Exception as e:
        print(f"[ERROR] ファイル一覧取得失敗 {date_dir}: {e}")
        stats.inc("errors")
        return
    
    for file in files:
        handle_file(file, dst_date, stats)
    
    # 空の日付ディレクトリを削除
    if REMOVE_EMPTY_DATE and not DRY_RUN:
        try:
            # ディレクトリが空か確認
            if not any(date_dir.iterdir()):
                date_dir.rmdir()
                # 削除完了を確認
                if not wait_for_operation(date_dir, should_exist=False):
                    print(f"[WARNING] ディレクトリ削除確認失敗 {date_dir}")
                print(f"[REMOVE EMPTY DATE] {date_dir}")
                stats.inc("empty_date_deleted")
        except Exception as e:
            # 空でない場合はエラーにならない
            pass

def process_location_directory(loc_dir: Path, dst_root: Path, stats: Stats):
    """場所ディレクトリを処理"""
    canonical = canonical_location_name(loc_dir.name)
    dst_loc = dst_root / canonical
    
    # 移動先の場所ディレクトリを作成
    if not DRY_RUN:
        try:
            dst_loc.mkdir(parents=True, exist_ok=True)
            # ディレクトリ作成完了を確認
            if not wait_for_operation(dst_loc, should_exist=True):
                print(f"[WARNING] ディレクトリ作成確認失敗 {dst_loc}")
        except Exception as e:
            print(f"[ERROR] 場所ディレクトリ作成失敗 {dst_loc}: {e}")
            stats.inc("errors")
            return
    
    print(f"\n[LOCATION] {loc_dir.name} -> {canonical}")
    stats.inc("locations_processed")
    
    # 場所ディレクトリ直下のファイルを処理
    try:
        direct_files = sorted([f for f in loc_dir.iterdir() if f.is_file()])
    except Exception as e:
        print(f"[ERROR] 直下ファイル一覧取得失敗 {loc_dir}: {e}")
        stats.inc("errors")
        direct_files = []
    
    for file in direct_files:
        handle_file(file, dst_loc, stats)
    
    # 日付ディレクトリを処理
    try:
        date_dirs = sorted([d for d in loc_dir.iterdir() if d.is_dir()])
    except Exception as e:
        print(f"[ERROR] 日付ディレクトリ一覧取得失敗 {loc_dir}: {e}")
        stats.inc("errors")
        date_dirs = []
    
    for date_dir in date_dirs:
        process_date_directory(date_dir, dst_loc, stats)
    
    # 空の場所ディレクトリを削除
    if REMOVE_EMPTY_LOCATION and not DRY_RUN:
        try:
            if not any(loc_dir.iterdir()):
                loc_dir.rmdir()
                # 削除完了を確認
                if not wait_for_operation(loc_dir, should_exist=False):
                    print(f"[WARNING] ディレクトリ削除確認失敗 {loc_dir}")
                print(f"[REMOVE EMPTY LOCATION] {loc_dir}")
                stats.inc("empty_location_deleted")
        except Exception as e:
            pass

def process_project_directory(project_dir: Path, dst_root: Path, stats: Stats):
    """プロジェクトディレクトリを処理"""
    print(f"\n{'=' * 60}")
    print(f"プロジェクト処理開始: {project_dir.name}")
    print(f"{'=' * 60}")
    stats.inc("projects_processed")
    
    # プロジェクト内の場所ディレクトリを取得
    try:
        location_dirs = sorted([d for d in project_dir.iterdir() if d.is_dir()])
    except Exception as e:
        print(f"[ERROR] 場所ディレクトリ一覧取得失敗 {project_dir}: {e}")
        stats.inc("errors")
        return
    
    print(f"[INFO] 場所ディレクトリ数: {len(location_dirs)}")
    
    # 各場所ディレクトリを順次処理
    for loc_dir in location_dirs:
        process_location_directory(loc_dir, dst_root, stats)
    
    # 空のプロジェクトディレクトリを削除
    if REMOVE_EMPTY_PROJECT and not DRY_RUN:
        try:
            if not any(project_dir.iterdir()):
                project_dir.rmdir()
                # 削除完了を確認
                if not wait_for_operation(project_dir, should_exist=False):
                    print(f"[WARNING] ディレクトリ削除確認失敗 {project_dir}")
                print(f"[REMOVE EMPTY PROJECT] {project_dir}")
                stats.inc("empty_project_deleted")
        except Exception as e:
            pass
    
    print(f"\nプロジェクト処理完了: {project_dir.name}")

# ========= メイン =========

def main():
    print("=" * 60)
    print("project1~3 移行スクリプト")
    print("=" * 60)
    print(f"ソース: {SRC_ROOT}")
    print(f"移動先: {DST_ROOT}")
    print(f"DRY_RUN: {DRY_RUN}")
    print(f"対象プロジェクト: {', '.join(TARGET_PROJECTS)}")
    print("=" * 60)
    
    # ソースディレクトリの存在確認
    if not SRC_ROOT.exists():
        print(f"[ERROR] ソースディレクトリが見つかりません: {SRC_ROOT}")
        return
    
    # 移動先ディレクトリの作成
    if not DST_ROOT.exists() and not DRY_RUN:
        try:
            DST_ROOT.mkdir(parents=True, exist_ok=True)
            # ディレクトリ作成完了を確認
            if not wait_for_operation(DST_ROOT, should_exist=True):
                print(f"[WARNING] ディレクトリ作成確認失敗 {DST_ROOT}")
        except Exception as e:
            print(f"[ERROR] 移動先ディレクトリ作成失敗: {e}")
            return
    
    stats = Stats()
    
    # 対象プロジェクトディレクトリを取得
    project_dirs = []
    for project_name in TARGET_PROJECTS:
        project_path = SRC_ROOT / project_name
        if project_path.exists() and project_path.is_dir():
            project_dirs.append(project_path)
        else:
            print(f"[WARNING] プロジェクトが見つかりません: {project_path}")
    
    if not project_dirs:
        print("[ERROR] 処理対象のプロジェクトが見つかりません")
        return
    
    print(f"\n[INFO] 処理対象プロジェクト数: {len(project_dirs)}")
    
    # 各プロジェクトを順次処理（完全同期）
    for project_dir in project_dirs:
        process_project_directory(project_dir, DST_ROOT, stats)
    
    # 統計情報を表示
    stats.dump()
    
    print("\n処理完了")

if __name__ == "__main__":
    main()

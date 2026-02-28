"""rclone版アップロードプロセス (Project-1 用)
- Google Drive API を直接使わず rclone 経由でリモートへ転送
- projectX コンテナフォルダは作らず: <Remote Root>/<Location>/<YYYY-MM-DD>/<file.webp>
- CameraID -> Location 名 (CSV) を使用し、同一 Location 名は統一フォルダに集約
- 重複 Location 名 (正規化後) が異なる元名称を持つ場合は警告ログ
- バッチごとにローカル staging ディレクトリを構築 → rclone move で一括転送
- 転送成功後 staging 側は空になる (move)
- 監視用 status は UploadStatusManager を継続利用

前提:
 1. rclone remote 名 (例: wni-upload:) を shared_settings.rclone_remote に設定 (なければ 'wni-upload:' を既定)
 2. remote のルートが最終配置ルート (project コンテナなし)
 3. livecam_points_new.csv に CameraID,Location 列
"""
import os
import sys
import csv
import re
import json
import time
import logging
import shutil
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from threading import Lock, Thread, Event
import threading
import zoneinfo
import shlex
import math
import random
from collections import deque
from contextlib import nullcontext
from PIL import Image

from logger_setup import setup_logging
from status_manager import UploadStatusManager

# ---- 初期設定 ----
TZ = zoneinfo.ZoneInfo("Asia/Tokyo")
CONFIG_FILE = "config.json"
CSV_FILE = "livecam_points.csv"
BASE_DIR_DEFAULT = "structure_images"   # structure_images/Location/YYYY-MM-DD/*.webp
STAGING_ROOT = Path("rclone_staging")  # ルート (ワーカー別サブディレクトリを作成)
MAX_FILES_PER_BATCH_DEFAULT = 200
CHECK_INTERVAL_DEFAULT = 30
RCLONE_BIN = os.environ.get("RCLONE_BIN", "rclone")
RCLONE_TRANSFERS = int(os.environ.get("RCLONE_TRANSFERS", "8"))
RCLONE_CHECKERS = int(os.environ.get("RCLONE_CHECKERS", "8"))
RCLONE_EXTRA_ARGS = os.environ.get("RCLONE_EXTRA_ARGS", "")  # 追加オプション文字列
HIERARCHICAL_MODE = True  # 階層存在確認しつつ重複統合(既存優先)アップロードを行うモード
DATASET_DIR = Path("dataset")  # 過去データ (Location/DATE/*.webp もしくは CameraID/*.webp 想定)
WORKER_COUNT = int(os.environ.get("WORKER_COUNT", "10"))  # カメラID並列ワーカー数 (既定10) 環境で調整可
VERIFY_REMOTE = os.environ.get("VERIFY_REMOTE", "1") == "1"  # move後の反映確認を行う
VERIFY_ATTEMPTS = int(os.environ.get("VERIFY_ATTEMPTS", "5"))
VERIFY_BACKOFF_BASE = float(os.environ.get("VERIFY_BACKOFF_BASE", "0.5"))
SAFE_MODE = os.environ.get("SAFE_MODE", "0") == "1"  # True: copy->verify->delete / False: move 既存方式
LOCK_CLEAN_INTERVAL = int(os.environ.get("LOCK_CLEAN_INTERVAL", "600"))  # ロック辞書クリーン周期(秒)
VERIFY_ATTEMPTS_MAX = int(os.environ.get("VERIFY_ATTEMPTS_MAX", "12"))
ADAPTIVE_VERIFY = os.environ.get("ADAPTIVE_VERIFY", "1") == "1"  # 遅延が多い場合に VERIFY_ATTEMPTS を増加
BATCH_MODE = os.environ.get("BATCH_MODE", "1") == "1"  # True: 既存日付はバッチ一括、False: 旧ファイル単位
BURST_VERIFY_MODE = os.environ.get("BURST_VERIFY_MODE", "0") == "1"  # True: バースト→まとめて検証→成功分削除
BURST_WINDOW_SEC = int(os.environ.get("BURST_WINDOW_SEC", "300"))
COMPRESS_MODE = os.environ.get("COMPRESS_MODE", "0") == "1"  # True: 日付フォルダを圧縮してアーカイブでアップロード
FILTER_DIM = os.environ.get("FILTER_DIM", "1") == "1"  # True: 指定時間帯の暗い画像(HSV輝度<=閾値)を事前削除
FILTER_DIM_THRESHOLD = int(os.environ.get("FILTER_DIM_THRESHOLD", "50"))
SUB_BATCH_SIZE = int(os.environ.get("SUB_BATCH_SIZE", "20000"))  # ワーカー内のサブバッチサイズ


# ---- 重複/列挙失敗対策 設定 ----
REMOTE_LIST_MAX_RETRIES = 3            # 1回の列挙で rclone lsjson 再試行回数
REMOTE_LIST_FALLBACK = True            # lsjson 失敗後に lsf フォールバック
REMOTE_LIST_BACKOFF_BASE = 0.5         # lsjson リトライ指数バックオフ秒
DATE_DIR_FAIL_THRESHOLD = 5            # (loc,date) 連続失敗でサーキット開く閾値
DATE_DIR_COOLDOWN_SECONDS = 900        # サーキット開放待ち(秒)
REMOTE_CACHE_TTL = int(os.environ.get("REMOTE_CACHE_TTL", "60"))  # リモート列挙キャッシュTTL(秒)

# (loc,date) -> {fail_count:int, next_time:epoch(float)}
date_dir_fail_state = {}
location_locks: dict[str, Lock] = {}
stop_event = Event()
last_lock_clean_time = 0.0
verify_attempt_avg = 0.0  # 移動平均(指数) attempts 消費
verify_avg_alpha = 0.2
remote_files_cache: dict[str, tuple[float, set[str]]] = {}
upload_events = deque()  # (timestamp, count) で記録

# ---- バースト検証用レジストリ ----
# remote_date_path -> { filename -> local_path }
burst_registry: dict[str, dict[str, Path]] = {}
burst_registry_lock = Lock()

setup_logging("RCLONE_INIT")
logger = logging.getLogger(__name__)

# ---- 設定読み込み ----

def load_config():
    with open(CONFIG_FILE, encoding="utf-8") as f:
        return json.load(f)

def get_project_name():
    # 既存互換: ファイル名から project1 → Project-1-MyAccount を想定
    script = os.path.basename(sys.argv[0])
    m = re.match(r"project(\d+)", script, re.IGNORECASE)
    if not m:
        raise SystemExit("Script name must start with projectN")
    num = int(m.group(1))
    mapping = {
        1: "Project-1-MyAccount",
        2: "Project-2-MyOtherAccount",
        3: "Project-3-MyOtherAccount",
        4: "Project-4-MyOtherAccount",
    }
    if num not in mapping:
        raise SystemExit(f"Unsupported project number {num}")
    return mapping[num]

PROJECT_NAME = get_project_name()
CONFIG = load_config()
PROJECT_CONFIG = next(p for p in CONFIG.get("projects", []) if p.get("name") == PROJECT_NAME)
if not PROJECT_CONFIG.get("enabled", False):
    raise SystemExit(f"Project disabled: {PROJECT_NAME}")
SHARED = CONFIG.get("shared_settings", {})
BASE_DIR = Path(SHARED.get("base_dir", BASE_DIR_DEFAULT))
RCLONE_REMOTE = SHARED.get("rclone_remote", "wni-upload:")  # 末尾コロン含む想定
MAX_FILES_PER_BATCH = PROJECT_CONFIG.get("max_files_per_batch", MAX_FILES_PER_BATCH_DEFAULT)
CHECK_INTERVAL = PROJECT_CONFIG.get("check_interval", CHECK_INTERVAL_DEFAULT)
LONG_IDLE_SLEEP = int(os.environ.get("LONG_IDLE_SLEEP", "3600"))  # 1時間 (秒)

# Poll/backoff settings (depend on LONG_IDLE_SLEEP)
POLL_BASE = float(os.environ.get("POLL_BASE", "0.5"))
POLL_MAX = float(os.environ.get("POLL_MAX", str(LONG_IDLE_SLEEP)))
POLL_FACTOR = float(os.environ.get("POLL_FACTOR", "2.0"))
POLL_JITTER = float(os.environ.get("POLL_JITTER", "0.25"))  # ±25% jitter

setup_logging(PROJECT_NAME)
logger.info(f"[CONFIG] Project={PROJECT_NAME} BASE_DIR={BASE_DIR} RCLONE_REMOTE={RCLONE_REMOTE}")

# ---- 状態管理 ----
upload_status = UploadStatusManager(PROJECT_NAME)
operation_lock = Lock()

# ---- カメラ/ロケーションマップ ----

def load_camera_map():
    cam_map = {}
    emoji_pattern = re.compile(r'[\U00010000-\U0010ffff]', flags=re.UNICODE)
    with open(CSV_FILE, encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cam_id = row.get('CameraID')
            loc = row.get('Location', '')
            if not cam_id:
                continue
            cam_map[cam_id] = emoji_pattern.sub('', loc).strip()
    logger.info(f"[CSV] Loaded {len(cam_map)} camera locations")
    return cam_map

camera_map = load_camera_map()

# プロジェクトをラウンドロビン割当 (既存方式互換)
NUM_ACTIVE_PROJECTS = 3
cam_ids = list(camera_map.keys())
project_index = int(PROJECT_NAME.split('-')[1]) - 1  # 0-based
assigned_cameras = [cid for i, cid in enumerate(cam_ids) if i % NUM_ACTIVE_PROJECTS == project_index]
logger.info(f"[ASSIGN] Cameras assigned={len(assigned_cameras)} (active={NUM_ACTIVE_PROJECTS})")

# ---- ロケーション名正規化 & 重複検出 ----

def normalize_location(name: str) -> str:
    # 代表的な危険文字除去 / 連続空白縮約 / 先頭末尾スペース除去
    name = name.replace('/', '_').replace('\t', ' ').replace('\n', ' ')
    name = re.sub(r'[\\:*?"<>|]', '_', name)
    name = re.sub(r'\s+', ' ', name).strip()
    return name[:180]  # 余裕を持って制限

loc_collision = {}
for cid in assigned_cameras:
    loc_raw = camera_map.get(cid, cid)
    norm = normalize_location(loc_raw)
    loc_collision.setdefault(norm, set()).add(loc_raw)

for norm, originals in loc_collision.items():
    if len(originals) > 1:
        logger.warning(f"[LOCATION COLLISION] '{norm}' <= {sorted(originals)}")

# ---- ファイル収集 ----

def collect_files(limit: int, target_cameras):
    entries = []
    cameras_checked = 0
    files_found = 0
    for cid in target_cameras:
        cam_dir = BASE_DIR / cid
        if not cam_dir.is_dir():
            continue
        cameras_checked += 1
        cam_files = 0
        for name in os.listdir(cam_dir):
            if not name.endswith('.webp'):
                continue
            p = cam_dir / name
            try:
                mtime = p.stat().st_mtime
            except OSError:
                continue
            entries.append((p, cid, mtime))
            cam_files += 1
            files_found += 1
            if len(entries) >= limit:
                logger.debug(f"[COLLECT] reached limit {limit}, cameras_checked={cameras_checked}, files_found={files_found}")
                return entries
        if cam_files > 0:
            logger.debug(f"[COLLECT] camera {cid}: {cam_files} files")
    
    if files_found == 0 and cameras_checked > 0:
        logger.info(f"[COLLECT] no files found across {cameras_checked} cameras")
    elif files_found > 0:
        logger.debug(f"[COLLECT] total: {files_found} files from {cameras_checked} cameras")
    
    return entries

# ---- 過去データ(dataset) 処理 ----
DATE_DIR_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

def process_dataset_batch(limit:int):
    """dataset ディレクトリ内の過去データをステージングへ移動。
    対応パターン:
      1) dataset/<Location>/<YYYY-MM-DD>/*.webp  → そのまま Location/Date へ
      2) dataset/<CameraID>/*.webp              → 既存と同様 CameraID→Location, mtime から日付
    戻り値: (moved_count, remaining_boolean)
    """
    if not DATASET_DIR.exists():
        return 0, False
    moved = 0
    # まずパターン1 を優先 (深さ2 で日付フォルダ)
    for loc_dir in DATASET_DIR.iterdir():
        if moved >= limit:
            break
        if not loc_dir.is_dir():
            continue
        # パターン2候補 (CameraID) かパターン1(Location)
        # 日付フォルダが存在するかチェック
        date_subdirs = [d for d in loc_dir.iterdir() if d.is_dir() and DATE_DIR_PATTERN.match(d.name)]
        if date_subdirs:
            # パターン1
            for date_dir in sorted(date_subdirs):
                for img in list(date_dir.glob('*.webp')):
                    if moved >= limit:
                        break
                    dst_dir = STAGING_ROOT / normalize_location(loc_dir.name) / date_dir.name
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        shutil.move(str(img), str(dst_dir / img.name))
                        moved += 1
                    except Exception as e:
                        logger.error(f"[DATASET-P1] move failed {img}: {e}")
                # 空になったら削除
                try:
                    if date_dir.exists() and not any(date_dir.iterdir()):
                        date_dir.rmdir()
                except Exception:
                    pass
        else:
            # パターン2: loc_dir を CameraID とみなす
            cam_id = loc_dir.name
            loc_raw = camera_map.get(cam_id, cam_id)
            loc_norm = normalize_location(loc_raw)
            for img in list(loc_dir.glob('*.webp')):
                if moved >= limit:
                    break
                try:
                    mtime = img.stat().st_mtime
                except OSError:
                    continue
                date_str = datetime.fromtimestamp(mtime, tz=TZ).strftime('%Y-%m-%d')
                dst_dir = STAGING_ROOT / loc_norm / date_str
                dst_dir.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.move(str(img), str(dst_dir / img.name))
                    moved += 1
                except Exception as e:
                    logger.error(f"[DATASET-P2] move failed {img}: {e}")
            # 空なら削除
            try:
                if loc_dir.exists() and not any(loc_dir.iterdir()):
                    loc_dir.rmdir()
            except Exception:
                pass
    # dataset ルートが空なら削除 (完全処理終了)
    try:
        if DATASET_DIR.exists() and not any(DATASET_DIR.iterdir()):
            shutil.rmtree(DATASET_DIR)
            logger.info("[DATASET] All past data uploaded -> dataset directory removed")
            return moved, False
    except Exception as e:
        logger.warning(f"[DATASET] cleanup failed: {e}")
    # まだ残りがあるかどうか
    remaining = DATASET_DIR.exists()
    return moved, remaining

# ---- ステージング構築 ----

def build_staging(files, worker_id:int):
    """ワーカー単位のステージング構築。
    入力は構造化されたファイル (Location/YYYY-MM-DD/filename.webp) を想定。
    """
    if not files:
        return 0
    worker_root = STAGING_ROOT / f"worker_{worker_id}"
    worker_root.mkdir(parents=True, exist_ok=True)
    moved = 0
    duplicate_dropped = 0
    today_skipped = 0
    seen_keys = set()
    today_str = datetime.now(TZ).strftime('%Y-%m-%d')
    
    for src_path, cid, mtime in files:
        # cid は Location 名として扱う
        loc_norm = normalize_location(cid)
        # 親ディレクトリ名が日付
        parent_date = src_path.parent.name
        date_str = parent_date if DATE_DIR_PATTERN.match(parent_date) else datetime.fromtimestamp(mtime, tz=TZ).strftime('%Y-%m-%d')
        
        # 当日分は staging でもスキップ（削除しない）
        if date_str == today_str:
            today_skipped += 1
            continue
            
        dst_dir = worker_root / loc_norm / date_str
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / src_path.name
        key = (loc_norm, date_str, src_path.name)
        if key in seen_keys or dst_path.exists():
            try:
                src_path.unlink(missing_ok=True)
            except Exception:
                pass
            duplicate_dropped += 1
            continue
        seen_keys.add(key)
        try:
            shutil.move(str(src_path), str(dst_path))
            moved += 1
        except Exception as e:
            logger.error(f"[STAGING] move failed {src_path} -> {dst_path}: {e}")
    
    if today_skipped > 0:
        logger.info(f"[STAGING][W{worker_id}] Skipped today's images count={today_skipped}")
    if duplicate_dropped:
        logger.warning(f"[STAGING][W{worker_id}] Dropped duplicates count={duplicate_dropped}")
    
    return moved

# ---- rclone 実行 ----

def _run_cmd(cmd:list, silent_ok:bool=False):
    start = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - start
    if proc.returncode != 0 and not silent_ok:
        logger.debug(f"[CMD] rc={proc.returncode} cmd={' '.join(cmd)} stdout={proc.stdout[-400:]} stderr={proc.stderr[-400:]}")
    return proc.returncode, proc.stdout, proc.stderr, elapsed

def _remote_dir_exists(path:str) -> bool:
    # path 例: 'LocationName' または 'LocationName/2025-09-10'
    cmd = [RCLONE_BIN, 'lsf', RCLONE_REMOTE + path + '/', '--dirs-only', '--max-depth', '1']
    rc, _, _, _ = _run_cmd(cmd, silent_ok=True)
    return rc == 0

def _list_remote_files(path:str):
    """安全なリモート列挙。
    失敗時: 再試行 / フォールバック。最終的に取得不能なら None を返しアップロードをスキップして後で再挑戦。
    戻り値: set[str] | None
    """
    remote_full = RCLONE_REMOTE + path
    # サーキットブレーカー判定
    now = time.time()
    loc, date = path.split('/', 1) if '/' in path else (path, None)
    key = (loc, date)
    state = date_dir_fail_state.get(key)
    if state and state.get('next_time', 0) > now:
        logger.debug(f"[REMOTE-LIST-SKIP] cooldown active path={path}")
        return None

    def record_failure():
        st = date_dir_fail_state.setdefault(key, {'fail_count':0,'next_time':0})
        st['fail_count'] += 1
        if st['fail_count'] >= DATE_DIR_FAIL_THRESHOLD:
            st['next_time'] = now + DATE_DIR_COOLDOWN_SECONDS
            logger.warning(f"[REMOTE-LIST] circuit open path={path} fail_count={st['fail_count']} cooldown={DATE_DIR_COOLDOWN_SECONDS}s")

    def record_success():
        if key in date_dir_fail_state:
            del date_dir_fail_state[key]

    for attempt in range(REMOTE_LIST_MAX_RETRIES):
        cmd = [RCLONE_BIN, 'lsjson', remote_full]
        rc, out, err, _ = _run_cmd(cmd, silent_ok=True)
        if rc == 0:
            try:
                data = json.loads(out)
                names = {entry.get('Name') for entry in data if entry.get('IsDir') is False}
                record_success()
                return names
            except Exception as je:
                logger.debug(f"[REMOTE-LIST] json parse fail attempt={attempt+1} path={path} err={je}")
        # 失敗: バックオフ
        if attempt < REMOTE_LIST_MAX_RETRIES - 1:
            backoff = REMOTE_LIST_BACKOFF_BASE * (2 ** attempt)
            time.sleep(backoff)
    # フォールバック
    if REMOTE_LIST_FALLBACK:
        cmd_fb = [RCLONE_BIN, 'lsf', remote_full, '--files-only']
        rc, out, err, _ = _run_cmd(cmd_fb, silent_ok=True)
        if rc == 0:
            names = set(filter(None, (line.strip() for line in out.splitlines())))
            record_success()
            return names
    record_failure()
    return None

def get_remote_files_cached(path: str) -> set[str] | None:
    """TTL付きキャッシュを使ってリモートのファイル名集合を返す。失敗時は None。"""
    now = time.time()
    cached = remote_files_cache.get(path)
    if cached:
        ts, names = cached
        if now - ts < REMOTE_CACHE_TTL:
            return names
    names = _list_remote_files(path)
    if names is not None:
        remote_files_cache[path] = (now, names)
    return names

def _move_entire_dir(local_dir:Path, remote_parent:str) -> tuple[int,int]:
    # remote_parent 例: '' (root) もしくは 'LocationName'
    cmd = [RCLONE_BIN, 'move', str(local_dir), RCLONE_REMOTE + remote_parent, '--drive-use-trash=false', '-v']
    if RCLONE_EXTRA_ARGS:
        cmd.extend(RCLONE_EXTRA_ARGS.split())
    rc, out, err, elapsed = _run_cmd(cmd)
    if rc != 0:
        logger.error(f"[RCLONE] move dir FAILED rc={rc} dir={local_dir} err={err[-400:]}")
        return 0, sum(1 for _ in local_dir.rglob('*.webp'))
    # 成功時 local_dir は rclone により空 or 削除 (move は空ディレクトリ残ることあり)
    # 念のため空なら削除
    try:
        if local_dir.exists() and not any(local_dir.iterdir()):
            local_dir.rmdir()
    except Exception:
        pass
    transferred = 0
    # 成功件数はログから拾うより事前計数の方が確実
    # 事前計数
    # (呼び出し側で数えるように変更: ここでは未使用)
    return 0, 0

def _move_single_file(local_file:Path, remote_dir:str) -> bool:
    # remote_dir: 'LocationName/2025-09-10'
    if SAFE_MODE:
        # copy 後 verify で OK ならローカル削除
        cmd = [RCLONE_BIN, 'copy', str(local_file), RCLONE_REMOTE + remote_dir + '/', '--drive-use-trash=false', '-v']
    else:
        cmd = [RCLONE_BIN, 'move', str(local_file), RCLONE_REMOTE + remote_dir + '/', '--drive-use-trash=false', '-v']
    rc, out, err, _ = _run_cmd(cmd)
    if rc != 0:
        logger.error(f"[RCLONE] move file FAILED rc={rc} file={local_file} err={err[-300:]}")
        return False
    if SAFE_MODE:
        # 成功なら verify -> OK で unlink
        if _verify_remote_presence(remote_dir, {local_file.name}):
            try:
                local_file.unlink()
            except Exception as e:
                logger.warning(f"[SAFE-MODE] failed to delete local after verify {local_file}: {e}")
        else:
            logger.warning(f"[SAFE-MODE] verification failed; keeping local file {local_file}")
    return True

def _is_in_filter_window(mtime: float) -> bool:
    """指定の時間帯(05-07, 17-20)に該当するか。
    mtimeはPOSIX秒。Asia/Tokyoで判定。
    """
    dt = datetime.fromtimestamp(mtime, tz=TZ)
    h = dt.hour
    return (5 <= h < 7) or (17 <= h < 20)

def _avg_brightness_hsv(image_path: Path) -> float | None:
    """画像をHSVへ変換し、V(輝度)の平均(0-255)を返す。失敗時はNone。"""
    try:
        with Image.open(image_path) as im:
            # webp → RGB → HSV
            im = im.convert('RGB')
            hsv = im.convert('HSV')
            # Vチャネル抽出
            v_channel = hsv.split()[2]
            # 平均値
            # PillowのImageStatを使うと速いが依存追加不要で済む簡易ループは避け、tobytesで平均
            data = v_channel.tobytes()
            # 8bitなのでそのまま平均
            total = sum(data)
            return total / len(data)
    except Exception as e:
        logger.debug(f"[FILTER] brightness calc failed {image_path}: {e}")
        return None

def _filter_dim_images_in_date_dir(date_dir: Path) -> int:
    """指定時間帯対象の画像のうち、平均輝度<=閾値のものを削除。戻り値: 削除枚数。"""
    if not FILTER_DIM:
        return 0
    deleted = 0
    for p in list(date_dir.glob('*.webp')):
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        if not _is_in_filter_window(mtime):
            continue
        avg_v = _avg_brightness_hsv(p)
        if avg_v is None:
            continue
        if avg_v <= FILTER_DIM_THRESHOLD:
            try:
                p.unlink()
                deleted += 1
            except Exception as e:
                logger.debug(f"[FILTER] unlink failed {p}: {e}")
    if deleted:
        logger.info(f"[FILTER] dim images deleted count={deleted} dir={date_dir}")
    return deleted

def _create_date_archive(date_dir: Path, loc_name: str, date_name: str) -> Path | None:
    """date_dir を .tar.gz に圧縮して返す。失敗時は None。
    アーカイブ名: {loc_name}_{date_name}.tar.gz を既定とする。
    """
    try:
        archive_root = STAGING_ROOT / ".archives" / loc_name
        archive_root.mkdir(parents=True, exist_ok=True)
        # Drive上は Location/DateName.tar.gz として配置
        archive_name = f"{date_name}.tar.gz"
        archive_path = archive_root / archive_name
        # 既存があれば再作成のため削除
        if archive_path.exists():
            archive_path.unlink()
        # tar.gz 作成
        import tarfile
        with tarfile.open(archive_path, "w:gz") as tar:
            # date_dir 配下の .webp のみを格納。ファイル名のみで格納
            for p in sorted(date_dir.glob('*.webp')):
                try:
                    # アーカイブ内のファイル名は元のファイル名のみ（サブフォルダなし）
                    tar.add(p, arcname=f"{p.name}")
                except Exception as e:
                    logger.error(f"[ARCHIVE] add failed {p}: {e}")
        return archive_path
    except Exception as e:
        logger.error(f"[ARCHIVE] create failed dir={date_dir} err={e}")
        return None


def _upload_archive(archive_path: Path, loc_name: str) -> bool:
    """アーカイブファイルを Location 直下へアップロード。
    リモート検証はファイル存在で行う。
    """
    remote_parent = f"{RCLONE_REMOTE}{loc_name}/"
    # アーカイブは同名で上書き許可（部分アップの上書き用）。--ignore-existing は付けない
    cmd = [RCLONE_BIN, 'copy', str(archive_path), remote_parent, '--drive-use-trash=false', '-v']
    if RCLONE_EXTRA_ARGS:
        cmd.extend(shlex.split(RCLONE_EXTRA_ARGS))
    rc, out, err, _ = _run_cmd(cmd)
    if rc != 0:
        logger.error(f"[RCLONE][ARCHIVE] copy FAILED rc={rc} loc={loc_name} err={err[-400:]}")
        return False
    # 検証 (Location 直下のファイル列挙)
    existing = _list_remote_files(loc_name)
    if existing is None:
        logger.warning(f"[ARCHIVE] verify skip (list failed) loc={loc_name}")
        return False
    if os.path.basename(archive_path) in existing:
        return True
    logger.warning(f"[ARCHIVE] not found after upload: {archive_path.name} at loc={loc_name}")
    return False

# ---- 集約ステージング(圧縮モード用) ----

def merge_worker_staging_to_aggregate(worker_id:int) -> int:
    """各ワーカーのステージングを Location/Date 単位で共通集約ディレクトリへマージする。
    既存ファイルはスキップ。戻り値は移動枚数。
    """
    worker_root = STAGING_ROOT / f"worker_{worker_id}"
    aggregate_root = STAGING_ROOT / ".aggregate"
    if not worker_root.exists():
        return 0
    moved = 0
    for loc_dir in worker_root.iterdir():
        if not loc_dir.is_dir() or loc_dir.name.startswith('.'):
            continue
        for date_dir in loc_dir.iterdir():
            if not date_dir.is_dir():
                continue
            dst_dir = aggregate_root / loc_dir.name / date_dir.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for p in list(date_dir.glob('*.webp')):
                dst = dst_dir / p.name
                if dst.exists():
                    # 重複はスキップ（既に別ワーカーで集約済み）
                    try:
                        p.unlink()
                    except Exception:
                        pass
                    continue
                try:
                    shutil.move(str(p), str(dst))
                    moved += 1
                except Exception as e:
                    logger.error(f"[AGG-MERGE] move failed {p} -> {dst}: {e}")
            # 空掃除
            try:
                if date_dir.exists() and not any(date_dir.iterdir()):
                    date_dir.rmdir()
            except Exception:
                pass
        try:
            if loc_dir.exists() and not any(loc_dir.iterdir()):
                loc_dir.rmdir()
        except Exception:
            pass
    try:
        if worker_root.exists() and not any(worker_root.iterdir()):
            worker_root.rmdir()
    except Exception:
        pass
    if moved:
        logger.info(f"[AGG-MERGE][W{worker_id}] merged {moved} files into aggregate")
    return moved

def upload_aggregate_archives() -> int:
    """集約ディレクトリ(.aggregate)から Location/Date ごとに1回だけアーカイブを生成しアップロード。
    戻り値: アップロードした総枚数。
    """
    aggregate_root = STAGING_ROOT / ".aggregate"
    if not aggregate_root.exists():
        return 0
    total_uploaded = 0
    today_str = datetime.now(TZ).strftime('%Y-%m-%d')
    for loc_dir in sorted(aggregate_root.iterdir()):
        if not loc_dir.is_dir():
            continue
        loc_name = loc_dir.name
        for date_dir in sorted(loc_dir.iterdir(), key=lambda d: d.name):
            if not date_dir.is_dir():
                continue
            date_name = date_dir.name
            if date_name == today_str:
                logger.debug(f"[AGG-UP][SKIP TODAY] {loc_name}/{date_name}")
                continue
            # ログ: 事前件数
            pre_count = sum(1 for _ in date_dir.glob('*.webp'))
            logger.info(f"[AGG-UP] preparing {loc_name}/{date_name} files={pre_count}")
            # フィルタ適用
            deleted = _filter_dim_images_in_date_dir(date_dir)
            if deleted:
                logger.info(f"[AGG-UP] dim-filter deleted={deleted} at {loc_name}/{date_name}")
            # アーカイブ作成→アップロード
            archive = _create_date_archive(date_dir, loc_name, date_name)
            if not archive:
                logger.error(f"[AGG-UP] archive create failed {loc_name}/{date_name}")
                continue
            if _upload_archive(archive, loc_name):
                try:
                    count_files = sum(1 for _ in date_dir.glob('*.webp'))
                    shutil.rmtree(date_dir)
                    total_uploaded += count_files
                    metrics_record_uploaded(count_files)
                    logger.info(f"[AGG-UP] {loc_name}/{date_name} uploaded as {archive.name} files={count_files} (pre={pre_count}, filtered={deleted})")
                except Exception as e:
                    logger.warning(f"[AGG-UP] cleanup failed {date_dir}: {e}")
            try:
                if archive and archive.exists():
                    archive.unlink()
            except Exception:
                pass
        # loc_dir が空になれば削除
        try:
            if loc_dir.exists() and not any(loc_dir.iterdir()):
                loc_dir.rmdir()
        except Exception:
            pass
    # ルート空なら削除
    try:
        if aggregate_root.exists() and not any(aggregate_root.iterdir()):
            aggregate_root.rmdir()
    except Exception:
        pass
    return total_uploaded

def _verify_remote_presence(remote_path:str, expected:set[str]) -> bool:
    if not VERIFY_REMOTE or not expected:
        return True
    global VERIFY_ATTEMPTS, verify_attempt_avg
    start_attempts = VERIFY_ATTEMPTS
    attempts_used = 0
    for attempt in range(VERIFY_ATTEMPTS):
        existing = _list_remote_files(remote_path)
        if existing is not None and expected.issubset(existing):
            attempts_used = attempt + 1
            # 平滑化
            verify_attempt_avg = (1-verify_avg_alpha)*verify_attempt_avg + verify_avg_alpha*attempts_used
            # 適応拡張: 平均 attempts が 70% 以上 & まだ上限未到達
            if ADAPTIVE_VERIFY and verify_attempt_avg > 0.7*VERIFY_ATTEMPTS and VERIFY_ATTEMPTS < VERIFY_ATTEMPTS_MAX:
                VERIFY_ATTEMPTS = min(VERIFY_ATTEMPTS+1, VERIFY_ATTEMPTS_MAX)
                logger.info(f"[VERIFY-ADAPT] increased VERIFY_ATTEMPTS -> {VERIFY_ATTEMPTS} (avg={verify_attempt_avg:.2f})")
            return True
        time.sleep(min(VERIFY_BACKOFF_BASE * (2 ** attempt), 30))
    missing = expected - (existing or set())
    if missing:
        logger.warning(f"[VERIFY] timeout path={remote_path} missing={len(missing)}")
    attempts_used = VERIFY_ATTEMPTS
    verify_attempt_avg = (1-verify_avg_alpha)*verify_attempt_avg + verify_avg_alpha*attempts_used
    if ADAPTIVE_VERIFY and verify_attempt_avg > 0.7*VERIFY_ATTEMPTS and VERIFY_ATTEMPTS < VERIFY_ATTEMPTS_MAX:
        VERIFY_ATTEMPTS = min(VERIFY_ATTEMPTS+1, VERIFY_ATTEMPTS_MAX)
        logger.info(f"[VERIFY-ADAPT] increased VERIFY_ATTEMPTS -> {VERIFY_ATTEMPTS} (avg={verify_attempt_avg:.2f})")
    return False

def metrics_record_uploaded(count:int):
    if count <= 0:
        return
    now = time.time()
    upload_events.append((now, count))
    # 直近60秒を維持
    cutoff = now - 60
    while upload_events and upload_events[0][0] < cutoff:
        upload_events.popleft()

def metrics_last_minute() -> int:
    now = time.time()
    cutoff = now - 60
    return sum(c for t, c in upload_events if t >= cutoff)

def metrics_last_hour() -> int:
    now = time.time()
    cutoff = now - 3600
    return sum(c for t, c in upload_events if t >= cutoff)

def metrics_loop():
    logger.info("[METRICS] throughput logger start")
    next_log = time.time()
    next_hourly = time.time()
    while not stop_event.is_set():
        try:
            now = time.time()
            if now >= next_log:
                cpm = metrics_last_minute()
                logger.info(f"[THROUGHPUT] last_60s_uploaded={cpm} files/min (BATCH_MODE={'on' if BATCH_MODE else 'off'} SAFE_MODE={'on' if SAFE_MODE else 'off'} BURST={'on' if BURST_VERIFY_MODE else 'off'} COMPRESS={'on' if COMPRESS_MODE else 'off'} FILTER_DIM={'on' if FILTER_DIM else 'off'})")
                next_log = now + 60
            if now >= next_hourly:
                cph = metrics_last_hour()
                logger.info(f"[THROUGHPUT] last_3600s_uploaded={cph} files/hour")
                next_hourly = now + 300  # 5分ごとに報告
            time.sleep(1.0)
        except Exception:
            time.sleep(2.0)

def periodic_check_loop():
    """12時間おきに保留画像の有無をチェックしてログ出力する。"""
    logger.info("[CHECK] periodic pending-check loop start")
    interval_sec = 12 * 3600
    next_check = time.time() + interval_sec
    while not stop_event.is_set():
        try:
            now = time.time()
            if now >= next_check:
                pending = count_pending_local()
                logger.info(f"[CHECK] 12h periodic pending count={pending}")
                next_check = now + interval_sec
            time.sleep(5.0)
        except Exception:
            time.sleep(10.0)
def burst_register_date(date_dir: Path, remote_date_path: str):
    """date_dir 内の .webp を検証レジストリに登録。重複はスキップ。"""
    with burst_registry_lock:
        entry = burst_registry.setdefault(remote_date_path, {})
        for p in date_dir.glob('*.webp'):
            fn = p.name
            # 既登録はスキップ
            if fn in entry:
                continue
            entry[fn] = p

def burst_verifier_loop():
    logger.info("[BURST] verifier loop start")
    while not stop_event.is_set():
        try:
            time.sleep(BURST_WINDOW_SEC)
            with burst_registry_lock:
                items = list(burst_registry.items())
            if not items:
                continue
            for remote_date_path, files_map in items:
                # 新鮮な列挙で検証
                existing = _list_remote_files(remote_date_path)
                if existing is None:
                    logger.warning(f"[BURST] verify skip (list failed) path={remote_date_path}")
                    continue
                deleted = 0
                remaining = {}
                for fn, local_path in files_map.items():
                    if fn in existing:
                        try:
                            local_path.unlink()
                            deleted += 1
                        except Exception as e:
                            logger.warning(f"[BURST] delete failed {local_path}: {e}")
                            remaining[fn] = local_path
                    else:
                        # 残存は次ラウンドで再検証/再アップ対象
                        remaining[fn] = local_path
                if deleted:
                    metrics_record_uploaded(deleted)
                    logger.info(f"[BURST] verified+deleted {deleted} files at {remote_date_path}")
                # レジストリ更新
                with burst_registry_lock:
                    if remaining:
                        burst_registry[remote_date_path] = remaining
                    else:
                        burst_registry.pop(remote_date_path, None)
                # 空ディレクトリ掃除
                try:
                    # remote 側は触らない。ローカル date/loc ディレクトリのみ
                    # local_path の親が空なら削除
                    parents = set(p.parent for p in files_map.values())
                    for d in parents:
                        try:
                            if d.exists() and not any(d.iterdir()):
                                d.rmdir()
                        except Exception:
                            pass
                        loc_dir = d.parent
                        try:
                            if loc_dir.exists() and not any(loc_dir.iterdir()):
                                loc_dir.rmdir()
                        except Exception:
                            pass
                except Exception:
                    pass
        except Exception as e:
            logger.error(f"[BURST] verifier error: {e}")
            time.sleep(1.0)
        except Exception:
            time.sleep(2.0)

def hierarchical_upload_worker(worker_id:int):
    worker_root = STAGING_ROOT / f"worker_{worker_id}"
    if not worker_root.exists():
        return 0, 0
    uploaded = 0
    skipped = 0
    # 本日分は翌日以降にアップロードするためスキップする
    today_str = datetime.now(TZ).strftime('%Y-%m-%d')
    for location_dir in sorted(worker_root.iterdir()):
        if not location_dir.is_dir():
            continue
        # 内部バッチ用ディレクトリはスキップ
        if location_dir.name.startswith('.'):
            continue
        loc_name = location_dir.name
        # 圧縮モードではロック軽めでもよいが、同一 Location で同時に複数日を処理可能。
        # ただし既存のロック管理を維持。
        lock_ctx = location_locks.setdefault(loc_name, Lock()) if not BURST_VERIFY_MODE else None
        with (lock_ctx or nullcontext()):
            if not _remote_dir_exists(loc_name):
                file_count = sum(1 for _ in location_dir.rglob('*.webp'))
                dest_remote = RCLONE_REMOTE + loc_name + '/'
                if COMPRESS_MODE:
                    # 日付単位でアーカイブを作成しアップロード
                    total_uploaded = 0
                    # 日付が古い順に処理し、本日分はスキップ
                    for date_dir in sorted(location_dir.iterdir(), key=lambda d: d.name):
                        if not date_dir.is_dir():
                            continue
                        date_name = date_dir.name
                        if date_name == today_str:
                            # 本日分は翌日以降にアップロードする
                            logger.debug(f"[SKIP][TODAY] skip {loc_name}/{date_name} (today)")
                            continue
                        _filter_dim_images_in_date_dir(date_dir)
                        archive = _create_date_archive(date_dir, loc_name, date_name)
                        if not archive:
                            logger.error(f"[ARCHIVE] skip due to create failure {loc_name}/{date_name}")
                            continue
                        if _upload_archive(archive, loc_name):
                            try:
                                count_files = sum(1 for _ in date_dir.glob('*.webp'))
                                shutil.rmtree(date_dir)
                                total_uploaded += count_files
                                metrics_record_uploaded(count_files)
                                logger.info(f"[UPLOAD][ARCHIVE][W{worker_id}] {loc_name}/{date_name} uploaded as {archive.name} files={count_files}")
                            except Exception as e:
                                logger.warning(f"[ARCHIVE] cleanup failed {date_dir}: {e}")
                        try:
                            if archive and archive.exists():
                                archive.unlink()
                        except Exception:
                            pass
                    uploaded += total_uploaded
                    continue
                if BURST_VERIFY_MODE:
                    # 位置配下の日付単位でコピーし、検証は後段で実施
                    for date_dir in sorted(location_dir.iterdir()):
                        if not date_dir.is_dir():
                            continue
                        date_name = date_dir.name
                        remote_date_path = f"{loc_name}/{date_name}"
                        cmd = [RCLONE_BIN, 'copy', str(date_dir), f"{RCLONE_REMOTE}{remote_date_path}/", '--drive-use-trash=false', '-v', '--ignore-existing']
                        if RCLONE_EXTRA_ARGS:
                            cmd.extend(shlex.split(RCLONE_EXTRA_ARGS))
                        rc, out, err, _ = _run_cmd(cmd)
                        if rc != 0:
                            logger.error(f"[RCLONE][BURST] copy date FAILED rc={rc} path={remote_date_path} err={err[-400:]}")
                        burst_register_date(date_dir, remote_date_path)
                    logger.info(f"[UPLOAD][BURST][W{worker_id}] Location copied (deferred verify) ({loc_name}) files~{file_count}")
                else:
                    # 既存のSAFE/MOVE動作
                    if SAFE_MODE:
                        cmd = [RCLONE_BIN, 'copy', str(location_dir), dest_remote, '--drive-use-trash=false', '-v']
                    else:
                        cmd = [RCLONE_BIN, 'move', str(location_dir), dest_remote, '--drive-use-trash=false', '-v']
                    if RCLONE_EXTRA_ARGS:
                        cmd.extend(shlex.split(RCLONE_EXTRA_ARGS))
                    rc, out, err, _ = _run_cmd(cmd)
                    if rc != 0:
                        logger.error(f"[RCLONE] {'copy' if SAFE_MODE else 'move'} location FAILED rc={rc} location={loc_name} err={err[-400:]}")
                    else:
                        if SAFE_MODE:
                            # 日付ごと検証→成功で削除
                            all_ok = True
                            for date_dir in location_dir.iterdir():
                                if not date_dir.is_dir():
                                    continue
                                date_name = date_dir.name
                                expected = {p.name for p in date_dir.glob('*.webp')}
                                if not _verify_remote_presence(f"{loc_name}/{date_name}", expected):
                                    all_ok = False
                            if all_ok:
                                try:
                                    shutil.rmtree(location_dir)
                                    uploaded += file_count
                                    metrics_record_uploaded(file_count)
                                    logger.info(f"[UPLOAD][SAFE][W{worker_id}] Location copied+verified ({loc_name}) files={file_count}")
                                except Exception as e:
                                    logger.warning(f"[SAFE-MODE] rmtree failed {location_dir}: {e}")
                            else:
                                logger.warning(f"[SAFE-MODE] verification not complete; keeping local {loc_name}")
                        else:
                            uploaded += file_count
                            metrics_record_uploaded(file_count)
                            logger.info(f"[UPLOAD][W{worker_id}] Location new -> moved all ({loc_name}) files={file_count}")
                    continue
            # 日付が古い順に処理し、本日分はスキップ
            for date_dir in sorted(location_dir.iterdir(), key=lambda d: d.name):
                if not date_dir.is_dir():
                    continue
                # 内部バッチ用ディレクトリはスキップ
                if date_dir.name.startswith('.'):
                    continue
                date_name = date_dir.name
                if date_name == today_str:
                    logger.debug(f"[SKIP][TODAY] skip {loc_name}/{date_name} (today)")
                    continue
                remote_date_path = f"{loc_name}/{date_name}"
                if COMPRESS_MODE:
                    # 日付フォルダを .tar.gz で Location 直下へアップロード
                    _filter_dim_images_in_date_dir(date_dir)
                    archive = _create_date_archive(date_dir, loc_name, date_name)
                    if not archive:
                        logger.error(f"[ARCHIVE] skip due to create failure {loc_name}/{date_name}")
                        continue
                    if _upload_archive(archive, loc_name):
                        try:
                            count_files = sum(1 for _ in date_dir.glob('*.webp'))
                            shutil.rmtree(date_dir)
                            uploaded += count_files
                            metrics_record_uploaded(count_files)
                            logger.info(f"[UPLOAD][ARCHIVE][W{worker_id}] {loc_name}/{date_name} uploaded as {archive.name} files={count_files}")
                        except Exception as e:
                            logger.warning(f"[ARCHIVE] cleanup failed {date_dir}: {e}")
                    try:
                        if archive and archive.exists():
                            archive.unlink()
                    except Exception:
                        pass
                    continue
                if BURST_VERIFY_MODE:
                    # 事前列挙なしでコピー、あとで検証
                    cmd = [RCLONE_BIN, 'copy', str(date_dir), f"{RCLONE_REMOTE}{remote_date_path}/", '--drive-use-trash=false', '-v', '--ignore-existing']
                    if RCLONE_EXTRA_ARGS:
                        cmd.extend(shlex.split(RCLONE_EXTRA_ARGS))
                    rc, out, err, _ = _run_cmd(cmd)
                    if rc != 0:
                        logger.error(f"[RCLONE][BURST] copy date FAILED rc={rc} path={remote_date_path} err={err[-400:]}")
                    burst_register_date(date_dir, remote_date_path)
                    # 即時アップロード計上はせず、検証成功時に計上
                    continue
                # 以下は従来ロジック
                if not _remote_dir_exists(remote_date_path):
                    file_count = sum(1 for _ in date_dir.rglob('*.webp'))
                    expected = {p.name for p in date_dir.glob('*.webp')}
                    dest_remote = f"{RCLONE_REMOTE}{loc_name}/{date_name}/"
                    if SAFE_MODE:
                        cmd = [RCLONE_BIN, 'copy', str(date_dir), dest_remote, '--drive-use-trash=false', '-v']
                    else:
                        cmd = [RCLONE_BIN, 'move', str(date_dir), dest_remote, '--drive-use-trash=false', '-v']
                    if RCLONE_EXTRA_ARGS:
                        cmd.extend(shlex.split(RCLONE_EXTRA_ARGS))
                    rc, out, err, _ = _run_cmd(cmd)
                    if rc != 0:
                        logger.error(f"[RCLONE] {'copy' if SAFE_MODE else 'move'} date FAILED rc={rc} path={remote_date_path} err={err[-400:]}")
                    else:
                        if SAFE_MODE:
                            if _verify_remote_presence(remote_date_path, expected):
                                try:
                                    shutil.rmtree(date_dir)
                                    uploaded += file_count
                                    metrics_record_uploaded(file_count)
                                    logger.info(f"[UPLOAD][SAFE][W{worker_id}] Date copied+verified ({remote_date_path}) files={file_count}")
                                except Exception as e:
                                    logger.warning(f"[SAFE-MODE] rmtree date failed {date_dir}: {e}")
                            else:
                                logger.warning(f"[SAFE-MODE] date verification incomplete keep local {remote_date_path}")
                        else:
                            uploaded += file_count
                            metrics_record_uploaded(file_count)
                            logger.info(f"[UPLOAD][W{worker_id}] Date new -> moved all ({remote_date_path}) files={file_count}")
                            _verify_remote_presence(remote_date_path, expected)
                    continue
                existing = get_remote_files_cached(remote_date_path)
                if existing is None:
                    logger.warning(f"[REMOTE-LIST-FAIL][W{worker_id}] skip path={remote_date_path}")
                    continue
                if existing:
                    logger.debug(f"[REMOTE][W{worker_id}] existing {remote_date_path} = {len(existing)}")
                local_files = sorted(date_dir.glob('*.webp'))
                new_files = [p for p in local_files if p.name not in existing]
                dup_files = [p for p in local_files if p.name in existing]
                # 重複は削除
                for file_path in dup_files:
                    try:
                        file_path.unlink()
                        skipped += 1
                    except Exception as e:
                        logger.error(f"[SKIP-DEL] fail unlink {file_path}: {e}")
                if not new_files:
                    pass
                else:
                    if not BATCH_MODE:
                        # 旧スタイル: ファイル単位
                        for p in new_files:
                            if _move_single_file(p, remote_date_path):
                                metrics_record_uploaded(1)
                                if not SAFE_MODE:
                                    uploaded += 1
                                    _verify_remote_presence(remote_date_path, {p.name})
                                else:
                                    uploaded += 1
                    else:
                        # バッチ一括
                        batch_root = worker_root / ".batch_tmp" / loc_name / date_name
                        try:
                            batch_root.mkdir(parents=True, exist_ok=True)
                        except Exception:
                            pass
                        count = 0
                        for p in new_files:
                            try:
                                shutil.move(str(p), str(batch_root / p.name))
                                count += 1
                            except Exception as e:
                                logger.error(f"[BATCH-STAGING] move failed {p} -> {batch_root/p.name}: {e}")
                        if count > 0:
                            dest_remote = f"{RCLONE_REMOTE}{loc_name}/{date_name}/"
                            if SAFE_MODE:
                                cmd = [RCLONE_BIN, 'copy', str(batch_root), dest_remote, '--drive-use-trash=false', '-v']
                            else:
                                cmd = [RCLONE_BIN, 'move', str(batch_root), dest_remote, '--drive-use-trash=false', '-v']
                            cmd.append('--ignore-existing')
                            if RCLONE_EXTRA_ARGS:
                                cmd.extend(shlex.split(RCLONE_EXTRA_ARGS))
                            rc, out, err, _ = _run_cmd(cmd)
                            if rc != 0:
                                logger.error(f"[RCLONE] batch {'copy' if SAFE_MODE else 'move'} FAILED rc={rc} path={remote_date_path} err={err[-400:]}")
                            else:
                                expected_names = {p.name for p in new_files}
                                ok = True
                                if SAFE_MODE:
                                    ok = _verify_remote_presence(remote_date_path, expected_names)
                                else:
                                    _verify_remote_presence(remote_date_path, expected_names)
                                if ok:
                                    uploaded += count
                                    metrics_record_uploaded(count)
                                # キャッシュ更新
                                cached = remote_files_cache.get(remote_date_path)
                                if cached:
                                    ts, names = cached
                                    names = set(names)
                                    names.update(expected_names)
                                    remote_files_cache[remote_date_path] = (time.time(), names)
                            try:
                                if batch_root.exists():
                                    shutil.rmtree(batch_root)
                            except Exception:
                                pass
                try:
                    if date_dir.exists() and not any(date_dir.iterdir()):
                        date_dir.rmdir()
                except Exception:
                    pass
            try:
                if location_dir.exists() and not any(location_dir.iterdir()):
                    location_dir.rmdir()
                    # ロッククリーンアップ (非ブロッキング取得で他が未使用を確認)
                    if not BURST_VERIFY_MODE:
                        lk = location_locks.get(loc_name)
                        if lk and lk.acquire(blocking=False):
                            try:
                                location_locks.pop(loc_name, None)
                            finally:
                                lk.release()
            except Exception:
                pass
    try:
        if worker_root.exists() and not any(worker_root.iterdir()):
            worker_root.rmdir()
    except Exception:
        pass
    return uploaded, skipped

# 旧一括 move 方式 (HIERARCHICAL_MODE=False 用のフォールバック)
def run_rclone_move():
    if not STAGING_ROOT.exists():
        return 0, 0
    total_files = sum(1 for _ in STAGING_ROOT.rglob('*.webp'))
    if total_files == 0:
        return 0, 0
    cmd = [RCLONE_BIN, 'move', str(STAGING_ROOT), RCLONE_REMOTE,
           '--transfers', str(RCLONE_TRANSFERS), '--checkers', str(RCLONE_CHECKERS),
           '--delete-empty-src-dirs', '--drive-use-trash=false', '-v']
    if RCLONE_EXTRA_ARGS:
        cmd.extend(shlex.split(RCLONE_EXTRA_ARGS))
    logger.info(f"[RCLONE] Executing: {' '.join(cmd)} (files={total_files})")
    start = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - start
        if proc.returncode != 0:
            logger.error(f"[RCLONE] FAILED rc={proc.returncode} elapsed={elapsed:.2f}s\nSTDERR:\n{proc.stderr[-800:]}\nSTDOUT:\n{proc.stdout[-800:]}")
            return 0, total_files
        logger.info(f"[RCLONE] Success elapsed={elapsed:.2f}s")
        return total_files, 0
    except Exception as e:
        logger.error(f"[RCLONE] Exception: {e}")
        return 0, total_files

# ---- ペンディング数 ----

def count_pending_local():
    total = 0
    # 構造化ディレクトリを走査: Location/Date/*.webp
    if BASE_DIR.exists():
        for loc_dir in BASE_DIR.iterdir():
            if not loc_dir.is_dir():
                continue
            for date_dir in loc_dir.iterdir():
                if not date_dir.is_dir():
                    continue
                try:
                    total += len([n for n in os.listdir(date_dir) if n.endswith('.webp')])
                except Exception:
                    pass
    # staging 内のまだ転送されていない分も加える
    if STAGING_ROOT.exists():
        total += sum(1 for _ in STAGING_ROOT.rglob('*.webp'))
    # dataset 内残 (過去データ) もカウント
    if DATASET_DIR.exists():
        try:
            total += sum(1 for _ in DATASET_DIR.rglob('*.webp'))
        except Exception:
            pass
    return total

# ---- メインループ ----

def _partition(lst, n):
    return [lst[i::n] for i in range(n)] if n > 0 else [lst]

def worker_loop(worker_id:int, camera_subset:list[str]):
    logger.info(f"[WORKER {worker_id}] start cameras={len(camera_subset)}")
    backoff_steps = 0
    while not stop_event.is_set():
        try:
            files = collect_files(MAX_FILES_PER_BATCH, camera_subset)
            did_work = False
            if files:
                staged = build_staging(files, worker_id)
                did_work = staged > 0
                if HIERARCHICAL_MODE and staged:
                    up, skip = hierarchical_upload_worker(worker_id)
                    pending = count_pending_local()
                    try:
                        upload_status.update_stats(up, pending)
                    except Exception as e:
                        logger.error(f"[STATUS] update failed: {e}")
                    logger.info(f"[WORKER {worker_id}] uploaded={up} skipped_dup={skip} pending={pending}")
            # dataset は worker0 のみ処理
            if worker_id == 0 and DATASET_DIR.exists():
                ds_moved, more = process_dataset_batch(MAX_FILES_PER_BATCH)
                if ds_moved:
                    did_work = True
                    logger.info(f"[WORKER 0][DATASET] moved={ds_moved} remaining={more}")
            # ロック辞書定期クリーン (worker0 のみ)
            if worker_id == 0:
                global last_lock_clean_time
                now = time.time()
                if now - last_lock_clean_time > LOCK_CLEAN_INTERVAL:
                    removed = 0
                    for loc_name, lk in list(location_locks.items()):
                        # staging/worker_* に loc_name が存在しなければ削除候補
                        in_staging = False
                        for wdir in STAGING_ROOT.glob('worker_*'):
                            if (wdir / loc_name).exists():
                                in_staging = True
                                break
                        if in_staging:
                            continue
                        if lk.acquire(blocking=False):
                            try:
                                location_locks.pop(loc_name, None)
                                removed += 1
                            finally:
                                lk.release()
                    if removed:
                        logger.debug(f"[LOCK-CLEAN] removed={removed} total_after={len(location_locks)}")
                    last_lock_clean_time = now
            # Adaptive polling/backoff instead of fixed sleep
            if did_work:
                backoff_steps = 0
                sleep_sec = POLL_BASE
            else:
                backoff_steps = min(backoff_steps + 1, 60)
                sleep_sec = min(POLL_BASE * (POLL_FACTOR ** backoff_steps), POLL_MAX)
            # jitter
            jitter = 1.0 + random.uniform(-POLL_JITTER, POLL_JITTER)
            sleep_sec = max(0.01, sleep_sec * jitter)
            time.sleep(sleep_sec)
        except Exception as e:
            logger.error(f"[WORKER {worker_id}] loop error: {e}", exc_info=True)
            time.sleep(5)
    logger.info(f"[WORKER {worker_id}] stop")

def collect_all_pending_files():
    """structure_images配下の全ファイルを一括収集（当日分除外）。
    構造: BASE_DIR/Location/YYYY-MM-DD/*.webp
    戻り値: (path, pseudo_cid=Location, mtime)
    """
    today_str = datetime.now(TZ).strftime('%Y-%m-%d')
    all_files = []
    loc_scanned = 0
    files_found = 0
    today_skipped = 0

    logger.info("[COLLECT] Starting full structured scan...")

    if not BASE_DIR.exists():
        return []

    for loc_dir in BASE_DIR.iterdir():
        if not loc_dir.is_dir():
            continue
        loc_scanned += 1
        loc_files = 0
        for date_dir in loc_dir.iterdir():
            if not date_dir.is_dir() or not DATE_DIR_PATTERN.match(date_dir.name):
                continue
            date_name = date_dir.name
            if date_name == today_str:
                today_skipped += 1
                continue
            for img_path in date_dir.iterdir():
                if not img_path.is_file() or not img_path.name.endswith('.webp'):
                    continue
                try:
                    mtime = img_path.stat().st_mtime
                    all_files.append((img_path, loc_dir.name, mtime))
                    loc_files += 1
                    files_found += 1
                except Exception as e:
                    logger.error(f"[COLLECT] Error processing {img_path}: {e}")
        if loc_files > 0:
            logger.debug(f"[COLLECT] Location {loc_dir.name}: {loc_files} files")

    logger.info(f"[COLLECT] Scan complete: locations={loc_scanned}, files={files_found}, today_skipped={today_skipped}")
    return all_files

def batch_upload_worker(files, worker_id):
    """バッチ処理用ワーカー（サブバッチで逐次アップロード）"""
    if not files:
        return
    total = len(files)
    logger.info(f"[WORKER {worker_id}] Processing {total} files (sub-batch={SUB_BATCH_SIZE})")
    processed = 0
    for start in range(0, total, SUB_BATCH_SIZE):
        end = min(start + SUB_BATCH_SIZE, total)
        sub = files[start:end]
        # ステージング構築
        moved = build_staging(sub, worker_id)
        if moved == 0:
            logger.info(f"[WORKER {worker_id}] Sub-batch {start}-{end}: no files moved")
            continue
        if COMPRESS_MODE:
            # 圧縮モードではワーカーはステージングのみ行い、アップロードは集約工程で一括実行
            logger.info(f"[WORKER {worker_id}] Sub-batch {start}-{end}: moved {moved} (defer archive/upload)")
        else:
            logger.info(f"[WORKER {worker_id}] Sub-batch {start}-{end}: moved {moved} -> uploading")
            # アップロード実行（階層モードのみ対応）
            up, skip = hierarchical_upload_worker(worker_id)
            try:
                pending = count_pending_local()
                upload_status.update_stats(up, pending)
            except Exception:
                pass
            logger.info(f"[WORKER {worker_id}] Sub-batch {start}-{end}: uploaded={up} skipped_dup={skip}")
        processed = end
        # 小休止で他ワーカーに譲る
        time.sleep(0.5)
    logger.info(f"[WORKER {worker_id}] Batch processing complete (processed={processed}/{total})")

def main():
    """メイン処理：バッチ処理でimagesを完全消化"""
    logger.info("=== PROJECT1 BATCH PROCESS START ===")
    logger.info(f"HIERARCHICAL={HIERARCHICAL_MODE}, COMPRESS={COMPRESS_MODE}, FILTER_DIM={FILTER_DIM}, SAFE={SAFE_MODE}")
    
    upload_status.set_running(True)
    
    try:
        # Start metrics logger thread
        mt = Thread(target=metrics_loop, daemon=True)
        mt.start()
        # Start periodic 12h check thread  
        ct = Thread(target=periodic_check_loop, daemon=True)
        ct.start()
        
        batch_count = 0
        while True:
            batch_count += 1
            logger.info(f"[MAIN] === BATCH {batch_count} START ===")
            
            # imagesフォルダを一括スキャン（当日分除外）
            try:
                all_files = collect_all_pending_files()
                if not all_files:
                    logger.info(f"[MAIN] BATCH {batch_count}: No files found, waiting for new images...")
                    time.sleep(30)  # 30秒待機
                    continue
                
                logger.info(f"[MAIN] BATCH {batch_count}: Starting processing of {len(all_files)} files")
                
                # ワーカー用にファイル分割
                chunks = [[] for _ in range(WORKER_COUNT)]
                for i, file_info in enumerate(all_files):
                    chunks[i % WORKER_COUNT].append(file_info)
                
                # ワーカー起動して完全処理
                threads = []
                for worker_id in range(WORKER_COUNT):
                    if chunks[worker_id]:
                        t = Thread(
                            target=batch_upload_worker,
                            args=(chunks[worker_id], worker_id)
                        )
                        threads.append(t)
                        t.start()
                
                # 全ワーカー完了待ち
                for t in threads:
                    t.join()
                
                logger.info(f"[MAIN] BATCH {batch_count}: All workers completed, starting next scan...")

                # 圧縮モードでは、ここでワーカーのステージング内容を集約→アーカイブ一括アップロード
                if COMPRESS_MODE:
                    merged = 0
                    # worker_* ディレクトリを発見して順にマージ
                    for wdir in sorted(STAGING_ROOT.glob('worker_*')):
                        try:
                            wid = int(str(wdir.name).split('_')[-1])
                        except Exception:
                            continue
                        merged += merge_worker_staging_to_aggregate(wid)
                    if merged:
                        logger.info(f"[MAIN][AGG] merged {merged} files from workers into aggregate")
                    uploaded_from_agg = upload_aggregate_archives()
                    logger.info(f"[MAIN][AGG] uploaded_from_aggregate={uploaded_from_agg}")
                
                # 少し休憩してから次のバッチ
                time.sleep(5)
                
            except KeyboardInterrupt:
                logger.info("[MAIN] Interrupted by user")
                break
            except Exception as e:
                logger.error(f"[MAIN] Error in batch {batch_count}: {e}")
                time.sleep(10)
                
    except Exception as e:
        logger.error(f"[MAIN] Critical error: {e}")
    finally:
        upload_status.set_running(False)
    
    logger.info("=== PROJECT1 BATCH PROCESS END ===")


if __name__ == '__main__':
    main()

import os
import time
import sqlite3
import zoneinfo
import csv
import re
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from requests.exceptions import RequestException

# —————————————————————————————————————————
# ① HTTP セッション＋Retry 設定
session = requests.Session()
retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[500, 502, 503, 504],
    allowed_methods=["GET"]
)
adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("https://", adapter)
session.mount("http://", adapter)

# —————————————————————————————————————————
# ② カメラIDとLocationの読み込み（CSV から）
CSV_FILE = 'livecam_points.csv'
emoji_pattern = re.compile(r'[\U00010000-\U0010ffff]', flags=re.UNICODE)

camera_map = {}
# CSVファイルが存在する場合のみ読み込む
if os.path.exists(CSV_FILE):
    with open(CSV_FILE, encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cam = row['CameraID']
            loc = row['Location']
            clean_loc = emoji_pattern.sub('', loc)
            camera_map[cam] = clean_loc

CAM_IDS = list(camera_map.keys())

# —————————————————————————————————————————
# ③ 設定
WIDTH       = 640
# 保存先を構造化: structure_images/Location/YYYY-MM-DD/timestamp.webp
STRUCT_BASE = "structure_images"
DB_PATH     = "timestamps.db"
TZ          = zoneinfo.ZoneInfo("Asia/Tokyo")
MAX_WORKERS = 50

# SQLite 初期化
conn = sqlite3.connect(DB_PATH)
conn.execute("""
CREATE TABLE IF NOT EXISTS seen (
    cam_id TEXT,
    ts     TEXT,
    PRIMARY KEY(cam_id, ts)
)
""")
conn.commit()
conn.close()

# ベースフォルダ作成（必要なときにLocation/Date配下を作る）
os.makedirs(STRUCT_BASE, exist_ok=True)

# —————————————————————————————————————————
# ④ ダウンロード関数 (修正済み)
def download_task(args):
    """
    画像ダウンロードタスク。
    指定された時刻で見つからない場合、1分後、1分前の順でリトライする。
    """
    cam_id, original_ts = args
    original_ts_str = original_ts.strftime("%Y%m%d%H%M%S")

    # 試行するタイムスタンプのリストを作成 (元時刻 -> 1分後 -> 1分前)
    timestamps_to_try = [
        original_ts,
        original_ts + timedelta(minutes=1),
        original_ts - timedelta(minutes=1)
    ]

    for ts_attempt in timestamps_to_try:
        ts_str = ts_attempt.strftime("%Y%m%d%H%M%S")
        url = f"https://gvs.weathernews.jp/livecam/{cam_id}/{WIDTH}/{ts_str}.webp"
        
        try:
            resp = session.get(url, headers={"Cache-Control": "no-cache"}, timeout=10)
            if resp.status_code == 200:
                # 成功: 画像を保存（構造化: Location/YYYY-MM-DD/ファイル名）
                loc_raw = camera_map.get(cam_id, cam_id)
                loc = emoji_pattern.sub('', loc_raw).strip()
                date_dir = original_ts.strftime("%Y-%m-%d")
                save_dir = os.path.join(STRUCT_BASE, loc, date_dir)
                os.makedirs(save_dir, exist_ok=True)
                # ファイル名は元のタイムスタンプで保存
                save_path = os.path.join(save_dir, f"{original_ts_str}.webp")
                
                with open(save_path, "wb") as f:
                    f.write(resp.content)
                    
                # DBにも元のタイムスタンプを記録
                with sqlite3.connect(DB_PATH) as con:
                    con.execute(
                        "INSERT OR IGNORE INTO seen(cam_id, ts) VALUES(?,?)",
                        (cam_id, original_ts_str)
                    )
                # どのタイムスタンプで成功したかログに出力
                if ts_attempt == original_ts:
                    print(f"[DOWNLOAD] {cam_id} {original_ts_str}")
                else:
                    print(f"[DOWNLOAD] {cam_id} {original_ts_str} (found at {ts_str})")
                return # 成功したので関数を抜ける

            else:
                # HTTPエラー: 次のタイムスタンプを試行
                print(f"[RETRY] {cam_id} {ts_str} HTTP {resp.status_code}. Trying next timestamp...")
        
        except RequestException as e:
            # 通信エラー: 次のタイムスタンプを試行
            print(f"[RETRY] {cam_id} {ts_str} {e}. Trying next timestamp...")

    # すべての試行が失敗した場合
    print(f"[DOWNLOAD FAIL] {cam_id} {original_ts_str} - All attempts failed.")


# —————————————————————————————————————————
# ⑤ メインループ（画像取得のみ）
def main():
    """メインループ - 画像取得専用"""
    if not CAM_IDS:
        print(f"[ERROR] Camera IDs not found. Please check '{CSV_FILE}'.")
        return

    print("[CAPTURE] Starting image capture service (5:00-20:00)")
    
    while True:
        now = datetime.now(TZ)
        hour = now.hour
        
        # 5時〜20時の間のみ画像取得
        if 5 <= hour < 20:
            now_min = now.replace(second=0, microsecond=0) - timedelta(minutes=1)
            print(f"[LOOP] now={now.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # 1分境界の計算
            boundary = now_min
            print(f"[BOUNDARY] {boundary.strftime('%H:%M')}")
            
            # 毎分ダウンロード実行
            if True:
                print("[ACTION] Starting download tasks")
                
                # 過去1時間分の未取得画像をチェック
                start = boundary - timedelta(hours=1)
                start = max(start, boundary.replace(hour=5, minute=0, second=0, microsecond=0))
                
                # 既に処理済みのタイムスタンプを取得
                with sqlite3.connect(DB_PATH) as con:
                    # cam_idとtsのタプルのセットを作成
                    seen_records = con.execute("SELECT cam_id, ts FROM seen").fetchall()
                    seen = set((rec[0], rec[1]) for rec in seen_records)

                # 未処理のタスクを収集
                tasks = []
                cur = start
                while cur <= boundary:
                    ts_s = cur.strftime("%Y%m%d%H%M%S")
                    for cam in CAM_IDS:
                        if (cam, ts_s) not in seen:
                            tasks.append((cam, cur))
                    cur += timedelta(minutes=1)
                
                print(f"[TASKS] {len(tasks)} download tasks")
                if tasks:
                    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as exe:
                        exe.map(download_task, tasks)
                else:
                    print("[INFO] No missing images to download")
            else:
                print(f"[WAIT] Waiting for next minute boundary")
        else:
            print(f"[SLEEP] Outside capture hours (5-20). Current: {hour:02d}:00")
        
        # 次分00秒まで待機
        # nowを再取得して正確な待機時間を計算
        current_second = datetime.now(TZ).second
        sleep_sec = 60 - current_second
        print(f"[SLEEP] {sleep_sec} seconds until next minute")
        time.sleep(sleep_sec)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n[STOP] Image capture service stopped by user")
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        print("Restarting in 60 seconds...")
        time.sleep(60)
        # 再起動処理などをここに追加可能

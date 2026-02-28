import json
import os
import time
import platform
from datetime import datetime, timedelta
import zoneinfo
from contextlib import contextmanager

# fcntlはUnix系OSでのみ利用可能
if platform.system() != 'Windows':
    try:
        import fcntl
        HAS_FCNTL = True
    except ImportError:
        HAS_FCNTL = False
else:
    HAS_FCNTL = False

TZ = zoneinfo.ZoneInfo("Asia/Tokyo")

# 状態ファイルのパス
CONFIG_FILE = "config.json" # ★ 追加
MONITOR_STATUS_FILE = "status_monitor.json"
SYSTEM_LOG_FILE = "system.log"

@contextmanager
def file_lock(file_path):
    """ファイルロックのコンテキストマネージャー（クロスプラットフォーム対応）"""
    if HAS_FCNTL:
        lock_file = file_path + ".lock"
        try:
            with open(lock_file, 'w') as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                yield
        finally:
            try:
                os.remove(lock_file)
            except FileNotFoundError:
                pass
    else:
        lock_file = file_path + ".lock"
        max_wait = 30
        wait_interval = 0.1
        waited = 0
        
        while os.path.exists(lock_file) and waited < max_wait:
            time.sleep(wait_interval)
            waited += wait_interval
        
        try:
            with open(lock_file, 'w') as f:
                f.write(str(os.getpid()))
            yield
        finally:
            try:
                os.remove(lock_file)
            except FileNotFoundError:
                pass

def read_status_file(file_path, default=None):
    """状態ファイルを安全に読み込む"""
    if default is None:
        default = {}
    
    try:
        if not os.path.exists(file_path):
            return default
            
        with file_lock(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
    except Exception as e:
        print(f"[STATUS READ ERROR] {file_path}: {e}")
        return default

def write_status_file(file_path, data):
    """状態ファイルを安全に書き込む"""
    try:
        with file_lock(file_path):
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"[STATUS WRITE ERROR] {file_path}: {e}")
        return False

def log_system_event(event_type, message, process_name):
    """システムログに記録"""
    try:
        timestamp = datetime.now(TZ).isoformat()
        log_entry = {
            'timestamp': timestamp,
            'process': process_name,
            'event_type': event_type,
            'message': message
        }
        
        with file_lock(SYSTEM_LOG_FILE):
            with open(SYSTEM_LOG_FILE, 'a', encoding='utf-8') as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
    except Exception as e:
        print(f"[LOG ERROR] {e}")

# —————————————————————————————————————————
# アップロード状態管理
# —————————————————————————————————————————
class UploadStatusManager:
    def __init__(self, project_name):
        self.project_name = project_name
        self.status_file = f"status_upload_{project_name.lower().replace('-', '_')}.json"
    
    def get_status(self):
        """アップロード状態を取得"""
        default = {
            'project_name': self.project_name,
            'is_running': False,
            'can_upload': True,
            'last_update': None,
            'uploaded_today': 0,
            'pending_files': 0,
            'last_error': None,
            'last_success': None
        }
        return read_status_file(self.status_file, default)
    
    def set_running(self, is_running):
        """実行状態を設定"""
        status = self.get_status()
        status['is_running'] = is_running
        status['last_update'] = datetime.now(TZ).isoformat()
        write_status_file(self.status_file, status)
        
        # log_system_eventは廃止せず、高レベルなイベントログとして維持
        if is_running:
            log_system_event('process_start', f'{self.project_name} プロセス開始', self.project_name)
        else:
            log_system_event('process_stop', f'{self.project_name} プロセス停止', self.project_name)
    
    def set_can_upload(self, can_upload):
        """アップロード許可状態を設定"""
        status = self.get_status()
        status['can_upload'] = can_upload
        status['last_update'] = datetime.now(TZ).isoformat()
        write_status_file(self.status_file, status)
    
    def update_stats(self, uploaded_count, pending_files):
        """統計情報を更新"""
        status = self.get_status()
        status['uploaded_today'] += uploaded_count
        status['pending_files'] = pending_files
        status['last_update'] = datetime.now(TZ).isoformat()
        if uploaded_count > 0:
            status['last_success'] = datetime.now(TZ).isoformat()
        write_status_file(self.status_file, status)
    
    def report_error(self, error_message):
        """エラーを報告"""
        status = self.get_status()
        status['last_error'] = {
            'message': error_message,
            'timestamp': datetime.now(TZ).isoformat()
        }
        status['last_update'] = datetime.now(TZ).isoformat()
        write_status_file(self.status_file, status)
        
        log_system_event('error', error_message, self.project_name)
    
    def can_upload_now(self):
        """現在アップロード可能かチェック"""
        status = self.get_status()
        return status.get('can_upload', True)

# —————————————————————————————————————————
# 監視状態管理
# —————————————————————————————————————————
class MonitorStatusManager:
    def __init__(self):
        self.status_file = MONITOR_STATUS_FILE
    
    def get_status(self):
        """監視状態を取得"""
        default = {
            'last_check': None,
            'alerts_sent_today': 0,
            'last_daily_report': None,
            'system_healthy': True
        }
        return read_status_file(self.status_file, default)
    
    def update_check(self):
        """チェック時刻を更新"""
        status = self.get_status()
        status['last_check'] = datetime.now(TZ).isoformat()
        write_status_file(self.status_file, status)
    
    def record_alert_sent(self):
        """アラート送信を記録"""
        status = self.get_status()
        status['alerts_sent_today'] += 1
        status['last_check'] = datetime.now(TZ).isoformat()
        write_status_file(self.status_file, status)
    
    def record_daily_report_sent(self):
        """日報送信を記録"""
        status = self.get_status()
        status['last_daily_report'] = datetime.now(TZ).isoformat()
        status['last_check'] = datetime.now(TZ).isoformat()
        write_status_file(self.status_file, status)
    
    def should_send_daily_report(self, report_hour=12):
        """日報を送信すべきかチェック"""
        now = datetime.now(TZ)
        status = self.get_status()
        
        last_report = status.get('last_daily_report')
        if last_report:
            last_report_date = datetime.fromisoformat(last_report).date()
            if last_report_date == now.date():
                return False
        
        report_time = now.replace(hour=report_hour, minute=0, second=0, microsecond=0)
        return now >= report_time

# —————————————————————————————————————————
# ★★★ 修正箇所 ★★★
# —————————————————————————————————————————
def get_all_upload_statuses():
    """全アップロードプロジェクトの状態をconfig.jsonから動的に取得する"""
    statuses = {}
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
        
        # config.jsonからプロジェクト名のリストを生成
        projects = [p['name'] for p in config_data.get('projects', []) if p.get('enabled', False)]
        
        if not projects:
            print("[STATUS WARNING] config.jsonに有効なプロジェクトがありません。")
            return {}

        for project_name in projects:
            manager = UploadStatusManager(project_name)
            statuses[project_name] = manager.get_status()
    
    except FileNotFoundError:
        print(f"[STATUS ERROR] 設定ファイルが見つかりません: {CONFIG_FILE}")
        return {}
    except json.JSONDecodeError:
        print(f"[STATUS ERROR] 設定ファイル({CONFIG_FILE})の形式が正しくありません。")
        return {}
    except Exception as e:
        print(f"[STATUS ERROR] 全状態の取得中にエラーが発生しました: {e}")
        return {}

    return statuses

def cleanup_old_logs(days=7):
    """古いログファイルをクリーンアップ"""
    try:
        if not os.path.exists(SYSTEM_LOG_FILE):
            return
        
        cutoff_time = datetime.now(TZ) - timedelta(days=days)
        temp_file = SYSTEM_LOG_FILE + ".tmp"
        
        with file_lock(SYSTEM_LOG_FILE):
            with open(SYSTEM_LOG_FILE, 'r', encoding='utf-8') as infile:
                with open(temp_file, 'w', encoding='utf-8') as outfile:
                    for line in infile:
                        try:
                            log_entry = json.loads(line.strip())
                            log_time = datetime.fromisoformat(log_entry['timestamp'])
                            if log_time >= cutoff_time:
                                outfile.write(line)
                        except:
                            continue
            
            os.replace(temp_file, SYSTEM_LOG_FILE)
    except Exception as e:
        print(f"[LOG CLEANUP ERROR] {e}")

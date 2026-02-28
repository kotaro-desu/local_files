import os
import logging
from logging.handlers import TimedRotatingFileHandler
import zoneinfo
from datetime import datetime

def setup_logging(process_name):
    """
    プロセスごとのロギングを設定する。
    - logs/プロセス名_info.YYYY-MM-DD.log に通常ログを記録
    - logs/プロセス名_error.YYYY-MM-DD.log にエラーログを記録
    - コンソールにもログを出力
    """
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 既存のハンドラをクリア
    if logger.hasHandlers():
        logger.handlers.clear()

    # タイムゾーンとフォーマット
    tz = zoneinfo.ZoneInfo("Asia/Tokyo")
    log_format = f'%(asctime)s [%(levelname)s] [{process_name}] %(message)s'
    formatter = logging.Formatter(log_format)
    
    # asctimeをJSTに設定
    def timetz(*args):
        return datetime.now(tz).timetuple()
    logging.Formatter.converter = timetz

    # ログディレクトリ作成
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # --- ハンドラの設定 ---

    # 1. コンソール出力用ハンドラ
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 2. 通常ログファイル用ハンドラ (INFOレベル以上)
    # 毎日深夜0時にログファイルをローテーション
    info_log_path = os.path.join(log_dir, f"{process_name.lower().replace('-', '_')}_info.log")
    info_handler = TimedRotatingFileHandler(
        info_log_path, when='midnight', interval=1, backupCount=7, encoding='utf-8'
    )
    info_handler.setLevel(logging.INFO)
    info_handler.setFormatter(formatter)
    logger.addHandler(info_handler)

    # 3. エラーログファイル用ハンドラ (ERRORレベル以上)
    error_log_path = os.path.join(log_dir, f"{process_name.lower().replace('-', '_')}_error.log")
    error_handler = TimedRotatingFileHandler(
        error_log_path, when='midnight', interval=1, backupCount=7, encoding='utf-8'
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    logger.addHandler(error_handler)
    
    logging.info("ロギング設定が完了しました。")
    return logger


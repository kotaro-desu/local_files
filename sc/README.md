# sc（ライブカメラ画像キャプチャ & Google Drive アップロードシステム）

## 概要
ウェザーニューズ（WNI）ライブカメラからの画像定期取得と、
rclone経由での Google Drive への構造化アップロードを行う運用システム。

## 主要ファイル

| ファイル | 説明 |
|---------|------|
| `capture.py` | ライブカメラ画像キャプチャサービス。全カメラ（`livecam_points.csv` ベース、500+台）から5〜20時に毎分画像を取得。並列ダウンロード（最大50ワーカー）、タイムスタンプリトライ（±1分）、SQLite で取得済み管理。構造化保存（`Location/YYYY-MM-DD/timestamp.webp`）。 |
| `project1_process_rclone.py` | rclone経由のGoogle Driveアップロードプロセス。ステージング→バッチ転送→検証のフロー。サーキットブレーカー、リモートキャッシュ、ロケーション正規化に対応。1,400行超の本格運用スクリプト。 |
| `status_manager.py` | アップロード状態管理。ファイルロック付き安全なJSON状態ファイル読み書き、監視状態管理、日報管理。 |
| `logger_setup.py` | ロギング設定 |
| `config.json` | プロジェクト設定ファイル |

## データ/状態ファイル
- `livecam_points.csv` / `livecam_details.csv` — カメラ情報
- `livecam_with_amedas_onehot.csv` — カメラ×アメダスのOne-hot対応表
- `ame_master_20250313.csv` — アメダスマスタデータ
- `timestamps.db` — 取得済み画像タイムスタンプDB（約2.6GB）
- `status_*.json` — 各プロジェクトのアップロード状態
- `structure_images/` — キャプチャ画像保存先（約21,000ファイル）
- `downloaded_images/` — ダウンロード画像

## アーカイブ（`archive/`）
過去バージョンの処理スクリプト（Google Drive API直接版、プロジェクト別移行等）

## 使用技術
- Python（requests, SQLite, ThreadPoolExecutor, rclone, PIL）

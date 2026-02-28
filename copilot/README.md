# copilot（Google Drive 画像データ管理ツール群）

## 概要
Google Drive上のWNI（ウェザーニューズ）ライブカメラ画像データを管理するためのツール群。
プロジェクト移行、場所ディレクトリ復元、孤立画像検出、サンプリング等を行う。

## 主要スクリプト

| ファイル | 説明 |
|---------|------|
| `migrate_projects.py` | `project1~3` から `wni_all_image_final` へのファイル移行スクリプト。重複除去・場所名正規化・空ディレクトリ削除に対応。 |
| `restore_locations.py` | MyDrive 上に散在する場所ディレクトリを探索し、`wni_all_image_final` 配下に復元するスクリプト。507箇所のライブカメラ場所名をハードコード。 |
| `remove.py` | `private` アカウント用の Colab 実行スクリプト。マッピングファイルに基づき Drive上のフォルダ整理（ゴミ箱移動・リネーム・移動）を実行。 |
| `check_orphan_images.py` | MyDrive直下に配置された孤立画像ファイルの親情報を調査・レポート出力するスクリプト。 |
| `sample_images.py` | 未マッピング日付フォルダおよびWNI場所ディレクトリから画像サンプル（正午に最も近い画像を選択）を取得。 |
| `run_wni.py` | WNI場所配下の画像サンプリング実行用ランナー（ローカルファイルシステム優先）。 |
| `run_mydrive.py` | 未マッピング日付フォルダのサンプリング実行用ランナー（Drive API使用）。 |
| `extract_locations.py` | `livecam_details.csv` からユニークな場所名を抽出するユーティリティ。 |

## データファイル
| ファイル | 説明 |
|---------|------|
| `livecam_details.csv` | ライブカメラの詳細情報（場所名等） |
| `orphan_images_report_*.json` | 孤立画像調査レポート |
| `locations_only.txt` / `locations_set.txt` | 抽出された場所名リスト |
| `client_secret_*.json` / `token*.json` | Google API認証情報 |

## 使用技術
- Python（Google Drive API, google-auth, google-api-python-client）
- Google Colab 連携

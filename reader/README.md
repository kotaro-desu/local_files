# reader（気象庁1kmメッシュレーダーデータ処理）

## 概要
気象庁の1kmメッシュレーダー合成データ（GRIB2形式）を読み込み、
降雨強度への変換・地図可視化・特定地点のデータ抽出を行うツール群。
沖縄エリア（宜野湾・宮古・本部）の雨量データを中心に処理。

## 主要ファイル

| ファイル | 説明 |
|---------|------|
| `process_radar.py` | レーダーデータ処理の統合スクリプト。(1) `generate`: GRIB2 → Basemapで地図画像生成 + CSV出力、(2) `extract`: 特定座標（地点A/B/C）の降雨強度抽出（マルチプロセス対応）。共通の `convert_rep_to_level` 関数でレベル値→mm/h変換。 |
| `downloader.py` | 京都大学RISHアーカイブからGRIB2データをダウンロード。(1) `direct`: binファイル直接DL、(2) `tar`: tarアーカイブ展開。config.ini で期間・間隔を設定。 |
| `config.ini` | パス・期間・座標等の設定ファイル |

## データファイル
- `bin/` — GRIB2バイナリデータ（約25,776ファイル）
- `okinawa_grid_coordinates.csv` — 沖縄エリアのグリッド座標
- `all_position_rainfall_cband.csv` — 全地点のCバンド降雨量
- `lat.txt` / `lon.txt` / `inte.txt` — 緯度・経度・強度データ

## 使用技術
- Python（numpy, matplotlib, Basemap, wgrib2, multiprocessing）
- 気象庁1kmメッシュレーダー合成データ（GRIB2）

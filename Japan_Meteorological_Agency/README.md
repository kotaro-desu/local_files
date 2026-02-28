# Japan_Meteorological_Agency（気象庁データ処理）

## 概要
気象庁（JMA）のWebサイトから気象データをスクレイピングし、降雨量データの統合・分析を行うツール群。
沖縄（宜野湾・本部・宮古島）エリアの降雨量データを中心に扱っている。

## 主要ファイル

| ファイル | 説明 |
|---------|------|
| `JMA.py` | 気象庁Webサイトから10分間隔の気象データ（気圧、降水量、気温、湿度、風速等）をスクレイピングし、CSVに出力するメインスクリプト。対象地域は `prec_no=91, block_no=1373`。 |
| `merge_data.py` | データ統合スクリプト。(1) `merge_csv`: motobu/ 内のCSVを結合、(2) `merge_rainfall`: 木造雨量計とCバンドレーダーデータの時刻最近傍結合（`merge_asof`） |

## データファイル

| ファイル | 説明 |
|---------|------|
| `ginowan_rainfall.csv` | 宜野湾の降雨量データ |
| `motobu_cband.csv` | 本部のCバンドレーダー統合データ |
| `motobu_wood_rainfall.csv` | 本部の木造雨量計データ |
| `motobu_wood_20231204-20240502.csv` | 雨量計とCバンドの結合済みデータ（2023/12/04〜2024/05/02） |
| `third_rainfall.csv` | 第三の降雨量データ |
| `motobu/` | Cバンドレーダーの分割CSVファイル（5分割） |

## 画像ファイル
- `miyako_rain-*.jpeg` — 宮古島のレーダー降雨画像
- `miyako_trimming.png` — トリミング済み宮古島画像

## 使用技術
- Python（BeautifulSoup, pandas, csv, urllib, glob）
- 気象庁データ（10分間隔の地上気象観測データ）

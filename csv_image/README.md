# csv_image（CSVデータ → Excel画像埋め込み変換）

## 概要
CSVの誤差計算データからJAXAタイプのデータを抽出し、対応する画像（2値+7値分類結果）を
Excelファイルに埋め込んで出力するツール。

## 主要ファイル

| ファイル | 説明 |
|---------|------|
| `make_image.py` | メインスクリプト。`error_calc_data.csv` から `type == "jaxa"` の行を抽出し、`image_id` に対応する画像ファイルを検索してExcelのH列に埋め込み出力。 |
| `error_calc_data.csv` | 誤差計算データ（入力データ） |
| `output_jaxa.xlsx` | 画像埋め込み済みExcelファイル（出力データ） |

## 使用技術
- Python（pandas, openpyxl）

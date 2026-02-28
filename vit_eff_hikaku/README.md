# vit_eff_hikaku（ViT vs EfficientNet 比較分析ツール）

## 概要
ViT（Vision Transformer）と EfficientNet による7段階降雨強度推定結果を比較・分析するためのツール群。
Streamlitベースのインタラクティブアプリと、混同行列生成スクリプトを含む。

## 主要ファイル（`classification_7class/`）

| ファイル | 説明 |
|---------|------|
| `code1.py` | Streamlitアプリ — ViT/EfficientNetの元画像を表示し、ユーザーが撮影場所（宜野湾・本部・宮古）を分類。結果をCSVに保存。 |
| `code2.py` | Streamlitアプリ — インタラクティブな混同行列を表示し、指定IDの画像をモデル間（ViT vs EfficientNet）で比較分析。場所フィルター付き。 |
| `generate_cm.py` | 場所別・モデル別の混同行列を生成するスクリプト（雨天時のみ）。場所分類CSV + ViT結果CSV + EfficientNet結果CSVを結合して処理。 |
| `location_classification.csv` | 分類された場所情報データ |

## ディレクトリ
- `bs128/`, `bs68/` — バッチサイズ別の結果
- `jaxa/` — ViT/EfficientNetの推論結果CSV
- `confusion_matrix_by_location*/` — 生成された混同行列画像

## 使用技術
- Python（Streamlit, Plotly, pandas, seaborn, scikit-learn, matplotlib）

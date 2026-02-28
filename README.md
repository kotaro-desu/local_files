# Workspace — ライブカメラ画像による降雨強度推定研究

## 概要
ウェザーニューズ（WNI）ライブカメラ画像を用いた降雨強度推定に関する修士研究プロジェクト全体のワークスペース。
データ収集・前処理・モデル学習・評価・論文執筆までの一連のパイプラインと関連プロジェクトを含む。

---

## ディレクトリ構成

### 🔬 モデル学習・実験

| ディレクトリ | 説明 |
|-------------|------|
| [M2](./M2/) | Optuna分散ハイパーパラメータ最適化（EfficientNet/ViT、Colab対応） |
| [ViT](./ViT/) | Vision Transformer による降雨強度推定（分類/回帰、グリッドサーチ） |
| [rainfallEstimate](./rainfallEstimate/) | EfficientNetB0 による降雨推定（初期実装） |
| [grid_search](./grid_search/) | EfficientNet 回帰グリッドサーチ |
| [wni_image_classification](./wni_image_classification/) | WNI画像の場所分類モデル（EfficientNetV2S、257クラス） |
| [vit_eff_hikaku](./vit_eff_hikaku/) | ViT vs EfficientNet 比較分析ツール（Streamlit、混同行列） |

### 📊 データ収集・前処理

| ディレクトリ | 説明 |
|-------------|------|
| [sc](./sc/) | ライブカメラ画像キャプチャ & Google Drive アップロードシステム |
| [make-dataset](./make-dataset/) | XRAIN + JMA データ統合によるデータセット構築パイプライン |
| [reader](./reader/) | 気象庁1kmメッシュレーダーデータ（GRIB2）処理ツール |
| [XRAIN](./XRAIN/) | XRAIN バイナリレーダーデータ解析・可視化 |
| [Japan_Meteorological_Agency](./Japan_Meteorological_Agency/) | 気象庁Webサイトからの気象データスクレイピング |
| [copilot](./copilot/) | Google Drive 上の WNI 画像データ管理ツール |
| [csv_image](./csv_image/) | CSV → Excel（画像埋め込み）変換ツール |

### 📝 論文・発表

| ディレクトリ | 説明 |
|-------------|------|
| [master paper](./master%20paper/) | 修士論文（LaTeX、琉球大学） |

### 🧪 その他

| ディレクトリ | 説明 |
|-------------|------|
| [intern](./intern/) | インターン — 物体検出・セグメンテーション（DINO, SAM, MaskDINO） |
| [graph](./graph/) | キャラクター心理グラフ分析（NetworkX, Talk Like a Graph） |
| [agent](./agent/) | Generative Agents 論文実装クローン |
| [rob](./rob/) | Roboflow スポーツ CV ツールキットクローン |
| [app](./app/) | React Router / Context API 学習プロジェクト |
| [test](./test/) | テスト用（空） |

---

## 研究フロー

```
1. データ収集
   sc/ (ライブカメラ画像) + reader/ (JMA 1kmメッシュ) + XRAIN/ (XRAIN レーダー)
       ↓
2. データセット構築
   make-dataset/ (統合・ラベル付け・分割)
       ↓
3. モデル学習
   rainfallEstimate/ (初期) → ViT/, grid_search/ → M2/ (Optuna最適化)
       ↓
4. 評価・比較
   vit_eff_hikaku/ (ViT vs EfficientNet 比較)
       ↓
5. 論文
   master paper/ (修士論文)
```

## 使用技術スタック
- **深層学習**: PyTorch (timm/ViT), TensorFlow/Keras (EfficientNet)
- **ハイパーパラメータ最適化**: Optuna, CockroachDB
- **気象データ**: XRAIN, JMA 1kmメッシュ, GPV, wgrib2, wradlib
- **データ管理**: Google Drive API, rclone, SQLite
- **可視化**: Streamlit, Plotly, matplotlib, Cartopy, Basemap
- **論文**: LaTeX (pLaTeX/upLaTeX)

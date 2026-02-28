# grid_search（EfficientNet グリッドサーチによるハイパーパラメータ最適化）

## 概要
EfficientNet を用いた画像分類（回帰タスク）のハイパーパラメータをグリッドサーチで最適化するスクリプト。
降雨強度レベルの推定に使用。2-fold交差検証で評価。

## 主要ファイル

| ファイル | 説明 |
|---------|------|
| `grid_search_regression.py` | メインスクリプト。EfficientNet（全層学習 / 転移学習）を使い、バッチサイズ・学習率・オプティマイザ・データ拡張量の組み合わせをグリッドサーチ。MSE/MAEで評価し、結果をCSVに出力。 |
| `Untitled.ipynb` | 関連するJupyter Notebook |

## ディレクトリ構造

| パス | 説明 |
|-----|------|
| `data/` | 学習・テスト用のnumpy配列データ（5分割×Train/Test×X/y） |
| `grid-search/` | グリッドサーチ結果 |

## グリッドサーチパラメータ
- **バッチサイズ**: 10, 16, 32
- **学習率**: 1e-3
- **オプティマイザ**: Adam, Adagrad, Adamax
- **モード**: all（全層学習）/ transfer（転移学習）
- **データ拡張量**: 各クラスの元画像数 × 倍率

## 使用技術
- Python（TensorFlow/Keras, scikit-learn, PIL, numpy）
- EfficientNet

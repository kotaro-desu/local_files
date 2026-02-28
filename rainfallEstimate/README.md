# rainfallEstimate（EfficientNet による降雨強度推定 — 初期実装）

## 概要
EfficientNet を用いた降雨強度（分類タスク）の画像による推定モデル。
初期の実験的実装。B0（シンプル版）とV2B0（StratifiedKFold + データ拡張版）の2モードを提供。

## 主要ファイル（`EfficientNet/`）

| ファイル | 説明 |
|---------|------|
| `train_efficientnet.py` | EfficientNet学習スクリプト。(1) `v1`: EfficientNetB0（ImageNet転移、5回繰り返し評価）、(2) `v2`: EfficientNetV2B0（全層/転移学習、StratifiedKFold、データ拡張、EarlyStopping）。学習曲線・混同行列を画像出力。 |
| `gradcam.py` | Grad-CAM による可視化（モデルの判断根拠の可視化） |

## データ形式
- 入力: numpy配列（`Train_image_rot30.npy`, `base_Test_image.npy` 等）
- 224x224 RGB画像

## 使用技術
- Python（TensorFlow/Keras, scikit-learn, seaborn, matplotlib）
- EfficientNetB0, EfficientNetV2B0

# wni_image_classification（WNI画像分類モデル学習）

## 概要
ウェザーニューズ（WNI）ライブカメラ画像を場所別に分類する画像分類モデルの学習スクリプト。
EfficientNetV2S を使用したファインチューニングにより、257クラス（カメラ設置場所）の分類を実行。

## 主要ファイル

| ファイル | 説明 |
|---------|------|
| `train_classifier.py` | メインスクリプト。EfficientNetV2S（ImageNet事前学習済み）の最後20層をファインチューニング。データ拡張（RandomFlip/Rotation/Zoom）、Cosine Decay学習率スケジューラ、AdamW使用。学習曲線・分類レポート・混同行列を出力。100枚未満のクラスは自動除外。 |
| `class_map.json` | カメラID → クラスインデックスのマッピング（257クラス） |
| `best_model_tf.keras` | 学習済みモデル（最良val_accuracy時点のチェックポイント） |

## モデル設定
- **ベースモデル**: EfficientNetV2S（ImageNet）
- **画像サイズ**: 384×384
- **学習率**: 1e-4（Cosine Decay）
- **エポック数**: 20
- **データ分割**: Train 70% / Validation 15% / Test 15%

## 使用技術
- Python（TensorFlow/Keras, scikit-learn, pandas, seaborn, matplotlib）

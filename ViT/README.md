# ViT（Vision Transformer による降雨強度推定）

## 概要
ViT（Vision Transformer）を用いた降雨強度推定モデルの学習・評価を行うコード群。
分類タスクと回帰タスクの両方に対応し、グリッドサーチによるハイパーパラメータ最適化を含む。
6種類の降雨強度区分（NWS/JMA/WNI/Yahoo/JAXA/NOAA）に対応。

## 主要ファイル

| ファイル | 説明 |
|---------|------|
| `cGS.py` | ViTベースの回帰モデルのグリッドサーチ。`ViTAll`（部分Fine-tuning）と`ViTTransfer`（ヘッドのみ学習）の2モード。バランス調整付きデータ拡張、MLPヘッド。 |
| `regGS.py` | 回帰用グリッドサーチ（拡張版、45KB） |
| `param_GS.py` | パラメータグリッドサーチ設定 |
| `note.txt` | 6種の降雨強度分類体系（NWS 3クラス〜NOAA 13クラス）の定義 |

## ディレクトリ

| パス | 説明 |
|-----|------|
| `classification/` | 分類タスク関連 |
| `regression/` | 回帰タスク結果 |
| `plit/` | 分割データ格納 |
| `param/` | パラメータ設定 |
| `vit/` | ViTモデル/ライブラリ（venv含む） |

## 使用技術
- Python（PyTorch, timm, torchvision, scikit-learn）
- ViT（`vit_base_patch16_224.augreg_in21k`）

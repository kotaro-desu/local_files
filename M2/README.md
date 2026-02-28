# M2（修士2年 — Optuna分散ハイパーパラメータ最適化）

## 概要
修士2年次の研究プロジェクト。Optunaを使用した分散ハイパーパラメータ最適化により、
降雨強度回帰モデル（EfficientNet / ViT ベース）の最適な設定を探索する。
Google Colab + CockroachDB による分散試行に対応。

## 主要ファイル

| ファイル | 説明 |
|---------|------|
| `train_v12_optuna_distributed.py` | メイン学習スクリプト。Optunaによる分散ハイパーパラメータ探索。Colab/ローカル環境対応。 |
| `train_optuna_v9~v11_regression.py` | 回帰タスク用Optuna探索（バージョン9〜11） |
| `run_100epoch_top5.py` | トップ5設定で100エポック学習を実行するスクリプト |
| `run_100epoch_top5_v2.py` | 上記の改良版 |
| `run_100epoch_top5_colab.py` | Colab版の100エポック学習スクリプト |
| `colab_v12_optuna.py` | Colab用セットアップスクリプト |

## バージョン管理されたパッケージ
- `colab_package_v13/` 〜 `colab_package_v16/` — Colabアップロード用パッケージ（各バージョン）
- `local_pack/` — ローカル実行用パッケージ

## データ
- `dataset/`, `dataset_v6/` — 学習用データセット（CSV + npz画像ファイル）
- `output/` — 学習結果出力
- `experiments/` — 実験ログ
- `DB/` — データベース関連ファイル

## 使用技術
- Python（PyTorch, Optuna, CockroachDB/SQLite）
- EfficientNet / ViT（timmライブラリ）
- Google Colab 分散連携

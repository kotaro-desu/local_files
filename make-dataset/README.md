# make-dataset（降雨データセット構築パイプライン）

## 概要
XRAINレーダーデータと気象庁（JMA）地上観測データを統合し、
ライブカメラ画像と降雨量ラベルを紐付けた学習用データセットを構築する包括的なパイプライン。

## ディレクトリ構成

| ディレクトリ | 説明 |
|-------------|------|
| `PyXRAIN/` | XRAIN バイナリデータの読み込み・CSV/画像変換ライブラリ |
| `analysis/` | データ解析・前処理スクリプト群（54個以上のPyスクリプト） |
| `output-labels/` | ラベル出力データ |
| `xrain/` | XRAINデータ処理 |
| `wradlib/` | wradlib（気象レーダーライブラリ）を使った補正処理 |
| `tenmin_all_fixed/` | 10分間隔全データ（修正済み） |

## 主要な処理フロー（`analysis/`）
1. **データ取得**: `download_xrain_period.py`, `download_gpv_for_missing.py`
2. **XRAIN処理**: `process_xrain_pipeline.py` (v1〜v5), `preextract_xrain_cache.py`
3. **品質分析**: `evaluate_xrain_vs_jma.py`, `evaluate_rain_presence.py`
4. **カメラ紐付け**: `assign_camera_regions.py`, `generate_camera_sampling_points.py`
5. **データ統合**: `merge_rainfall_with_images_parallel.py`, `merge_image_rainfall.py`
6. **データ分割**: `split_dataset.py`, `histogram_split_distribution.py`
7. **wradlib補正**: `apply_wradlib_adjustment.py`, `run_wradlib_correction.py`
8. **Colab用画像コピー**: `colab_copy_and_filter_images.py`

## データファイル
- `stations_full.csv` — 観測局一覧

## 使用技術
- Python（numpy, pandas, wradlib, matplotlib, multiprocessing, h5py）
- XRAIN, GPV, JMA観測データ

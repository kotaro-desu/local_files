# -*- coding: utf-8 -*-
"""
場所別・モデル別の混同行列を生成するスクリプト (雨天時のみ)。

このスクリプトは、3つのCSVファイルを読み込み、'sample_id'をキーとして
データを結合し、以下の処理を実行します。

1. Streamlitアプリで分類された場所情報 (`location_classification.csv`)
2. ViTの推論結果 (`classification_results.csv`)
3. EfficientNetの推論結果 (`classification_results_tf.csv`)
4. 結合したデータから「晴れ/曇り」のデータ（正解レベル0）を除外します。
5. モデルごと、場所ごとに雨天時のデータのみで混同行列を生成・保存します。
"""
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
import re
from sklearn.metrics import confusion_matrix

# --- 設定 ---
# このスクリプトが存在するディレクトリを基準とする
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "confusion_matrix_by_location_rain_only")

# 3つのCSVファイルのパスを指定します
LOCATION_CSV_PATH = os.path.join(BASE_DIR, "location_classification.csv")
VIT_RESULTS_CSV_PATH = os.path.join(BASE_DIR, "jaxa", "vit", "classification_results.csv")
EFF_RESULTS_CSV_PATH = os.path.join(BASE_DIR, "jaxa", "efficientnet", "classification_results_tf.csv")


# JAXAモデルの雨レベルのクラス定義
RAIN_LABELS = [f"レベル{i}" for i in range(1, 8)] # レベル1から7
RAIN_CLASSES = list(range(1, 8)) # 1から7までのクラス

MODELS = ["vit", "efficientnet"]
LOCATIONS = ["宜野湾", "本部", "宮古"]
# --- 設定終了 ---


def plot_and_save_cm(y_true, y_pred, model_name, location):
    """混同行列を計算し、プロットして保存する"""
    # 出力ディレクトリを作成
    save_dir = os.path.join(OUTPUT_DIR, model_name)
    os.makedirs(save_dir, exist_ok=True)
    
    # scikit-learnのconfusion_matrixを使用して行列を計算
    # labels引数で1-7の雨クラスを指定
    cm = confusion_matrix(y_true, y_pred, labels=RAIN_CLASSES)
    
    plt.figure(figsize=(10, 8))
    # 日本語フォントの設定（環境に合わせて変更してください）
    plt.rcParams['font.sans-serif'] = ['Hiragino Maru Gothic Pro', 'Yu Gothic', 'MS Gothic']
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=RAIN_LABELS, yticklabels=RAIN_LABELS)
    
    plt.title(f"混同行列 (雨天時のみ) - モデル: {model_name.upper()} / 場所: {location}", fontsize=16)
    plt.xlabel('予測ラベル', fontsize=12)
    plt.ylabel('正解ラベル', fontsize=12)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f"confusion_matrix_{location}_rain_only.png")
    plt.savefig(save_path)
    plt.close()
    
    print(f"✅ 混同行列を保存しました: {save_path}")


def main():
    """メイン処理"""
    print("--- 処理開始 ---")
    
    # 1. 3つのCSVファイルの読み込み
    try:
        location_df = pd.read_csv(LOCATION_CSV_PATH)
        vit_results_df = pd.read_csv(VIT_RESULTS_CSV_PATH)
        eff_results_df = pd.read_csv(EFF_RESULTS_CSV_PATH)
        print("✅ 全てのCSVファイルを読み込みました。")
    except FileNotFoundError as e:
        print(f"❌ エラー: ファイルが見つかりません。パスを確認してください。 -> {e}")
        return
        
    # --- ★★★ 修正箇所: データ結合ロジックの変更 ★★★ ---
    # 2. データを結合（マージ）
    # location_dfから重複するsample_idを削除し、最新の分類結果のみを残す
    # model_typeは無視して、sample_idとlocationのみを使用
    location_mapping_df = location_df[['sample_id', 'location']].drop_duplicates(subset='sample_id', keep='last')
    print(f"場所の分類データ（重複除外後）: {len(location_mapping_df)} 件")

    # ViTのデータと場所データを結合
    vit_merged = pd.merge(location_mapping_df, vit_results_df, on='sample_id', how='inner')
    vit_merged['model_type'] = 'vit'
    print(f"ViTの結合後データ数: {len(vit_merged)} 件")

    # EfficientNetのデータと場所データを結合
    eff_merged = pd.merge(location_mapping_df, eff_results_df, on='sample_id', how='inner')
    eff_merged['model_type'] = 'efficientnet'
    print(f"EfficientNetの結合後データ数: {len(eff_merged)} 件")
    
    # 2つのモデルのデータを1つにまとめる
    combined_df = pd.concat([vit_merged, eff_merged], ignore_index=True)
    print(f"データの結合完了。合計: {len(combined_df)} 件")
    # --- 修正ここまで ---

    # 3. 雨天時のデータのみに絞り込み（正解レベルが0でないもの）
    rain_data_df = combined_df[combined_df['true_level'] != 0].copy()
    print(f"雨天時のデータに絞り込み完了。合計: {len(rain_data_df)} 件")

    # 4. モデルごと、場所ごとにループして混同行列を生成
    for model in MODELS:
        for location in LOCATIONS:
            print(f"\n--- モデル: {model.upper()}, 場所: {location} の処理中 ---")
            
            # データを絞り込み
            df_filtered = rain_data_df[(rain_data_df['model_type'] == model) & (rain_data_df['location'] == location)]
            
            if df_filtered.empty:
                print(f"⚠️  データが存在しないため、スキップします。")
                continue
            
            y_true = df_filtered['true_level']
            y_pred = df_filtered['predicted_level']
            
            print(f"データ数: {len(df_filtered)} 件")
            
            # 混同行列の生成と保存
            plot_and_save_cm(y_true, y_pred, model, location)
            
    print("\n--- 全ての処理が完了しました ---")


if __name__ == '__main__':
    main()

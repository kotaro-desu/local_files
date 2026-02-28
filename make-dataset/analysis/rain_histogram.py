#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""降雨データのヒストグラム作成スクリプト

CSVから降雨強度データを読み込み、分布をヒストグラムで可視化します。
- 横軸: 降雨強度 (mm/h)
- 縦軸: 画像枚数
"""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# ========== 設定 ==========
# パス設定（環境に応じて自動切り替え）
if Path("/content/drive/MyDrive").exists():
    # Colab環境
    DATASET_DIR = Path("/content/drive/MyDrive/XRAIN/yano/20250601~20251020_dataset")
else:
    # ローカル環境
    DATASET_DIR = Path("/home/student/e20/e205748/eff/analysis")
INPUT_CSV = DATASET_DIR / "wni_image_with_rainfall.csv"

# 降雨判定用の列名（9ポイント）
RAIN_POINT_COLS = [
    'rain_T_left', 'rain_T_center', 'rain_T_right',
    'rain_M_left', 'rain_M_center', 'rain_M_right',
    'rain_B_left', 'rain_B_center', 'rain_B_right'
]

# ヒストグラム設定
USE_AVERAGE = False  # True: 9点の平均値, False: 9点の最大値
MAX_SAMPLES = None  # None: 全データ, 数値: サンプル数を制限
BIN_WIDTH = 0.1  # ビンの幅 (mm/h)
MAX_RAIN_VALUE = 20.0  # 表示する最大降雨強度 (mm/h)

# 出力先
OUTPUT_PATH = DATASET_DIR / f"rain_histogram_{'avg' if USE_AVERAGE else 'max'}.png"
# ===========================


def get_rain_value(row: dict, point_cols: list[str], use_average: bool = False) -> float:
    """9ポイントの降雨値から最大値または平均値を取得"""
    values = []
    for col in point_cols:
        try:
            val = float(row.get(col, "0") or 0)
            values.append(val)
        except (ValueError, TypeError):
            values.append(0.0)
    
    if use_average:
        return sum(values) / len(values) if values else 0.0
    else:
        return max(values) if values else 0.0


def main():
    print("=" * 70)
    print("降雨データ ヒストグラム作成")
    print("=" * 70)
    print(f"入力CSV: {INPUT_CSV}")
    print(f"降雨値: 9ポイントの{'平均値' if USE_AVERAGE else '最大値'}")
    print(f"ビン幅: {BIN_WIDTH} mm/h")
    print(f"表示範囲: 0 ~ {MAX_RAIN_VALUE} mm/h")
    if MAX_SAMPLES:
        print(f"サンプル数: {MAX_SAMPLES:,}行")
    else:
        print(f"サンプル数: 全データ")
    print("=" * 70)
    
    if not INPUT_CSV.exists():
        print(f"エラー: CSVファイルが見つかりません: {INPUT_CSV}")
        return
    
    # データ収集
    print("\nCSVデータを読み込み中...")
    rain_values = []
    
    with INPUT_CSV.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(tqdm(reader, desc="データ読込")):
            if MAX_SAMPLES and i >= MAX_SAMPLES:
                break
            
            rain_val = get_rain_value(row, RAIN_POINT_COLS, USE_AVERAGE)
            rain_values.append(rain_val)
    
    rain_values = np.array(rain_values)
    
    print(f"\n読み込み完了: {len(rain_values):,}行")
    print("\n" + "=" * 70)
    print("統計情報")
    print("=" * 70)
    print(f"最小値: {rain_values.min():.3f} mm/h")
    print(f"最大値: {rain_values.max():.3f} mm/h")
    print(f"平均値: {rain_values.mean():.3f} mm/h")
    print(f"中央値: {np.median(rain_values):.3f} mm/h")
    print(f"標準偏差: {rain_values.std():.3f} mm/h")
    
    # カテゴリ別集計
    print("\n" + "=" * 70)
    print("カテゴリ別集計")
    print("=" * 70)
    zero_count = np.sum(rain_values == 0.0)
    suspect_count = np.sum((rain_values > 0.0) & (rain_values < 0.5))
    rain_count = np.sum(rain_values >= 0.5)
    
    print(f"0 mm/h (晴れ):                  {zero_count:>10,}枚 ({zero_count/len(rain_values)*100:>5.1f}%)")
    print(f"0 < x < 0.5 mm/h (疑惑の雨):    {suspect_count:>10,}枚 ({suspect_count/len(rain_values)*100:>5.1f}%)")
    print(f"≥ 0.5 mm/h (雨):                {rain_count:>10,}枚 ({rain_count/len(rain_values)*100:>5.1f}%)")
    
    # 閾値別集計（参考）
    print("\n閾値別の雨画像数（参考）:")
    for threshold in [0.1, 0.3, 0.5, 1.0, 2.0, 5.0]:
        count = np.sum(rain_values >= threshold)
        print(f"  ≥ {threshold:>4.1f} mm/h: {count:>10,}枚 ({count/len(rain_values)*100:>5.1f}%)")
    
    # ヒストグラム作成
    print("\n" + "=" * 70)
    print("ヒストグラム作成中...")
    print("=" * 70)
    
    # ビンの設定
    bins = np.arange(0, MAX_RAIN_VALUE + BIN_WIDTH, BIN_WIDTH)
    
    # プロット
    plt.figure(figsize=(14, 8))
    
    # データをクリップ（MAX_RAIN_VALUEを超える値は最後のビンに含める）
    clipped_values = np.clip(rain_values, 0, MAX_RAIN_VALUE)
    
    # ヒストグラム描画
    counts, bin_edges, patches = plt.hist(clipped_values, bins=bins, 
                                          edgecolor='black', linewidth=0.5, 
                                          alpha=0.7, color='steelblue')
    
    # 閾値線を追加
    plt.axvline(x=0.5, color='red', linestyle='--', linewidth=2, 
                label=f'降雨閾値 (0.5 mm/h): {rain_count:,}枚', alpha=0.8)
    plt.axvline(x=1.0, color='orange', linestyle='--', linewidth=1.5, 
                label=f'≥1.0 mm/h: {np.sum(rain_values >= 1.0):,}枚', alpha=0.8)
    
    # グラフ装飾
    plt.xlabel('降雨強度 (mm/h)', fontsize=14, fontweight='bold')
    plt.ylabel('画像枚数', fontsize=14, fontweight='bold')
    
    title = f'降雨データ分布 - 9ポイントの{"平均値" if USE_AVERAGE else "最大値"}'
    plt.title(title, fontsize=16, fontweight='bold', pad=20)
    
    plt.legend(fontsize=12, loc='upper right')
    plt.grid(True, alpha=0.3, linestyle=':', linewidth=0.5)
    
    # x軸の範囲とティック
    plt.xlim(0, MAX_RAIN_VALUE)
    plt.xticks(np.arange(0, MAX_RAIN_VALUE + 1, 1.0))
    
    # y軸をカンマ区切りに
    ax = plt.gca()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))
    
    # 統計情報をテキストボックスで表示
    stats_text = f'総データ数: {len(rain_values):,}行\n'
    stats_text += f'平均値: {rain_values.mean():.3f} mm/h\n'
    stats_text += f'中央値: {np.median(rain_values):.3f} mm/h\n'
    stats_text += f'最大値: {rain_values.max():.3f} mm/h'
    
    plt.text(0.98, 0.97, stats_text, 
             transform=ax.transAxes,
             fontsize=11,
             verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # 保存
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
    print(f"\n✓ ヒストグラム保存完了: {OUTPUT_PATH}")
    
    # 0mm/hのデータが多い場合、除外したバージョンも作成
    if zero_count / len(rain_values) > 0.3:  # 30%以上が0mm/h
        print("\n0mm/hを除外したヒストグラムも作成します...")
        
        nonzero_values = rain_values[rain_values > 0]
        
        if len(nonzero_values) > 0:
            plt.figure(figsize=(14, 8))
            
            # ビンの再設定（0を除外）
            bins_nonzero = np.arange(BIN_WIDTH, MAX_RAIN_VALUE + BIN_WIDTH, BIN_WIDTH)
            clipped_nonzero = np.clip(nonzero_values, BIN_WIDTH, MAX_RAIN_VALUE)
            
            counts_nz, _, _ = plt.hist(clipped_nonzero, bins=bins_nonzero,
                                       edgecolor='black', linewidth=0.5,
                                       alpha=0.7, color='steelblue')
            
            # 閾値線
            plt.axvline(x=0.5, color='red', linestyle='--', linewidth=2,
                       label=f'降雨閾値 (0.5 mm/h): {rain_count:,}枚', alpha=0.8)
            plt.axvline(x=1.0, color='orange', linestyle='--', linewidth=1.5,
                       label=f'≥1.0 mm/h: {np.sum(rain_values >= 1.0):,}枚', alpha=0.8)
            
            plt.xlabel('降雨強度 (mm/h)', fontsize=14, fontweight='bold')
            plt.ylabel('画像枚数', fontsize=14, fontweight='bold')
            title_nz = f'降雨データ分布（0mm/h除外） - 9ポイントの{"平均値" if USE_AVERAGE else "最大値"}'
            plt.title(title_nz, fontsize=16, fontweight='bold', pad=20)
            plt.legend(fontsize=12, loc='upper right')
            plt.grid(True, alpha=0.3, linestyle=':', linewidth=0.5)
            plt.xlim(0, MAX_RAIN_VALUE)
            
            ax_nz = plt.gca()
            ax_nz.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))
            
            stats_text_nz = f'非ゼロデータ数: {len(nonzero_values):,}行\n'
            stats_text_nz += f'平均値: {nonzero_values.mean():.3f} mm/h\n'
            stats_text_nz += f'中央値: {np.median(nonzero_values):.3f} mm/h\n'
            stats_text_nz += f'最大値: {nonzero_values.max():.3f} mm/h'
            
            plt.text(0.98, 0.97, stats_text_nz,
                    transform=ax_nz.transAxes,
                    fontsize=11,
                    verticalalignment='top',
                    horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            plt.tight_layout()
            
            output_nonzero = OUTPUT_PATH.parent / f"rain_histogram_{'avg' if USE_AVERAGE else 'max'}_nonzero.png"
            plt.savefig(output_nonzero, dpi=300, bbox_inches='tight')
            print(f"✓ ヒストグラム保存完了（0除外）: {output_nonzero}")
    
    print("\n処理完了！")


if __name__ == "__main__":
    main()

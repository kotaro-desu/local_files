# -*- coding: utf-8 -*-
"""
Streamlitアプリケーション
インタラクティブな混同行列を表示し、指定したIDの画像を
モデル間で比較するための分析ツール。
"""
import streamlit as st
import pandas as pd
import os
import glob
from PIL import Image
import re
import plotly.graph_objects as go
import numpy as np

# --- 定数設定 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JAXA_DIR = os.path.join(BASE_DIR, "jaxa")

# 入力ファイルパス
LOCATION_CSV_PATH = os.path.join(BASE_DIR, "location_classification.csv")
VIT_RESULTS_CSV_PATH = os.path.join(JAXA_DIR, "vit", "classification_results.csv")
EFF_RESULTS_CSV_PATH = os.path.join(JAXA_DIR, "efficientnet", "classification_results_tf.csv")

# 画像が保存されているディレクトリ
VIT_IMAGE_DIR = os.path.join(JAXA_DIR, "vit", "gradcam_visualizations")
EFF_IMAGE_DIR = os.path.join(JAXA_DIR, "efficientnet", "gradcam_visualizations")

# JAXAモデルの雨レベルのクラス定義
RAIN_LABELS = [f"レベル {i}" for i in range(1, 8)]
RAIN_CLASSES = list(range(1, 8))
# ★★★ 修正箇所: フィルター用の選択肢を追加 ★★★
LOCATIONS_WITH_ALL = ["全て", "宜野湾", "本部", "宮古"]

# --- データ処理関数 ---

@st.cache_data
def load_and_merge_data():
    """3つのCSVを読み込み、sample_idをキーとして結合・前処理する"""
    try:
        location_df = pd.read_csv(LOCATION_CSV_PATH)
        vit_results_df = pd.read_csv(VIT_RESULTS_CSV_PATH)
        eff_results_df = pd.read_csv(EFF_RESULTS_CSV_PATH)
    except FileNotFoundError as e:
        st.error(f"エラー: CSVファイルが見つかりません。パスを確認してください。 -> {e}")
        return None

    location_mapping_df = location_df[['sample_id', 'location']].drop_duplicates(subset='sample_id', keep='last')
    vit_merged = pd.merge(location_mapping_df, vit_results_df, on='sample_id', how='inner')
    vit_merged['model_type'] = 'vit'
    eff_merged = pd.merge(location_mapping_df, eff_results_df, on='sample_id', how='inner')
    eff_merged['model_type'] = 'efficientnet'
    combined_df = pd.concat([vit_merged, eff_merged], ignore_index=True)
    rain_data_df = combined_df[combined_df['true_level'] != 0].copy()
    return rain_data_df

@st.cache_data
def build_image_path_map():
    """sample_idから画像ファイルパスへのマッピングを事前に作成する"""
    path_map = {'vit': {}, 'efficientnet': {}}
    def get_id(filename):
        match = re.search(r'sample_(\d+)_', filename)
        return int(match.group(1)) if match else -1
    for model_type, directory in [('vit', VIT_IMAGE_DIR), ('efficientnet', EFF_IMAGE_DIR)]:
        if os.path.isdir(directory):
            for f in glob.glob(os.path.join(directory, "*.png")):
                sample_id = get_id(os.path.basename(f))
                if sample_id != -1:
                    path_map[model_type][sample_id] = f
    return path_map

# --- プロット関数 ---

def create_interactive_cm(df, title, selected_true_level=None, selected_pred_level=None):
    """Plotlyを使ってインタラクティブな混同行列を生成する"""
    z = np.zeros((len(RAIN_CLASSES), len(RAIN_CLASSES)), dtype=int)
    hover_text = [['' for _ in RAIN_CLASSES] for _ in RAIN_CLASSES]
    
    for _, row in df.iterrows():
        true_idx = row['true_level'] - 1
        pred_idx = row['predicted_level'] - 1
        if 0 <= true_idx < len(RAIN_CLASSES) and 0 <= pred_idx < len(RAIN_CLASSES):
            z[true_idx, pred_idx] += 1
            if hover_text[true_idx][pred_idx] == '':
                hover_text[true_idx][pred_idx] = 'IDs:<br>'
            if len(hover_text[true_idx][pred_idx]) < 1000:
                 hover_text[true_idx][pred_idx] += f"{row['sample_id']}, "

    fig = go.Figure(data=go.Heatmap(
        z=z, x=RAIN_LABELS, y=RAIN_LABELS, hoverongaps=False, text=z,
        texttemplate="%{text}", hovertext=hover_text,
        hovertemplate='<b>正解: %{y}</b><br><b>予測: %{x}</b><br>データ数: %{z}<br>%{hovertext}<extra></extra>',
        colorscale='Blues'
    ))
    
    if selected_true_level is not None and selected_pred_level is not None:
        true_idx = selected_true_level - 1
        pred_idx = selected_pred_level - 1
        fig.add_shape(
            type="rect", xref="x", yref="y",
            x0=pred_idx - 0.5, y0=true_idx - 0.5,
            x1=pred_idx + 0.5, y1=true_idx + 0.5,
            line=dict(color="Red", width=4)
        )

    fig.update_layout(title=title, xaxis_title="予測ラベル", yaxis_title="正解ラベル", yaxis=dict(autorange="reversed"))
    return fig

# --- UIコンポーネント ---

def display_image_details(sample_id, df, image_path_map):
    """指定されたIDの画像と情報を表示する"""
    st.markdown("---")
    st.subheader(f"画像比較 (Sample ID: {sample_id})")
    
    col1, col2, col3 = st.columns(3)
    
    vit_path = image_path_map['vit'].get(sample_id)
    eff_path = image_path_map['efficientnet'].get(sample_id)
    
    with col1:
        st.header("元画像")
        path_for_original = vit_path if vit_path else eff_path
        if path_for_original:
            try:
                composite_image = Image.open(path_for_original)
                original_image_cropped = composite_image.crop((0, 0, composite_image.width // 3, composite_image.height))
                st.image(original_image_cropped, use_container_width=True)
            except Exception as e:
                st.error(f"元画像の表示エラー: {e}")
        else:
            st.warning("元画像が見つかりません。")

    with col2:
        st.header("ViT (可視化)")
        vit_data = df[(df['sample_id'] == sample_id) & (df['model_type'] == 'vit')]
        if vit_path and not vit_data.empty:
            try:
                composite_image = Image.open(vit_path)
                overlay_image_cropped = composite_image.crop((composite_image.width * 2 // 3, 0, composite_image.width, composite_image.height))
                st.image(overlay_image_cropped, use_container_width=True)
                true_val = vit_data.iloc[0]['true_level']
                pred_val = vit_data.iloc[0]['predicted_level']
                st.metric(label="正解レベル", value=f"レベル {true_val}")
                st.metric(label="予測レベル", value=f"レベル {pred_val}", delta=int(pred_val - true_val))
            except Exception as e:
                st.error(f"ViT(可視化)の表示エラー: {e}")
        else:
            st.warning("ViTのデータが見つかりません。")

    with col3:
        st.header("EfficientNet (可視化)")
        eff_data = df[(df['sample_id'] == sample_id) & (df['model_type'] == 'efficientnet')]
        if eff_path and not eff_data.empty:
            try:
                composite_image = Image.open(eff_path)
                overlay_image_cropped = composite_image.crop((composite_image.width * 2 // 3, 0, composite_image.width, composite_image.height))
                st.image(overlay_image_cropped, use_container_width=True)
                true_val = eff_data.iloc[0]['true_level']
                pred_val = eff_data.iloc[0]['predicted_level']
                st.metric(label="正解レベル", value=f"レベル {true_val}")
                st.metric(label="予測レベル", value=f"レベル {pred_val}", delta=int(pred_val - true_val))
            except Exception as e:
                st.error(f"EfficientNet(可視化)の表示エラー: {e}")
        else:
            st.warning("EfficientNetのデータが見つかりません。")

# --- Streamlit アプリケーション本体 ---

st.set_page_config(layout="wide")
st.title("インタラクティブ混同行列 分析ツール")

# データのロード
all_rain_data = load_and_merge_data()
image_paths = build_image_path_map()

# --- ★★★ 修正箇所: サイドバーに場所フィルターを追加 ★★★ ---
st.sidebar.header("フィルター")
selected_location_filter = st.sidebar.selectbox(
    "場所で絞り込み",
    options=LOCATIONS_WITH_ALL,
    key="location_filter"
)

# --- フィルターされたデータの準備 ---
if all_rain_data is not None:
    if selected_location_filter != "全て":
        filtered_rain_data = all_rain_data[all_rain_data['location'] == selected_location_filter]
    else:
        filtered_rain_data = all_rain_data
    
    # --- セル選択UI ---
    st.markdown("---")
    st.subheader("特定セルの画像分析")
    st.info("分析したいセルに対応する「モデル」「正解レベル」「予測レベル」を選択してください。")

    selector_cols = st.columns(4)
    with selector_cols[0]:
        selected_model = st.selectbox("モデルを選択", options=["vit", "efficientnet"], format_func=lambda x: x.upper(), key="model_selector")
    with selector_cols[1]:
        true_level_selected = st.selectbox("正解レベルを選択", options=RAIN_CLASSES, format_func=lambda x: f"レベル {x}", key="true_level_selector")
    with selector_cols[2]:
        pred_level_selected = st.selectbox("予測レベルを選択", options=RAIN_CLASSES, format_func=lambda x: f"レベル {x}", key="pred_level_selector")

    # --- 混同行列の表示 (フィルターされたデータを使用) ---
    vit_data_to_plot = filtered_rain_data[filtered_rain_data['model_type'] == 'vit']
    eff_data_to_plot = filtered_rain_data[filtered_rain_data['model_type'] == 'efficientnet']

    # ID選択とハイライトのための座標決定
    target_data = filtered_rain_data[
        (filtered_rain_data['model_type'] == selected_model) &
        (filtered_rain_data['true_level'] == true_level_selected) &
        (filtered_rain_data['predicted_level'] == pred_level_selected)
    ]
    id_list = sorted(target_data['sample_id'].unique().tolist())

    with selector_cols[3]:
        if id_list:
            selected_id = st.selectbox("このセルの画像IDを選択", options=id_list, key="id_selector")
        else:
            st.warning("該当なし")
            selected_id = None
            
    vit_highlight_coords = None
    eff_highlight_coords = None
    if selected_id is not None:
        vit_row = filtered_rain_data[(filtered_rain_data['sample_id'] == selected_id) & (filtered_rain_data['model_type'] == 'vit')]
        if not vit_row.empty:
            vit_highlight_coords = {'true': vit_row.iloc[0]['true_level'], 'pred': vit_row.iloc[0]['predicted_level']}
        eff_row = filtered_rain_data[(filtered_rain_data['sample_id'] == selected_id) & (filtered_rain_data['model_type'] == 'efficientnet')]
        if not eff_row.empty:
            eff_highlight_coords = {'true': eff_row.iloc[0]['true_level'], 'pred': eff_row.iloc[0]['predicted_level']}

    # グラフ描画
    col1, col2 = st.columns(2)
    with col1:
        fig_vit = create_interactive_cm(vit_data_to_plot, "ViT 混同行列 (雨天時)",
            selected_true_level=vit_highlight_coords['true'] if vit_highlight_coords else None,
            selected_pred_level=vit_highlight_coords['pred'] if vit_highlight_coords else None)
        st.plotly_chart(fig_vit, use_container_width=True)
    with col2:
        fig_eff = create_interactive_cm(eff_data_to_plot, "EfficientNet 混同行列 (雨天時)",
            selected_true_level=eff_highlight_coords['true'] if eff_highlight_coords else None,
            selected_pred_level=eff_highlight_coords['pred'] if eff_highlight_coords else None)
        st.plotly_chart(fig_eff, use_container_width=True)

    # --- 画像表示 ---
    if selected_id is not None:
        # 画像表示にはフィルターされていない全データを使用する
        display_image_details(selected_id, all_rain_data, image_paths)

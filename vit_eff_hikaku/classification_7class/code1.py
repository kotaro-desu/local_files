# -*- coding: utf-8 -*-
"""
Streamlitアプリケーション
ViTまたはEfficientNetの元画像を表示し、
ユーザーがその画像の撮影場所（宜野湾、本部、宮古）を分類し、
結果をCSVファイルに保存するためのツール。
"""
import streamlit as st
import pandas as pd
import os
import glob
from PIL import Image
import re # ファイル名からIDを抽出するために正規表現ライブラリをインポート

# --- 定数設定 ---
# このスクリプトが存在するディレクトリを基準とする
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JAXA_DIR = os.path.join(BASE_DIR, "jaxa")
OUTPUT_CSV_PATH = os.path.join(BASE_DIR, "location_classification.csv")
LOCATIONS = ["宜野湾", "本部", "宮古", "未分類"]
# ★★★ 修正箇所 ★★★
# CSVの列名を定義
CSV_COLUMNS = ["sample_id", "image_filename", "model_type", "location"]


# --- 関数の定義 ---

@st.cache_data
def get_image_files(model_type):
    """指定されたモデルタイプの画像ファイルリストを取得する"""
    image_dir = os.path.join(JAXA_DIR, model_type, "gradcam_visualizations")
    if not os.path.isdir(image_dir):
        st.error(f"画像ディレクトリが見つかりません: {image_dir}")
        return []
    return sorted(glob.glob(os.path.join(image_dir, "*.png")))

def load_classification_data():
    """分類結果を保存したCSVファイルを読み込む。なければ新しいDataFrameを作成する。"""
    if os.path.exists(OUTPUT_CSV_PATH):
        try:
            df = pd.read_csv(OUTPUT_CSV_PATH)
            # 互換性のために、古いCSVにsample_idがなければ追加する
            if 'sample_id' not in df.columns:
                df.insert(0, 'sample_id', -1) # とりあえず-1で埋める
            return df
        except Exception as e:
            st.error(f"CSVファイルの読み込みに失敗しました: {e}")
            return pd.DataFrame(columns=CSV_COLUMNS)
    else:
        return pd.DataFrame(columns=CSV_COLUMNS)

# ★★★ 修正箇所 ★★★
def get_sample_id_from_filename(filename):
    """ファイル名からsample_idを抽出する (例: sample_00123_... -> 123)"""
    match = re.search(r'sample_(\d+)_', filename)
    if match:
        return int(match.group(1))
    return -1 # 見つからなかった場合

def save_and_advance(image_filename, model_type, location):
    """分類結果を保存し、次の画像へ進む"""
    df = st.session_state.classifications_df
    sample_id = get_sample_id_from_filename(image_filename)

    # 既存のレコードがあるか確認
    existing_entry = df[(df['image_filename'] == image_filename) & (df['model_type'] == model_type)]

    if not existing_entry.empty:
        # 既存のエントリを更新
        df.loc[existing_entry.index, 'location'] = location
        df.loc[existing_entry.index, 'sample_id'] = sample_id # sample_idも更新
    else:
        # 新しいエントリを追加
        new_entry = pd.DataFrame([{
            "sample_id": sample_id,
            "image_filename": image_filename,
            "model_type": model_type,
            "location": location
        }])
        df = pd.concat([df, new_entry], ignore_index=True)
    
    # sample_idでソートしてから保存
    df = df.sort_values(by="sample_id").reset_index(drop=True)
    df.to_csv(OUTPUT_CSV_PATH, index=False)
    st.session_state.classifications_df = df
    
    # 次の画像へ
    st.session_state.current_index += 1
    st.rerun()


# --- Streamlit アプリケーションのUI ---

st.set_page_config(layout="wide")
st.title("降雨画像の撮影場所 分類ツール")

# --- セッションステートの初期化 ---
if 'current_index' not in st.session_state:
    st.session_state.current_index = 0
if 'classifications_df' not in st.session_state:
    st.session_state.classifications_df = load_classification_data()

# --- サイドバー ---
st.sidebar.header("設定")
selected_model = st.sidebar.radio(
    "表示するモデルを選択してください:",
    ("vit", "efficientnet"),
    key="model_selector"
)

image_files = get_image_files(selected_model)

# --- メイン画面 ---
if not image_files:
    st.warning(f"「{selected_model}」モデルの画像が見つかりません。ディレクトリ構造を確認してください。")
    st.code(f"期待されるパス: {os.path.join(JAXA_DIR, selected_model, 'gradcam_visualizations')}")
else:
    # インデックスが範囲外になった場合の処理
    if st.session_state.current_index >= len(image_files):
        st.session_state.current_index = 0
    if st.session_state.current_index < 0:
        st.session_state.current_index = len(image_files) - 1

    current_image_path = image_files[st.session_state.current_index]
    current_image_filename = os.path.basename(current_image_path)
    
    # 画面を2つのカラムに分割 (左:画像, 右:分類)
    col_image, col_classify = st.columns([2, 1]) # 画像エリアを2倍の幅に

    with col_image:
        # --- 画像表示エリア ---
        try:
            composite_image = Image.open(current_image_path)
            width, height = composite_image.size
            crop_width = width // 3
            original_image_cropped = composite_image.crop((0, 0, crop_width, height))
            st.image(original_image_cropped, use_container_width=True)
        except Exception as e:
            st.error(f"画像の読み込みまたは切り出しに失敗しました: {e}")
            st.image(current_image_path, use_container_width=True)
        
        # 画像の下に情報を表示
        st.write(f"画像 {st.session_state.current_index + 1} / {len(image_files)}")
        st.code(current_image_filename)
            
    with col_classify:
        # --- 分類エリア ---
        st.subheader("撮影場所を選択")

        # 現在の画像の分類状況を表示
        existing_entry = st.session_state.classifications_df[
            (st.session_state.classifications_df['image_filename'] == current_image_filename) &
            (st.session_state.classifications_df['model_type'] == selected_model)
        ]
        
        if not existing_entry.empty:
            current_location = existing_entry.iloc[0]['location']
            st.info(f"この画像は「{current_location}」として分類済みです。")
        
        st.markdown("ボタンを押すと保存して次の画像に進みます。")

        # ボタンを2x2のグリッドで表示
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            if st.button("宜野湾", use_container_width=True):
                save_and_advance(current_image_filename, selected_model, "宜野湾")
            
            if st.button("宮古", use_container_width=True):
                save_and_advance(current_image_filename, selected_model, "宮古")

        with b_col2:
            if st.button("本部", use_container_width=True):
                save_and_advance(current_image_filename, selected_model, "本部")

            if st.button("未分類", use_container_width=True, type="secondary"):
                save_and_advance(current_image_filename, selected_model, "未分類")

    # --- 操作エリア (カラムの下に配置) ---
    st.markdown("---")
    nav_col1, nav_col2, nav_col3 = st.columns([1, 5, 1])

    with nav_col1:
        if st.button("<< 前の画像", use_container_width=True):
            st.session_state.current_index -= 1
            st.rerun()

    with nav_col3:
        if st.button("次の画像 >>", use_container_width=True):
            st.session_state.current_index += 1
            st.rerun()


# --- 現在の分類状況を表示 ---
st.sidebar.markdown("---")
st.sidebar.header("現在の分類状況")
if st.session_state.classifications_df.empty:
    st.sidebar.write("まだ分類された画像はありません。")
else:
    # 表示する前にsample_idでソート
    display_df = st.session_state.classifications_df.sort_values(by="sample_id").reset_index(drop=True)
    st.sidebar.dataframe(display_df)
    
    # CSVダウンロードボタン
    @st.cache_data
    def convert_df_to_csv(df):
        # ダウンロードするCSVもソートされたものを渡す
        return df.sort_values(by="sample_id").to_csv(index=False).encode('utf-8')

    csv_data = convert_df_to_csv(st.session_state.classifications_df)
    st.sidebar.download_button(
        label="分類結果をCSVでダウンロード",
        data=csv_data,
        file_name="location_classification.csv",
        mime="text/csv",
    )

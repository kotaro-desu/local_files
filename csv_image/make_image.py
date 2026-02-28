import os
import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image
import re

# パスの設定
csv_path = "error_calc_data.csv"  # 元のCSVファイル
image_base_path = "/home/user/Downloads/2値+7値/"  # 画像が保存されているディレクトリ
output_excel_path = "output_jaxa.xlsx"  # 出力するExcelファイル

# CSVファイルを読み込む
df = pd.read_csv(csv_path)

# `type`が`jaxa`の行のみを抽出
jaxa_df = df[df["type"] == "jaxa"].copy()

# 画像列を追加
jaxa_df["image"] = ""

# Workbook作成
wb = Workbook()
ws = wb.active

# ヘッダーをExcelに書き込む
ws.append(jaxa_df.columns.tolist())

# データをExcelに書き込む
current_row = 2  # データ行は2行目からスタート
for index, row in jaxa_df.iterrows():
    image_path = None  # 初期化

    # 対応する画像ファイルを検索
    for dir_name in os.listdir(image_base_path):
        dir_path = os.path.join(image_base_path, dir_name)
        if os.path.isdir(dir_path):
            # ディレクトリ内の画像を検索
            for file_name in os.listdir(dir_path):
                if file_name.endswith(".png"):
                    # ファイル名からimageNum_の後の番号を抽出
                    match = re.search(r"imageNum_(\d+)", file_name)
                    if match:
                        image_num = int(match.group(1))  # 抽出した番号を数値に変換
                        # `image_id`と比較
                        if image_num == int(row["image_id"]):
                            image_path = os.path.join(dir_path, file_name)
                            break
            if image_path:
                break

    # 画像パスが見つかった場合、データに追加
    row["image"] = image_path if image_path else ""
    ws.append(row.tolist())  # データ行をExcelに追加

    # 画像をセルに挿入（画像はパスのセルの上に挿入）
    if image_path:
        img = Image(image_path)
        cell_position = f"H{current_row}"  # H列に画像を挿入
        ws.add_image(img, cell_position)

        # セルの高さを画像に合わせて調整
        img_width, img_height = img.width, img.height
        ws.row_dimensions[current_row].height = img_height * 0.75  # Excelの高さ調整

    current_row += 1  # 次のデータ行へ進む

# Excelファイルとして保存
wb.save(output_excel_path)

print(f"データが正常に保存されました: {output_excel_path}")
import requests
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import json
from pathlib import Path
import csv
import os
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

model_id = "IDEA-Research/grounding-dino-base"
device = "cuda"

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

# 出力ディレクトリを作成
os.makedirs("one-2sec/json", exist_ok=True)
os.makedirs("one-2sec/image", exist_ok=True)

# 色のランダム生成用関数
def get_random_color():
    return (
        random.randint(0, 255),
        random.randint(0, 255),
        random.randint(0, 255)
    )

with open("label_name_schema.csv","r") as f:
    reader = csv.reader(f)
    for label in reader:
        image_path = label.pop(0)

        image = Image.open(image_path)
        # Check for cats and remote controls
        text_labels = label

        inputs = processor(images=image, text=text_labels, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)

        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=0.1,
            text_threshold=0.1,
            target_sizes=[image.size[::-1]]
        )
        result = results[0]

        # result は HuggingFace の pipeline から得られた dict
        #   result["boxes"]  : Tensor[N,4]
        #   result["scores"] : Tensor[N]
        #   result["labels"] : List[str]

        sorted_detections = sorted(
            zip(result["boxes"], result["scores"], result["labels"]),
            key=lambda t: t[1],      # score で降順
            reverse=True
        )
        
        sorted_numbered = {
            str(i + 1): {
                "box": box.tolist(),        # [x1, y1, x2, y2]
                "score": float(score),      # 0.0–1.0
                "label": label              # 文字列ラベル
            }
            for i, (box, score, label) in enumerate(sorted_detections)
        }
        
        filename = os.path.splitext(os.path.basename(image_path))[0]

        # ---- 1) バウンディングボックスを描画した画像の保存 ----
        # 画像をコピーして描画用に準備
        image_with_boxes = image.copy()
        draw = ImageDraw.Draw(image_with_boxes)
        
        # 各検出に対してバウンディングボックスを描画
        for i, (box, score, label) in enumerate(sorted_detections):
            # ボックス座標を取得
            x1, y1, x2, y2 = box.tolist()
            
            # ランダムな色を生成
            color = get_random_color()
            
            # バウンディングボックスを描画
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # ラベルとスコアのテキスト
            text = f"{i+1}: {label} ({score:.2f})"
            
            # テキスト背景を描画
            text_bbox = draw.textbbox((x1, y1-20), text)
            draw.rectangle(text_bbox, fill=color)
            
            # テキストを描画
            draw.text((x1, y1-20), text, fill="white")
        
        # 画像を保存
        img_out_path = Path(f"one-2sec/image/{filename}_with_boxes.jpg")
        image_with_boxes.save(img_out_path)
        
        # ---- 2) JSON に書き出し ----
        json_out_path = Path(f"one-2sec/json/{filename}.json")
        
        with json_out_path.open("w", encoding="utf-8") as h:
            json.dump(sorted_numbered, h, ensure_ascii=False, indent=2)

        print(f"Processed {filename}: Found {len(sorted_numbered)} detections")
        print(f"- JSON saved to {json_out_path}")
        print(f"- Image with boxes saved to {img_out_path}")
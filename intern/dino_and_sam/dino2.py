import requests
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import json
from pathlib import Path
import csv
import os
import random

model_id = "IDEA-Research/grounding-dino-base"
device = "cuda"

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

# 出力ディレクトリを作成
os.makedirs("multiple-2sec/json", exist_ok=True)
os.makedirs("multiple-2sec/image", exist_ok=True)

# 色のランダム生成用関数
def get_random_color():
    return (
        random.randint(0, 255),
        random.randint(0, 255),
        random.randint(0, 255)
    )

with open("label_name.csv","r") as h:
    reader = csv.reader(h)
    for labels in reader:
        image_path = labels.pop(0)

        image = Image.open(image_path).convert("RGB")

        # --- 2. ラベル一覧 ---
        text_labels = labels

        # --- 3. 各ラベルごとに検出 & 全スコアを収集 ---
        all_detections = []
        for label in text_labels:
            inputs = processor(
                images=image,
                text=[label],
                return_tensors="pt"
            ).to(device)

            with torch.no_grad():
                outputs = model(**inputs)

            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.1,
                text_threshold=0.1,
                target_sizes=[image.size[::-1]]
            )
            res = results[0]

            for box, score in zip(res["boxes"], res["scores"]):
                all_detections.append({
                    "label": label,
                    "box": box.tolist(),
                    "score": float(score)
                })

        # --- 4. スコア降順でソート ---
        sorted_detections = sorted(all_detections, key=lambda d: d["score"], reverse=True)
        
        # --- 5. 画像にバウンディングボックスを描画 ---
        filename = os.path.splitext(os.path.basename(image_path))[0]
        
        # 画像をコピーして描画用に準備
        image_with_boxes = image.copy()
        draw = ImageDraw.Draw(image_with_boxes)
        
        # 各検出に対してバウンディングボックスを描画
        for i, detection in enumerate(sorted_detections):
            # ボックス座標を取得
            x1, y1, x2, y2 = detection["box"]
            label = detection["label"]
            score = detection["score"]
            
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
        img_out_path = Path(f"multiple-2sec/image/{filename}_with_boxes.jpg")
        image_with_boxes.save(img_out_path)
        
        # --- 6. JSON出力 ---
        post_sort = {str(i+1): det for i, det in enumerate(sorted_detections)}
        json_out_path = Path(f"multiple-2sec/json/{filename}.json")
        json_out_path.parent.mkdir(exist_ok=True, parents=True)
        
        with json_out_path.open("w", encoding="utf-8") as f:
            json.dump(post_sort, f, ensure_ascii=False, indent=2)

        print(f"Processed {filename}: Found {len(post_sort)} detections")
        print(f"- JSON saved to {json_out_path}")
        print(f"- Image with boxes saved to {img_out_path}")
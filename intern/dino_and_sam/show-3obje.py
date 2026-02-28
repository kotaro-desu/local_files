import json
import random
from pathlib import Path
from PIL import Image, ImageDraw

def compute_iou(box1, box2):
    """
    Compute Intersection over Union (IoU) of two bounding boxes.
    box format: [x1, y1, x2, y2]
    """
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2
    xi1 = max(x1, x1_p)
    yi1 = max(y1, y1_p)
    xi2 = min(x2, x2_p)
    yi2 = min(y2, y2_p)
    iw = max(0, xi2 - xi1)
    ih = max(0, yi2 - yi1)
    intersection = iw * ih
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2_p - x1_p) * (y2_p - y1_p)
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0

def select_top_detections(detections, max_area=100000, iou_thresh=0.5, top_k=10):
    """
    Select top-k detections by score, applying filters:
      - area <= max_area
      - IoU <= iou_thresh with previously selected
      - unique labels
    """
    detections = sorted(detections, key=lambda x: x["score"], reverse=True)
    selected = []
    for det in detections:
        box = det["box"]
        area = (box[2] - box[0]) * (box[3] - box[1])
        if area > max_area:
            continue
        if any(compute_iou(box, sel["box"]) > iou_thresh for sel in selected):
            continue
        if det["label"] in {sel["label"] for sel in selected}:
            continue
        selected.append(det)
        if len(selected) == top_k:
            break
    return selected

def draw_boxes(image: Image.Image, detections: list, save_path: Path):
    """
    Draw bounding boxes and labels on the given image and save to save_path.
    """
    draw = ImageDraw.Draw(image)
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label, score = det["label"], det["score"]
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, y1), f"{label} {score:.2f}", fill="blue")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path)
    print(f"Saved: {save_path}")

def main():
    json_dir = Path("multiple-2sec/json")
    img_dir  = Path("未使用画像")
    out_img_top10 = Path("multi-output-100000-sec/top10")
    out_img_rand  = Path("multi-output-100000-sec/random3")
    out_json_top10 = Path("multi-output-100000-sec/top10-json")

    # 出力ディレクトリを事前に作成
    out_img_top10.mkdir(parents=True, exist_ok=True)
    out_img_rand.mkdir(parents=True, exist_ok=True)
    out_json_top10.mkdir(parents=True, exist_ok=True)

    # Collect matching stems
    json_stems = {p.stem for p in json_dir.glob("*.json")}
    img_stems  = {p.stem for p in img_dir.glob("*.*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"]}
    stems = json_stems & img_stems

    for stem in stems:
        json_path = json_dir / f"{stem}.json"
        img_path  = next(img_dir.glob(f"{stem}.*"))

        # Load detections for this image
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        detections = [{
            "label": det["label"],
            "box":   det["box"],
            "score": det["score"]
        } for det in data.values()]

        # --- ここで top10 を選別 ---
        top10 = select_top_detections(detections)
        if not top10:
            print(f"No valid detections for {stem}")
            continue

        # --- 追記：top10 を JSON として保存 ---
        out_file = out_json_top10 / f"{stem}_top10.json"
        with out_file.open("w", encoding="utf-8") as jf:
            # ensure_ascii=False で日本語ラベルも文字化けせず、
            # indent=2 で可読性のある整形出力になります
            json.dump(top10, jf, ensure_ascii=False, indent=2)
        print(f"Saved JSON: {out_file}")

        # 以下は元の画像描画処理
        img_orig = Image.open(img_path).convert("RGB")
        draw_boxes(img_orig.copy(), top10, out_img_top10 / f"{stem}_top10.png")

        # ランダムに3つ抽出して描画
        sample_n = min(3, len(top10))
        random3  = random.sample(top10, sample_n)
        img_rand = Image.open(img_path).convert("RGB")
        draw_boxes(img_rand.copy(), random3, out_img_rand / f"{stem}_random3.png")

if __name__ == "__main__":
    main()

# === select_and_save_json.py ===
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw


def compute_bbox_manhattan(box1, box2):
    """
    Compute Manhattan distance between two axis-aligned bounding boxes' edges:
    Distance = dx + dy, where
    dx = max(box2.x1 - box1.x2, box1.x1 - box2.x2, 0)
    dy = max(box2.y1 - box1.y2, box1.y1 - box2.y2, 0)
    """
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2
    dx = max(x1_p - x2, x1 - x2_p, 0)
    dy = max(y1_p - y2, y1 - y2_p, 0)
    return dx + dy


def select_top_detections(detections, image_size, top_k=10, dist_thresh=15):
    """
    Select up to top_k detections using custom rules:
      1. Discard if box area >= 1/4 of image area
      2. Discard if label duplicates any already selected
      3. Discard if Manhattan distance between box edges <= dist_thresh px
      4. Otherwise include until top_k reached

    detections assumed to be already sorted by score descending
    """
    width, height = image_size
    area_thresh = (width * height) / 4
    selected = []

    for det in detections:
        x1, y1, x2, y2 = det['box']
        area = (x2 - x1) * (y2 - y1)

        # 1. discard if too large
        if area >= area_thresh:
            continue

        # 2. discard duplicate labels
        if any(sel['label'] == det['label'] for sel in selected):
            continue

        # 3. discard if too close to any selected by edge Manhattan distance
        too_close = False
        for sel in selected:
            if compute_bbox_manhattan(det['box'], sel['box']) <= dist_thresh:
                too_close = True
                break
        if too_close:
            continue

        # 4. include
        selected.append(det)
        if len(selected) >= top_k:
            break

    return selected


def draw_boxes(image, detections, save_path):
    draw = ImageDraw.Draw(image)
    for det in detections:
        x1, y1, x2, y2 = det['box']
        draw.rectangle([x1, y1, x2, y2], outline='red', width=2)
        draw.text((x1, y1), f"{det['label']} {det['score']:.2f}", fill='blue')
    save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path)
    print(f"Saved: {save_path}")


def main():
    json_dir = Path('multiple-2sec/json')
    img_dir  = Path('未使用画像')

    stems = {p.stem for p in json_dir.glob('*.json')} & {p.stem for p in img_dir.glob('*.*')}

    # Prepare output dirs
    top10_img_dir    = Path('multi-output-sec/top10')
    top10_json_dir   = Path('multi-output-sec/top10_json')
    random3_img_dir  = Path('multi-output-sec/random3')
    random3_json_dir = Path('multi-output-sec/random3_json')
    for d in [top10_img_dir, top10_json_dir, random3_img_dir, random3_json_dir]:
        d.mkdir(parents=True, exist_ok=True)

    for stem in stems:
        # Load image and detection json
        img_path = next(img_dir.glob(f"{stem}.*"))
        img = Image.open(img_path).convert('RGB')
        width, height = img.size

        data = json.load(open(json_dir / f"{stem}.json", encoding='utf-8'))
        detections = [{'label': v['label'], 'box': v['box'], 'score': v['score']} for v in data.values()]

        # Select top10 with new logic
        top10 = select_top_detections(detections, (width, height), top_k=10)
        if not top10:
            continue

        # Save top10 JSON
        top10_out = {str(i+1): det for i, det in enumerate(top10)}
        top10_path = top10_json_dir / f"{stem}_top10.json"
        with open(top10_path, 'w', encoding='utf-8') as jf:
            json.dump(top10_out, jf, ensure_ascii=False, indent=2)
        print(f"Saved top10 JSON: {top10_path}")

        # Draw and save top10 image
        draw_boxes(img.copy(), top10, top10_img_dir / f"{stem}_top10.png")

if __name__ == '__main__':
    main()

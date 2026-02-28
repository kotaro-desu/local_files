# --- gemini_crop_and_segment.py ---
import os
import base64
import json
import time
from io import BytesIO
from PIL import Image, ImageDraw
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import requests

# ─────────── 設定 ───────────
API_KEY = "YOUR_GEMINI_API_KEY_HERE"
model_name = "flash" # 'pro' or 'flash'
if model_name == "pro":
    SEG_MODEL = "gemini-2.5-pro-preview-05-06"
else:
    SEG_MODEL = "gemini-2.5-flash-preview-04-17"

IMAGE_DIR = "未使用画像"
NUM_IMAGES = 10
OUTPUT_BASE = "gemini_output"
MAX_ATTEMPTS = 5
ALPHA = 128
# ─────────────────────────────

# セッション構築（リトライ付き）
session = requests.Session()
retry = Retry(total=3, backoff_factor=1,
              status_forcelist=[500,502,503,504], allowed_methods=["POST"])
adapter = HTTPAdapter(max_retries=retry)
session.mount("https://", adapter)
session.mount("http://", adapter)

# セグメンテーション用プロンプトテンプレート
seg_prompt_template = (
    "Output a JSON list of segmentation masks where each entry contains the 2D "
    "bounding box in the key \"box_2d\", the segmentation mask in key \"mask\", and "
    "the text label in the key \"label\". Use descriptive labels. "
    "Given the cropped image of the object labeled '{label}', give the segmentation mask for that object."
)

# API呼び出し
def call_segmentation(img_b64, label):
    prompt = seg_prompt_template.format(label=label)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{SEG_MODEL}:generateContent?key={API_KEY}"
    payload = {"contents":[{"parts":[
        {"inline_data":{"mime_type":"image/png","data":img_b64}},
        {"text":prompt}
    ]}]}
    resp = session.post(url, json=payload)
    resp.raise_for_status()
    parts = resp.json().get("candidates",[])[0].get("content",{}).get("parts",[])
    text = next((p.get("text","") for p in parts if "text" in p), "")
    start, end = text.find('['), text.rfind(']')
    if start == -1 or end == -1:
        return []
    try:
        return json.loads(text[start:end+1])
    except json.JSONDecodeError:
        return []

# クロップ→PNG bytes ヘルパー
def crop_to_bytes(crop: Image.Image) -> bytes:
    buf = BytesIO()
    crop.save(buf, format='PNG')
    return buf.getvalue()

# マスク文字列から正しく base64 部分を抽出	
def normalize_b64(raw_mask: str) -> str:
    if not raw_mask:
        return ''
    # if data URI, split off header
    if ',' in raw_mask:
        _, data = raw_mask.split(',', 1)
    else:
        data = raw_mask
    # remove whitespace/newlines
    data = data.replace('\n','').replace(' ','')
    # pad to multiple of 4
    pad = (-len(data)) % 4
    return data + ('=' * pad)

# 単一画像処理
def process_image(image_path):
    name = os.path.splitext(os.path.basename(image_path))[0]
    subdir = "pro_p_process" if model_name == "pro" else "flash_p_process"
    out_dir = os.path.join(OUTPUT_BASE, name, subdir)
    os.makedirs(out_dir, exist_ok=True)

    img = Image.open(image_path).convert("RGBA")
    width, height = img.size

    # 既存の検出JSONを読み込み
    det_json_path = os.path.join(OUTPUT_BASE, name, f"{model_name}_detection.json")
    with open(det_json_path, 'r', encoding='utf-8') as jf:
        det_results = json.load(jf)

    composite = img.copy()
    draw = ImageDraw.Draw(composite)
    combined_seg = []

    # 各バウンディングボックスでクロップしセグメンテーション
    for idx, det in enumerate(det_results):
        # sanitize label for file names
        raw_label = det.get('label','')
        safe_label = ''.join(c if c.isalnum() or c in [' ', '_'] else '_' for c in raw_label).strip()
        safe_label = safe_label.replace(' ', '_')  # replace spaces with underscores
        y0, x0, y1, x1 = det.get('box_2d', [0,0,1000,1000])
        left = int(x0/1000 * width)
        upper = int(y0/1000 * height)
        right = int(x1/1000 * width)
        lower = int(y1/1000 * height)
        crop = img.crop((left, upper, right, lower))
        crop_b64 = base64.b64encode(crop_to_bytes(crop)).decode()

        # セグメンテーション呼び出し
        seg_results = []
        for attempt in range(1, MAX_ATTEMPTS+1):
            try:
                seg_results = call_segmentation(crop_b64, det.get('label',''))
                break
            except Exception:
                if attempt == MAX_ATTEMPTS:
                    raise
                time.sleep(2**attempt)

        combined_seg.append({'index': idx, 'label': det.get('label',''), 'segmentation': seg_results})

        # マスク重ね＆オーバーレイ保存
        if seg_results:
            raw = seg_results[0].get('mask','')
            data = normalize_b64(raw)
            try:
                mask_img = Image.open(BytesIO(base64.b64decode(data))).convert('L')
            except Exception as e:
                print(f"Skipping overlay for index {idx}, failed decode: {e}")
                continue
            mask_resized = mask_img.resize((right-left, lower-upper), Image.NEAREST)
            colored = Image.new('RGBA', mask_resized.size, (255,0,0,ALPHA))
            crop_overlay = crop.copy()
            crop_overlay.paste(colored, (0,0), mask_resized)
            
            # 安全なファイル名とディレクトリパスを作成
            overlay_filename = f"{idx}_{safe_label}_overlay.png"
            overlay_path = os.path.join(out_dir, overlay_filename)
            
            # ファイルを保存
            try:
                crop_overlay.save(overlay_path)
            except Exception as e:
                print(f"Error saving overlay {overlay_path}: {e}")

            composite.paste(crop_overlay, (left,upper))
            draw.rectangle([left,upper,right,lower], outline=(255,0,0), width=2)

    # 結果をまとめて保存
    combined_json_path = os.path.join(out_dir, f"{model_name}_segmentation_combined.json")
    with open(combined_json_path, 'w', encoding='utf-8') as jf:
        json.dump(combined_seg, jf, indent=2, ensure_ascii=False)

    # 合成画像保存
    composite_path = os.path.join(out_dir, f"{model_name}_composite.png")
    composite.save(composite_path)

# メイン
if __name__ == '__main__':
    files = sorted([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith((".png",".jpg",".jpeg"))])[:NUM_IMAGES]
    for img_file in files:
        process_image(os.path.join(IMAGE_DIR, img_file))
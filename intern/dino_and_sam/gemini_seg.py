# --- gemini_segmentation.py ---
import os
import base64
import requests
import json
import time
import random
from io import BytesIO
from PIL import Image, ImageDraw
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

model_name = "flash"
if model_name=="pro":
   MODEL = "gemini-2.5-pro-preview-05-06" 
else:
    MODEL = "gemini-2.5-flash-preview-04-17"

API_KEY = "YOUR_GEMINI_API_KEY_HERE"
IMAGE_DIR = "未使用画像"
NUM_IMAGES = 10                              # 処理する枚数を指定
OUTPUT_BASE = "gemini_output"   
MAX_ATTEMPTS = 5
ALPHA = 128  # 透明度 0-255

# セッション構築
session = requests.Session()
retry = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[500, 502, 503, 504],
    allowed_methods=["POST"]
)
adapter = HTTPAdapter(max_retries=retry)
session.mount("https://", adapter)
session.mount("http://", adapter)

# プロンプト定義
seg_prompt = '''
  Output a JSON list of segmentation masks where each entry contains the 2D
  bounding box in the key "box_2d", the segmentation mask in key "mask", and
  the text label in the key "label". Use descriptive labels.
'''

# Gemini API呼び出し
def call_segmentation(img_b64):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={API_KEY}"
    payload = {"contents": [{"parts": [
        {"inline_data": {"mime_type": "image/png", "data": img_b64}},
        {"text": seg_prompt}
    ]}]}
    resp = session.post(url, json=payload)
    resp.raise_for_status()
    parts = resp.json().get("candidates", [])[0].get("content", {}).get("parts", [])
    text = next((p.get("text", "") for p in parts if "text" in p), "")
    # JSON部分の抜き出し
    start = text.find('[')
    end = text.rfind(']')
    if start == -1 or end == -1 or end <= start:
        print(f"Invalid JSON response for segmentation: {text}")
        return []
    json_str = text[start:end+1]
    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"Failed to parse segmentation JSON: {e}\nResponse text: {json_str}")
        return []

# マスクデータから base64 部分を取り出すヘルパー
def extract_base64(mask_data: str) -> str:
    if not mask_data:
        return None
    key = 'base64,'
    idx = mask_data.find(key)
    if idx != -1:
        return mask_data[idx + len(key):]
    return mask_data.strip()

# 単一画像処理
def process_image(image_path):
    # 出力ディレクトリ準備
    name = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.join(OUTPUT_BASE, name)
    os.makedirs(out_dir, exist_ok=True)

    # 画像読み込み & Base64
    img = Image.open(image_path).convert("RGBA")
    width, height = img.size
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    # segmentation取得(リトライ付き)
    for i in range(1, MAX_ATTEMPTS + 1):
        try:
            seg_results = call_segmentation(img_b64)
            break
        except Exception:
            if i == MAX_ATTEMPTS:
                raise
            time.sleep(2**i)

    # JSON保存
    seg_json = f"{model_name}_segmentation.json"
    seg_json_path = os.path.join(out_dir, seg_json)
    with open(seg_json_path, 'w', encoding='utf-8') as jf:
        json.dump(seg_results, jf, indent=2, ensure_ascii=False)
    print(f"Saved {seg_json_path}")

    # オーバーレイ作成
    overlay = img.copy()
    colors = [tuple(random.randint(64, 224) for _ in range(3)) for _ in seg_results]
    draw = ImageDraw.Draw(overlay)
    for obj, color in zip(seg_results, colors):
        r, g, b = color
        rgba = (r, g, b, ALPHA)
        y0, x0, y1, x1 = obj.get('box_2d', [0, 0, 1000, 1000])
        x0_i = int(x0 / 1000 * width)
        y0_i = int(y0 / 1000 * height)
        x1_i = int(x1 / 1000 * width)
        y1_i = int(y1 / 1000 * height)

        # 画像の半分以上を覆うマスクはスキップ
        if (x1_i - x0_i) >= width / 2 and (y1_i - y0_i) >= height / 2:
            continue

        b64 = extract_base64(obj.get('mask', ''))
        if not b64:
            continue
        try:
            mask_img = Image.open(BytesIO(base64.b64decode(b64))).convert('L')
        except Exception as e:
            print(f"Failed to decode mask for {obj.get('label', '')}: {e}")
            continue
        mask_resized = mask_img.resize((x1_i - x0_i, y1_i - y0_i), Image.NEAREST)
        full_mask = Image.new('L', (width, height), 0)
        full_mask.paste(mask_resized, (x0_i, y0_i))
        color_layer = Image.new('RGBA', (width, height), rgba)
        overlay.paste(color_layer, (0, 0), full_mask)
        draw.rectangle([x0_i, y0_i, x1_i, y1_i], outline=(r, g, b), width=2)
        draw.text((x0_i, y0_i - 10), obj.get('label', ''), fill=(r, g, b))

    overlay_name = f"{model_name}_segmentation_overlay.png"
    overlay_path = os.path.join(out_dir, overlay_name)
    overlay.save(overlay_path)
    print(f"Saved {overlay_path}")

# メイン実行
if __name__ == '__main__':
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    imgs = [os.path.join(IMAGE_DIR, f) for f in sorted(os.listdir(IMAGE_DIR))
            if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    for image_path in imgs[:NUM_IMAGES]:
        process_image(image_path)

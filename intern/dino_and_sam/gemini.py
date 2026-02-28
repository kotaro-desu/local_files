import os
import base64
import requests
import json
import time
from io import BytesIO
from PIL import Image, ImageDraw
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ─────────── 設定 ───────────
# Google APIキーは環境変数に設定しておく
API_KEY = "YOUR_GEMINI_API_KEY_HERE"
# 使用するモデル名。Gemini 2.5 の Flash or Pro を指定
MODEL = "gemini-2.5-pro-preview-05-06"
IMAGE_PATH = "未使用画像/0d71a9cb-144a-41f6-8ed8-f0046781a7fc.png"
MAX_ATTEMPTS = 5
# ─────────────────────────────

# 1. 画像読み込み
orig_img = Image.open(IMAGE_PATH).convert("RGBA")
width, height = orig_img.size

# 2. Base64 エンコード
with open(IMAGE_PATH, "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode()

# 3. リトライ設定付きセッション作成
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

# 4. プロンプト定義
seg_prompt = (
    "Give the segmentation masks for the objects. "
    "Output a JSON list of segmentation masks where each entry contains the 2D "
    "bounding box in the key \"box_2d\" (scaled 0-1000), the segmentation mask in key \"mask\", "
    "and the text label in the key \"label\". Use descriptive labels."
)
det_prompt = (
    "Perform object detection on the image. "
    "Output a JSON list where each entry contains the 2D bounding box in key \"box_2d\" "
    "(scaled 0-1000) and the detected object label in key \"label\"."
)

# 5. Gemini API 呼び出し関数
def call_gemini(prompt: str):
    payload = {"contents": [{"parts": [
        {"inline_data": {"mime_type": "image/png", "data": img_b64}},
        {"text": prompt}
    ]}]}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={API_KEY}"
    resp = session.post(url, headers={"Content-Type": "application/json"}, json=payload)
    resp.raise_for_status()
    parts = resp.json().get("candidates", [])[0].get("content", {}).get("parts", [])
    text = next((p.get("text", "") for p in parts), "")
    start, end = text.find('['), text.rfind(']')
    return json.loads(text[start:end+1])

# 6. 結果取得ループ
segmentation_results = None
_detection_results = None
for attempt in range(1, MAX_ATTEMPTS + 1):
    try:
        segmentation_results = call_gemini(seg_prompt)
        _detection_results = call_gemini(det_prompt)
        break
    except Exception as e:
        print(f"Attempt {attempt}/{MAX_ATTEMPTS} failed: {e}")
        if attempt == MAX_ATTEMPTS:
            raise
        time.sleep(2 ** attempt)

detection_results = _detection_results

# 7. ディレクトリ準備
os.makedirs("masks", exist_ok=True)
os.makedirs("overlays", exist_ok=True)

# 色設定
seg_color = (0, 255, 0, 200)  # 緑半透明
det_color = (255, 0, 0, 255)  # 赤

# 8. セグメンテーションのみのオーバーレイ作成
seg_overlay = orig_img.copy()
seg_layer = Image.new("RGBA", (width, height), seg_color)
seg_draw = ImageDraw.Draw(seg_overlay)
for idx, seg in enumerate(segmentation_results):
    y0, x0, y1, x1 = seg.get("box_2d", [0,0,1000,1000])
    x0_i, y0_i = int(x0/1000*width), int(y0/1000*height)
    x1_i, y1_i = int(x1/1000*width), int(y1/1000*height)
    mask_data = seg.get("mask", "")
    if "," not in mask_data:
        continue
    _, b64m = mask_data.split(",", 1)
    mask_img = Image.open(BytesIO(base64.b64decode(b64m))).convert("L")
    mask_resized = mask_img.resize((x1_i-x0_i, y1_i-y0_i), Image.NEAREST)
    full_mask = Image.new("L", (width, height), 0)
    full_mask.paste(mask_resized, (x0_i, y0_i))
    seg_overlay = Image.composite(seg_layer, seg_overlay, full_mask)
    seg_draw.rectangle([x0_i, y0_i, x1_i, y1_i], outline=seg_color[:3]+(255,), width=2)
    seg_draw.text((x0_i, y0_i-10), seg.get('label',''), fill=seg_color[:3]+(255,))
seg_overlay_path = "overlays/overlay_segmentation.png"
seg_overlay.save(seg_overlay_path)
print(f"Saved segmentation overlay: {seg_overlay_path}")

# 9. バウンディングボックスのみのオーバーレイ作成
det_overlay = orig_img.copy()
det_draw = ImageDraw.Draw(det_overlay)
for det in detection_results:
    dy0, dx0, dy1, dx1 = det.get("box_2d", [0,0,1000,1000])
    dx0_i, dy0_i = int(dx0/1000*width), int(dy0/1000*height)
    dx1_i, dy1_i = int(dx1/1000*width), int(dy1/1000*height)
    det_draw.rectangle([dx0_i, dy0_i, dx1_i, dy1_i], outline=det_color, width=2)
    det_draw.text((dx0_i, dy0_i-10), det.get('label',''), fill=det_color)
det_overlay_path = "overlays/overlay_detection.png"
det_overlay.save(det_overlay_path)
print(f"Saved detection overlay: {det_overlay_path}")

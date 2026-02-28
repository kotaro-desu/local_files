# --- gemini_detection.py ---
import os
import base64
import requests
import json
import time
from io import BytesIO
from PIL import Image, ImageDraw
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

model_name = "pro"
if model_name=="pro":
   MODEL = "gemini-2.5-pro-preview-05-06" 
else:
    MODEL = "gemini-2.5-flash-preview-04-17"

API_KEY = "YOUR_GEMINI_API_KEY_HERE"
IMAGE_DIR = "未使用画像"
NUM_IMAGES = 10
OUTPUT_BASE = "gemini_output"
MAX_ATTEMPTS = 5

# セッション構築
session = requests.Session()
retry = Retry(total=3, backoff_factor=1, status_forcelist=[500,502,503,504], allowed_methods=["POST"])
adapter = HTTPAdapter(max_retries=retry)
session.mount("https://", adapter)
session.mount("http://", adapter)

# プロンプト定義
det_prompt = "Detect the all of the prominent items in the image. The box_2d should be [ymin, xmin, ymax, xmax] normalized to 0-1000."

def call_detection(img_b64):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={API_KEY}"
    payload = {"contents":[{"parts":[
        {"inline_data":{"mime_type":"image/png","data":img_b64}},
        {"text":det_prompt}
    ]}]}
    resp = session.post(url, json=payload)
    resp.raise_for_status()
    parts = resp.json().get("candidates",[])[0].get("content",{}).get("parts",[])
    text = next((p.get("text","") for p in parts if "text" in p), "")
    return json.loads(text[text.find('['):text.rfind(']')+1])


def process_image(image_path):
    name = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.join(OUTPUT_BASE, name)
    os.makedirs(out_dir, exist_ok=True)

    img = Image.open(image_path).convert("RGBA")
    width, height = img.size
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    for i in range(1, MAX_ATTEMPTS+1):
        try:
            det_results = call_detection(img_b64)
            break
        except Exception:
            if i == MAX_ATTEMPTS:
                raise
            time.sleep(2**i)

    det_json = f"{model_name}_detection.json"
    det_json_path = os.path.join(out_dir, det_json)
    with open(det_json_path, 'w', encoding='utf-8') as jf:
        json.dump(det_results, jf, indent=2, ensure_ascii=False)
    print(f"Saved {det_json_path}")

    overlay = img.copy()
    draw = ImageDraw.Draw(overlay)
    for obj in det_results:
        y0,x0,y1,x1 = obj.get('box_2d', [0,0,1000,1000])
        x0_i, y0_i = int(x0/1000*width), int(y0/1000*height)
        x1_i, y1_i = int(x1/1000*width), int(y1/1000*height)
        draw.rectangle([x0_i,y0_i,x1_i,y1_i], outline=(255,0,0), width=2)
        draw.text((x0_i,y0_i-10), obj.get('label',''), fill=(255,0,0))

    overlay_name = f"{model_name}_detection_overlay.png"
    overlay_path = os.path.join(out_dir, overlay_name)
    overlay.save(overlay_path)
    print(f"Saved {overlay_path}")

# メイン実行
if __name__ == '__main__':
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    imgs = [os.path.join(IMAGE_DIR,f) for f in sorted(os.listdir(IMAGE_DIR))
            if f.lower().endswith((".png",".jpg",".jpeg"))]
    for image_path in imgs[:NUM_IMAGES]:
        process_image(image_path)

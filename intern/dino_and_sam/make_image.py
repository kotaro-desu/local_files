import json
import base64
import time
import mimetypes
import pathlib
import numpy as np
from PIL import Image
from pathlib import Path
from openai import OpenAI, OpenAIError

def to_data_url(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    if not mime or not mime.startswith("image/"):
        raise ValueError("png / jpg の画像だけにしてください")
    b64 = base64.b64encode(pathlib.Path(path).read_bytes()).decode()
    return f"data:{mime};base64,{b64}"

client = OpenAI(api_key="YOUR_API_KEY_HERE")  # ← ご自身の API キーに置き換えてください

JSON_DIR   = Path("multi-output-sec/top10_json")
IMG_DIR    = Path("未使用画像")
CROP_DIR   = Path("crop_sam_results/kobetsu/3rd")
EDITED_DIR = Path("crop_edited")
EDITED_DIR.mkdir(exist_ok=True)
DEBUG_LIMIT = 10

# JSON と画像のステム対応
json_map = {p.stem[:-6]: p for p in JSON_DIR.glob("*_top10.json")}
img_map  = {p.stem: p for p in IMG_DIR.glob("*.*")}
stems    = sorted(set(json_map) & set(img_map))

for count, stem in enumerate(stems, start=1):
    if count > DEBUG_LIMIT:
        break

    detections = json.loads(json_map[stem].read_text())
    for idx, det in enumerate(detections.values(), start=1):
        crop_path = CROP_DIR / stem / f"{stem}_crop{idx:02d}_seg.png"
        mask_path = CROP_DIR / stem / f"{stem}_crop{idx:02d}_mask.png"

        # マスクが真っ黒ならスキップ
        mask = np.array(Image.open(mask_path))
        if mask.max() == 0:
            print(f"[{stem}#{idx}] マスクなし, スキップ")
            continue

        # data URL に変換
        crop_url = to_data_url(str(crop_path))
        mask_url = to_data_url(str(mask_path))

        # ペイロードを JSON 文字列化
        payload = [
            {"type": "image_url", "name": "crop", "image_url": {"url": crop_url, "detail": "high"}},
            {"type": "image_url", "name": "mask", "image_url": {"url": mask_url, "detail": "mask"}}
        ]
        payload_str = json.dumps(payload)  # ← ここで文字列化

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an image‐editing assistant. "
                    "You will receive a crop and its binary mask. "
                    "Remove or recolor the masked region to red, "
                    "or replace it with a texture. "
                    "Return only the edited image as a data URL "
                    "with the same dimensions as the input."
                )
            },
            {
                "role": "user",
                "content": payload_str    # ← JSON 文字列を渡す
            }
        ]

        # API 呼び出しと再試行
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model="gpt-4o",  # GPT Image 1 系モデル
                    messages=messages,
                    temperature=0
                )
                data_url = resp.choices[0].message.content
                break
            except (OpenAIError, ValueError) as e:
                print(f"[リトライ {attempt+1}] {stem}#{idx}: {e}")
                time.sleep(2)
        else:
            print(f"[{stem}#{idx}] 失敗しました")
            continue

        # Data URL をデコードして保存
        header, b64 = data_url.split(",", 1)
        ext = header.split("/")[1].split(";")[0]
        out_path = EDITED_DIR / f"{stem}_crop{idx:02d}_edited.{ext}"
        with open(out_path, "wb") as wf:
            wf.write(base64.b64decode(b64))
        print(f"[{stem}#{idx}] 保存: {out_path}")

print("完了")

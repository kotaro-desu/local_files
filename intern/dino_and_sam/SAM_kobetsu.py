import json
import os
import numpy as np
import torch
import cv2
from pathlib import Path
from PIL import Image
from segment_anything.segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# --- 設定 ---
SAM_CHECKPOINT = "checkpoint/sam_vit_h_4b8939.pth"
MODEL_TYPE     = "vit_h"
JSON_DIR       = "multi-output-sec/top10_json"
IMAGE_DIR      = "未使用画像"
OUTPUT_DIR     = Path("crop_sam_results/kobetsu/3rd")
DEBUG_LIMIT    = 10

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- SAM 初期化 ---
device = "cuda" if torch.cuda.is_available() else "cpu"
sam    = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(device).eval()

mask_generator = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=32,
    pred_iou_thresh=0.95,
    stability_score_thresh=0.97,
    crop_n_layers=0,
    crop_n_points_downscale_factor=2,
    min_mask_region_area=1000,
)

# --- JSON と画像ステムのマッチング ---
json_paths = list(Path(JSON_DIR).glob("*.json"))
img_paths  = list(Path(IMAGE_DIR).glob("*.*"))
img_stems  = {p.stem for p in img_paths}

json_map = {}
for jp in json_paths:
    stem = jp.stem
    orig = stem[:-len("_top10")] if stem.endswith("_top10") else stem
    json_map[orig] = jp

stems = sorted(s for s in json_map if s in img_stems)
print(f"Matched {len(stems)} stems, processing up to {DEBUG_LIMIT}")

# --- メインループ ---
for count, stem in enumerate(stems, start=1):
    if count > DEBUG_LIMIT:
        break

    json_path = json_map[stem]
    img_path  = next(p for p in img_paths if p.stem == stem)
    print(f"[{count}] Processing {stem}")

    detections = json.load(open(json_path, "r", encoding="utf-8"))
    stem_dir   = OUTPUT_DIR / stem
    stem_dir.mkdir(exist_ok=True)

    # 元画像読み込み
    orig_bgr = cv2.imread(str(img_path))
    orig     = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

    for idx, det in enumerate(detections.values(), start=1):
        x0, y0, x1, y1 = map(int, det["box"])
        crop_np        = orig[y0:y1, x0:x1]
        if crop_np.size == 0:
            continue

        crop_pil = Image.fromarray(crop_np)
        masks    = mask_generator.generate(np.array(crop_pil))
        print(f"  [{count}:{idx:02d}] Generated {len(masks)} masks")

        # 画像中心を含むマスクのみ抽出
        h, w   = crop_np.shape[:2]
        cx, cy = w // 2, h // 2
        center_masks = [m["segmentation"] for m in masks if m["segmentation"][cy, cx]]

        # 複数マスクを論理和で一枚にまとめる
        if center_masks:
            combined = np.any(center_masks, axis=0)
        else:
            combined = np.zeros((h, w), dtype=bool)

        # バイナリ→0/255 uint8
        seg = (combined.astype(np.uint8) * 255)

        # ① マスクPNGとして保存
        mask_img = Image.fromarray(seg, mode="L")
        mask_path = stem_dir / f"{stem}_crop{idx:02d}_mask.png"
        mask_img.save(mask_path)
        print(f"    Saved mask PNG → {mask_path}")

        # ② NumPy配列としても保存（必要なら）
        npy_path = stem_dir / f"{stem}_crop{idx:02d}_mask.npy"
        np.save(npy_path, seg)
        print(f"    Saved mask NPY → {npy_path}")

        # ③ オーバーレイ画像の保存
        overlay = Image.new("RGBA", crop_pil.size, (0, 0, 0, 0))
        red     = Image.new("RGBA", crop_pil.size, (255, 0, 0, 100))
        overlay.paste(red, (0, 0), mask_img)
        composite = Image.alpha_composite(crop_pil.convert("RGBA"), overlay)
        out_path  = stem_dir / f"{stem}_crop{idx:02d}_seg.png"
        composite.save(out_path)
        print(f"    Saved overlaid → {out_path}")

print("All done.")

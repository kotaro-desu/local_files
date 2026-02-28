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
JSON_DIR       = Path("multi-output-sec/top10_json")
IMAGE_DIR      = Path("未使用画像")
OUTPUT_DIR     = Path("crop_sam_results/ikkini/4th")
DEBUG_LIMIT    = 10

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- SAM 初期化 ---
device         = "cuda" if torch.cuda.is_available() else "cpu"
sam            = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(device).eval()
mask_generator = SamAutomaticMaskGenerator(sam)

# --- JSON と画像ステムをマッチング ---
json_files = sorted(JSON_DIR.glob("*.json"))[:DEBUG_LIMIT]
for json_path in json_files:
    stem = json_path.stem
    orig_stem = stem[:-len("_top10")] if stem.endswith("_top10") else stem

    # フォルダの作成
    out_dir = OUTPUT_DIR / orig_stem
    out_dir.mkdir(exist_ok=True, parents=True)

    # 画像読み込み
    # 例: png 拡張子のみの場合
    img_path = IMAGE_DIR / f"{orig_stem}.png"
    orig_bgr = cv2.imread(str(img_path))
    if orig_bgr is None:
        print(f"[SKIP] cannot read {img_path}")
        continue
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

    # 全体マスク生成
    masks = mask_generator.generate(orig_rgb)
    print(f"[{orig_stem}] generated {len(masks)} masks")

    # JSON 読み込み
    detections = json.loads(json_path.read_text())

    # 各検出領域ごとに
    for idx, det in enumerate(detections.values(), start=1):
        x0, y0, x1, y1 = map(int, det["box"])
        crop_np = orig_rgb[y0:y1, x0:x1]
        if crop_np.size == 0:
            continue
        h, w = crop_np.shape[:2]

        # IoU 最大のマスクを探す
        best_iou  = -1.0
        best_mask = None
        # BBox 面積
        area_bb = (y1 - y0) * (x1 - x0)

        for m in masks:
            seg = m["segmentation"]            # bool[h_full, w_full]
            mask_bin = seg.astype(bool)
            # BBox 内のマスク
            mask_crop = mask_bin[y0:y1, x0:x1]
            inter     = mask_crop.sum()
            area_mask = mask_bin.sum()
            union     = area_bb + area_mask - inter
            iou       = inter / union if union > 0 else 0.0

            if iou > best_iou:
                best_iou, best_mask = iou, mask_bin

        if best_mask is None:
            print(f"  [{idx:02d}] no valid mask in crop, skip")
            continue

        # best_mask を 0/255 uint8 に
        seg_uint8 = (best_mask.astype(np.uint8) * 255)[y0:y1, x0:x1]

        # ① マスクPNGとして保存
        mask_img = Image.fromarray(seg_uint8, mode="L")
        mask_path = out_dir / f"{orig_stem}_crop{idx:02d}_iou_mask.png"
        mask_img.save(mask_path)
        print(f"  [{idx:02d}] saved mask → {mask_path}")

        # ② マスクを重ねたオーバーレイを保存
        crop_pil = Image.fromarray(crop_np)
        overlay  = Image.new("RGBA", (w, h), (0,0,0,0))
        red      = Image.new("RGBA", (w, h), (255,0,0,100))
        overlay.paste(red, (0, 0), mask_img)
        composite = Image.alpha_composite(crop_pil.convert("RGBA"), overlay)

        out_png = out_dir / f"{orig_stem}_crop{idx:02d}_iou_overlay.png"
        composite.save(out_png)
        print(f"  [{idx:02d}] saved overlay → {out_png}")

print("done.")

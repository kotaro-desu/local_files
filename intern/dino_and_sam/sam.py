# === crop_and_segment.py ===
import json
import math
from pathlib import Path
from PIL import Image, ImageDraw
from transformers import SamProcessor, SamModel
import torch

# Initialize SAM model and processor
processor = SamProcessor.from_pretrained('facebook/sam-vit-large')
model = SamModel.from_pretrained('facebook/sam-vit-large')
model.eval()

def segment_crop(crop_img: Image.Image) -> Image.Image:
    """
    Perform SAM segmentation on a cropped image and return a binary mask as PIL Image.
    """
    inputs = processor(images=[crop_img], return_tensors='pt')
    with torch.no_grad():
        outputs = model(**inputs)
    masks_batch = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs['original_sizes'].cpu(),
        inputs['reshaped_input_sizes'].cpu()
    )
    mask_raw = masks_batch[0][0]
    # Convert tensor to numpy array
    if isinstance(mask_raw, torch.Tensor):
        arr = mask_raw.cpu().numpy()
    else:
        arr = mask_raw
    # Squeeze extra dimensions
    arr = arr.squeeze()
    # Scale to uint8
    mask_arr = (arr * 255).astype('uint8')
    return Image.fromarray(mask_arr)


def crop_and_segment(stem: str, boxes: list):
    """
    Given an image identifier (stem) and list of bounding boxes,
    this function:
      1. Loads the original image for the stem.
      2. For each box, crops the region (floor/ceil coords).
      3. Saves the crop to multi-output/crops/<stem>/
      4. Runs SAM segmentation on the crop to get a mask.
      5. Overlays the mask in semi-transparent red on the crop.
      6. Saves the overlay to multi-output/segment_crops/<stem>/
    """
    # Load original image by matching stem
    img_path = next(Path('未使用画像').glob(f"{stem}.*"))
    img = Image.open(img_path).convert('RGB')

    # Prepare per-image directories
    crop_dir = Path('multi-output/crops') / stem
    seg_dir  = Path('multi-output/segment_crops') / stem
    crop_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)

    for idx, box in enumerate(boxes, start=1):
        x1, y1, x2, y2 = box
        x1_i, y1_i = math.floor(x1), math.floor(y1)
        x2_i, y2_i = math.ceil(x2),  math.ceil(y2)
        # Crop
        crop = img.crop((x1_i, y1_i, x2_i, y2_i))
        crop_path = crop_dir / f"{stem}_crop{idx}.png"
        crop.save(crop_path)
        print(f"Saved crop: {crop_path}")

        # Segment crop
        mask_img = segment_crop(crop)

        # Overlay mask
        overlay = crop.convert('RGBA')
        r, g, b, a = mask_img.convert('RGBA').split()
        red_mask = Image.merge('RGBA', (
            Image.new('L', mask_img.size, 255),  # Full red channel
            Image.new('L', mask_img.size,   0),    # Zero green
            Image.new('L', mask_img.size,   0),    # Zero blue
            a                                      # Use mask alpha
        ))
        seg_vis = Image.alpha_composite(overlay, red_mask)
        seg_path = seg_dir / f"{stem}_seg{idx}.png"
        seg_vis.save(seg_path)
        print(f"Saved segmented crop: {seg_path}")


def main():
    """
    Main entrypoint:
    - Reads each JSON in multi-output/random3_json
    - Extracts 'stem' (image ID) and its list of boxes
    - Calls crop_and_segment(stem, boxes)
    """
    json_dir = Path('multi-output-add/random3_json')
    for jpath in json_dir.glob('*.json'):
        stem = jpath.stem.replace('_random3', '')
        data = json.load(jpath.open(encoding='utf-8'))
        boxes = [v['box'] for v in data.values() if v]
        if boxes:
            # Invoke cropping & segmentation for this image
            crop_and_segment(stem, boxes)

if __name__ == '__main__':
    main()
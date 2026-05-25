import os
import json
import random
import cv2
import numpy as np
from PIL import Image
from datetime import datetime

import torch
from diffusers import StableDiffusionInpaintPipeline


# ============================================================
# USER PARAMETERS
# ============================================================

DATA_DIR  = "/home/isakov/Desktop/Forensic_identification_Postdoc/Teeth_removal/data_original_and_segmented/"
LORA_DIR  = "/home/isakov/Desktop/Forensic_identification_Postdoc/trained_dental_inpainting_lora/epoch_10"

# All results go here — a timestamped subfolder is created automatically
OUTPUT_BASE_DIR = "/home/isakov/Desktop/Forensic_identification_Postdoc/tooth_removal_results"

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]

RESOLUTION = 512

# Tooth detection parameters (must match training settings)
MIN_TOOTH_AREA      = 500
MAX_TOOTH_AREA      = 50000
TOOTH_MASK_DILATION = 12
COLORFULNESS_THRESH = 35

# Inference parameters
NUM_INFERENCE_STEPS = 30
GUIDANCE_SCALE      = 7.5

# Overlay appearance
MASK_OVERLAY_COLOR  = (0, 0, 255)   # BGR — red overlay on the selected tooth
MASK_OVERLAY_ALPHA  = 0.45          # transparency of the overlay (0=invisible, 1=solid)
CONTOUR_COLOR       = (0, 255, 255) # BGR — yellow contour around the mask
CONTOUR_THICKNESS   = 2

RANDOM_SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if DEVICE == "cuda" else torch.float32


# ============================================================
# UTILITIES
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_images(folder: str) -> list:
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]


def split_original_and_segmented(img_bgr: np.ndarray):
    """Left half = original X-ray, right half = color segmentation overlay."""
    h, w = img_bgr.shape[:2]
    mid  = w // 2
    return img_bgr[:, :mid], img_bgr[:, mid:]


def get_colored_segmentation_mask(seg_bgr: np.ndarray) -> np.ndarray:
    """Detects colored tooth annotations and returns a binary mask."""
    b, g, r    = cv2.split(seg_bgr.astype(np.int16))
    colorful   = np.abs(r - g) + np.abs(r - b) + np.abs(g - b)
    mask       = (colorful > COLORFULNESS_THRESH).astype(np.uint8) * 255
    kernel     = np.ones((3, 3), np.uint8)
    mask       = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask       = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def extract_tooth_masks(binary_mask: np.ndarray) -> list:
    """Returns a list of individual tooth binary masks via connected components."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    tooth_masks = []
    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if MIN_TOOTH_AREA <= area <= MAX_TOOTH_AREA:
            tooth_masks.append((labels == label_id).astype(np.uint8) * 255)
    return tooth_masks


def dilate_mask(mask: np.ndarray, dilation_px: int) -> np.ndarray:
    kernel = np.ones((dilation_px, dilation_px), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)


def get_prompt_from_mask(mask: np.ndarray, image_width: int, image_height: int) -> str:
    """Builds a location-aware prompt from the mask centroid."""
    M = cv2.moments(mask)
    if M["m00"] == 0:
        return "grayscale panoramic dental xray, realistic dental radiograph, bone texture"
    cx     = int(M["m10"] / M["m00"])
    cy     = int(M["m01"] / M["m00"])
    side   = "left"  if cx < image_width  // 2 else "right"
    region = "upper" if cy < image_height // 2 else "lower"
    return (
        f"grayscale panoramic dental xray, {region} {side} dentition, "
        f"realistic dental radiograph, bone texture, tooth socket, alveolar bone"
    )


def build_mask_overlay(original_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Returns a BGR image with:
      - a semi-transparent colored fill over the masked tooth
      - a solid contour around the mask boundary
    """
    overlay = original_bgr.copy()
    output  = original_bgr.copy()

    # Colored fill
    overlay[mask > 0] = MASK_OVERLAY_COLOR
    cv2.addWeighted(overlay, MASK_OVERLAY_ALPHA, output, 1 - MASK_OVERLAY_ALPHA, 0, output)

    # Contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, CONTOUR_COLOR, CONTOUR_THICKNESS)

    return output


def resize_to_original(image_pil: Image.Image, original_shape) -> np.ndarray:
    """Resizes a PIL image back to the original X-ray dimensions."""
    h, w = original_shape[:2]
    return np.array(image_pil.resize((w, h), Image.LANCZOS))


# ============================================================
# MAIN INFERENCE
# ============================================================

def main():
    set_seed(RANDOM_SEED)

    # ---- Output directory (timestamped) ----
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(OUTPUT_BASE_DIR, f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # ---- Load model ----
    print(f"\nLoading base model...")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        torch_dtype=DTYPE,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(DEVICE)

    print(f"Loading LoRA weights from: {LORA_DIR}")
    pipe.load_lora_weights(LORA_DIR)
    pipe.unet.eval()

    print(f"Device: {DEVICE}  |  dtype: {DTYPE}")

    # ---- Process images ----
    image_paths = list_images(DATA_DIR)
    if len(image_paths) == 0:
        raise RuntimeError(f"No images found in {DATA_DIR}")

    print(f"\nFound {len(image_paths)} images. Starting inference...\n")

    results_log = []
    skipped     = 0

    for img_idx, img_path in enumerate(image_paths):
        fname    = os.path.splitext(os.path.basename(img_path))[0]
        img_dir  = os.path.join(output_dir, fname)
        os.makedirs(img_dir, exist_ok=True)

        print(f"[{img_idx+1:4d}/{len(image_paths)}]  {fname}")

        # ---- Load & split ----
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"  WARNING: could not read {img_path} — skipping.")
            skipped += 1
            continue

        original_bgr, segmented_bgr = split_original_and_segmented(img_bgr)
        orig_h, orig_w = original_bgr.shape[:2]

        # ---- Extract tooth masks ----
        binary_seg  = get_colored_segmentation_mask(segmented_bgr)
        tooth_masks = extract_tooth_masks(binary_seg)

        if len(tooth_masks) == 0:
            print(f"  WARNING: no valid tooth masks found — skipping.")
            skipped += 1
            continue

        # ---- Pick one tooth randomly ----
        tooth_index = random.randint(0, len(tooth_masks) - 1)
        chosen_mask = tooth_masks[tooth_index]  

        # Dilate for a clean inpainting boundary
        dilated_mask = dilate_mask(chosen_mask, TOOTH_MASK_DILATION)

        # ---- Build location-aware prompt ----
        prompt = get_prompt_from_mask(dilated_mask, orig_w, orig_h)
        print(f"  Tooth {tooth_index+1}/{len(tooth_masks)}  |  prompt: '{prompt}'")

        # ---- Prepare PIL inputs at model resolution ----
        original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)

        image_pil = Image.fromarray(original_rgb).resize(
            (RESOLUTION, RESOLUTION), Image.LANCZOS
        )
        mask_pil = Image.fromarray(dilated_mask).convert("L").resize(
            (RESOLUTION, RESOLUTION), Image.NEAREST   # no blurring on mask
        )

        # ---- Inference ----
        with torch.no_grad():
            result_pil = pipe(
                prompt=prompt,
                image=image_pil,
                mask_image=mask_pil,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                strength=1.0,
            ).images[0]

        # ---- Resize outputs back to original X-ray resolution ----
        inpainted_rgb = resize_to_original(result_pil, original_bgr.shape)
        inpainted_bgr = cv2.cvtColor(inpainted_rgb, cv2.COLOR_RGB2BGR)

        # ---- Build mask overlay on original image ----
        overlay_bgr = build_mask_overlay(original_bgr, dilated_mask)

        # ---- Save outputs ----
        # 1. Inpainted result
        inpainted_path = os.path.join(img_dir, "inpainted.png")
        cv2.imwrite(inpainted_path, inpainted_bgr)

        # 2. Mask overlay on original
        overlay_path = os.path.join(img_dir, "mask_overlay.png")
        cv2.imwrite(overlay_path, overlay_bgr)

        # 3. Original (for easy side-by-side comparison)
        original_path = os.path.join(img_dir, "original.png")
        cv2.imwrite(original_path, original_bgr)

        # 4. Side-by-side composite: original | mask overlay | inpainted
        # All resized to same height for clean concatenation
        composite = np.concatenate(
            [original_bgr, overlay_bgr, inpainted_bgr], axis=1
        )
        composite_path = os.path.join(img_dir, "composite_orig_overlay_inpainted.png")
        cv2.imwrite(composite_path, composite)

        # 5. Raw dilated mask (useful for downstream analysis)
        mask_path = os.path.join(img_dir, "mask.png")
        cv2.imwrite(mask_path, dilated_mask)

        print(f"  Saved → {img_dir}/")

        results_log.append({
            "image":        fname,
            "source_path":  img_path,
            "tooth_index":  tooth_index,
            "total_teeth":  len(tooth_masks),
            "prompt":       prompt,
            "output_dir":   img_dir,
            "files": {
                "original":   original_path,
                "overlay":    overlay_path,
                "inpainted":  inpainted_path,
                "composite":  composite_path,
                "mask":       mask_path,
            },
        })

    # ---- Summary ----
    print("\n" + "=" * 60)
    print(f"Done.")
    print(f"  Processed : {len(results_log)}")
    print(f"  Skipped   : {skipped}")
    print(f"  Output    : {output_dir}")

    log_path = os.path.join(output_dir, "inference_log.json")
    with open(log_path, "w") as f:
        json.dump(results_log, f, indent=4)
    print(f"  Log saved : {log_path}")


if __name__ == "__main__":
    main()

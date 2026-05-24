import os
import json
import random
import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torch.optim.lr_scheduler import CosineAnnealingLR

from diffusers import StableDiffusionInpaintPipeline, DDPMScheduler
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from skimage.metrics import structural_similarity as ssim_metric

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("wandb not installed. Install with: pip install wandb")
    print("Continuing without experiment tracking.")


# ============================================================
# USER PARAMETERS  — edit these before running
# ============================================================

DATA_DIR    = "/home/isakov/Desktop/Forensic_identification_Postdoc/Teeth_removal/data_original_and_segmented/"
OUTPUT_DIR  = "/home/isakov/Desktop/Forensic_identification_Postdoc/trained_dental_inpainting_lora_v2"

BASE_MODEL  = "runwayml/stable-diffusion-inpainting"

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]

RESOLUTION  = 512
TRAIN_SPLIT = 0.85

BATCH_SIZE                 = 1
NUM_EPOCHS                 = 50       # was 10 — more convergence time
LEARNING_RATE              = 1e-5     # was 1e-6 — slightly more aggressive with scheduler
GRADIENT_ACCUMULATION_STEPS = 4

RANDOM_SEED = 42

# Tooth mask parameters
MIN_TOOTH_AREA      = 500
MAX_TOOTH_AREA      = 50000
TOOTH_MASK_DILATION = 12
COLORFULNESS_THRESH = 35              # threshold for detecting colored tooth overlays
MAX_TEETH_PER_SAMPLE = 3             # randomly mask 1–N teeth per image (was always 1)

# LoRA parameters
LORA_RANK    = 16     # was 4 — more capacity for domain adaptation
LORA_ALPHA   = 16     # keep alpha == rank
LORA_DROPOUT = 0.05

# Evaluation
EVAL_EVERY_EPOCH      = True
NUM_EVAL_IMAGES_TO_SAVE = 8
EVAL_INFERENCE_STEPS  = 30
EVAL_GUIDANCE_SCALE   = 7.5

# Device — CHANGE "cpu" TO "cuda" IF YOU HAVE A GPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if DEVICE == "cuda" else torch.float32

# Experiment tracking (set USE_WANDB=False to disable)
USE_WANDB      = True
WANDB_PROJECT  = "dental-inpainting-lora"
WANDB_RUN_NAME = f"rank{LORA_RANK}_lr{LEARNING_RATE}_ep{NUM_EPOCHS}"


# ============================================================
# UTILITIES
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_images(folder: str):
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]


def split_original_and_segmented(img_bgr: np.ndarray):
    """
    Images are stored as side-by-side composites:
    left half = original X-ray, right half = color segmentation overlay.
    """
    h, w = img_bgr.shape[:2]
    mid = w // 2
    return img_bgr[:, :mid], img_bgr[:, mid:]


def get_colored_segmentation_mask(seg_bgr: np.ndarray) -> np.ndarray:
    """
    Converts the color segmentation overlay to a binary mask.
    Pixels that are sufficiently colorful (not achromatic) are tooth annotations.
    """
    b, g, r = cv2.split(seg_bgr.astype(np.int16))
    colorfulness = np.abs(r - g) + np.abs(r - b) + np.abs(g - b)
    mask = (colorfulness > COLORFULNESS_THRESH).astype(np.uint8) * 255

    # Clean up small noise and close small gaps
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def extract_tooth_masks(binary_mask: np.ndarray) -> list:
    """
    Returns a list of single-tooth binary masks via connected components.
    Filters by area to remove noise and merge artefacts.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    tooth_masks = []
    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if MIN_TOOTH_AREA <= area <= MAX_TOOTH_AREA:
            tooth_masks.append((labels == label_id).astype(np.uint8) * 255)
    return tooth_masks


def get_mask_centroid(mask: np.ndarray):
    """Returns (cx, cy) centroid of a binary mask, or None if empty."""
    M = cv2.moments(mask)
    if M["m00"] == 0:
        return None
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])


def get_prompt_from_mask(mask: np.ndarray, image_width: int, image_height: int) -> str:
    """
    Generates a location-aware text prompt based on the tooth mask centroid.
    Much more informative than a fixed global prompt.
    """
    centroid = get_mask_centroid(mask)
    if centroid is None:
        return "grayscale panoramic dental xray, realistic dental radiograph, bone texture"

    cx, cy = centroid
    side   = "left"  if cx < image_width  // 2 else "right"
    region = "upper" if cy < image_height // 2 else "lower"

    return (
        f"grayscale panoramic dental xray, {region} {side} dentition, "
        f"realistic dental radiograph, bone texture, tooth socket, "
        f"alveolar bone, dental anatomy"
    )


def add_irregular_dilation(mask: np.ndarray) -> np.ndarray:
    """
    Randomly varies the mask dilation amount to simulate realistic
    post-mortem damage boundaries (not always clean tooth outlines).
    """
    k = random.randint(TOOTH_MASK_DILATION - 4, TOOTH_MASK_DILATION + 8)
    k = max(k, 3)
    kernel = np.ones((k, k), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)


# ============================================================
# DATASET
# ============================================================

class DentalInpaintingDataset(Dataset):
    """
    Loads paired composite images (original | segmented side-by-side).
    Per sample: randomly selects 1–MAX_TEETH_PER_SAMPLE teeth to mask,
    applies augmentation, and returns a location-aware text prompt.
    """

    def __init__(self, data_dir: str, augment: bool = True):
        self.paths   = list_images(data_dir)
        self.augment = augment

        if len(self.paths) == 0:
            raise RuntimeError(f"No images found in {data_dir}")

        # NOTE: augmentation is applied BEFORE ToTensor so PIL transforms work.
        # ColorJitter handles X-ray intensity variation (brightness/contrast only).
        # Horizontal flip is anatomically valid for panoramic X-rays (bilateral symmetry).
        aug_list = []
        if augment:
            aug_list = [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(
                    degrees=5,
                    translate=(0.02, 0.02),
                    scale=(0.95, 1.05),
                    fill=0,
                ),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
            ]

        self.image_transform = transforms.Compose([
            transforms.Resize((RESOLUTION, RESOLUTION)),
            *aug_list,
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

        # Mask transform: resize only, no augmentation (must stay binary)
        self.mask_transform = transforms.Compose([
            transforms.Resize(
                (RESOLUTION, RESOLUTION),
                interpolation=transforms.InterpolationMode.NEAREST,  # no blurring
            ),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_bgr = cv2.imread(self.paths[idx])
        if img_bgr is None:
            raise RuntimeError(f"Could not read image: {self.paths[idx]}")

        original_bgr, segmented_bgr = split_original_and_segmented(img_bgr)
        h, w = original_bgr.shape[:2]

        # --- Build mask: pick 1–MAX_TEETH_PER_SAMPLE random teeth ---
        binary_seg  = get_colored_segmentation_mask(segmented_bgr)
        tooth_masks = extract_tooth_masks(binary_seg)

        if len(tooth_masks) == 0:
            # No detectable teeth — use an empty mask (image still contributes to training)
            combined_mask = np.zeros((h, w), dtype=np.uint8)
            prompt = "grayscale panoramic dental xray, realistic dental radiograph"
        else:
            n_teeth = random.randint(1, min(MAX_TEETH_PER_SAMPLE, len(tooth_masks)))
            selected = random.sample(tooth_masks, n_teeth)

            combined_mask = np.zeros((h, w), dtype=np.uint8)
            for tm in selected:
                combined_mask = cv2.bitwise_or(combined_mask, tm)

            # Use the centroid of the combined mask for the prompt
            prompt = get_prompt_from_mask(combined_mask, w, h)

        # Randomised dilation — varies mask boundary tightness
        combined_mask = add_irregular_dilation(combined_mask)

        # --- Convert original to RGB PIL for transforms ---
        original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
        image_pil    = Image.fromarray(original_rgb)
        mask_pil     = Image.fromarray(combined_mask).convert("L")

        image        = self.image_transform(image_pil)
        mask_tensor  = self.mask_transform(mask_pil)
        mask_tensor  = (mask_tensor > 0.5).float()

        # Masked image: zero out (black) the tooth region
        masked_image = image * (1.0 - mask_tensor)

        return {
            "pixel_values": image,          # ground truth [-1, 1]
            "masked_image":  masked_image,  # context (hole blacked out)
            "mask":          mask_tensor,   # binary [0, 1]
            "prompt":        prompt,         # location-aware string
            "path":          self.paths[idx],
        }


# ============================================================
# METRICS
# ============================================================

def tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """Converts a CHW tensor in [-1, 1] to uint8 HWC numpy array."""
    t = tensor.detach().cpu().float()
    t = ((t + 1.0) / 2.0).clamp(0, 1)
    return (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def calculate_metrics(
    pred_uint8:   np.ndarray,
    target_uint8: np.ndarray,
    mask_uint8:   np.ndarray,
) -> dict:
    """
    Computes full-image and masked-region metrics.

    Full-image metrics (mse, mae, psnr, ssim) are informative but inflated
    because the unmasked region is near-perfect.

    Masked-region metrics (masked_mse, masked_mae, masked_ssim, masked_psnr)
    are the primary signal — they measure inpainting quality directly.
    """
    pred   = pred_uint8.astype(np.float32)   / 255.0
    target = target_uint8.astype(np.float32) / 255.0
    mask   = (mask_uint8 > 0).astype(np.float32)

    # ---- Full-image metrics ----
    mse  = float(np.mean((pred - target) ** 2))
    mae  = float(np.mean(np.abs(pred - target)))
    psnr = float(20 * np.log10(1.0 / np.sqrt(mse + 1e-8)))

    target_gray = cv2.cvtColor(target_uint8, cv2.COLOR_RGB2GRAY)
    pred_gray   = cv2.cvtColor(pred_uint8,   cv2.COLOR_RGB2GRAY)

    ssim = float(ssim_metric(target_gray, pred_gray, data_range=255))

    # ---- Masked-region metrics ----
    mask_3        = mask[..., None]              # broadcast over channels
    masked_pixels = float(np.sum(mask_3))

    if masked_pixels > 0:
        masked_mse = float(np.sum(((pred - target) ** 2) * mask_3) / masked_pixels)
        masked_mae = float(np.sum(np.abs(pred - target) * mask_3) / masked_pixels)
        masked_psnr = float(20 * np.log10(1.0 / np.sqrt(masked_mse + 1e-8)))
    else:
        masked_mse  = 0.0
        masked_mae  = 0.0
        masked_psnr = 0.0

    # Masked SSIM: crop to bounding box of the mask for a fair comparison
    x, y, bw, bh = cv2.boundingRect(mask_uint8)
    if bw > 8 and bh > 8:
        masked_ssim = float(ssim_metric(
            target_gray[y:y+bh, x:x+bw],
            pred_gray[y:y+bh,   x:x+bw],
            data_range=255,
        ))
    else:
        masked_ssim = ssim  # fallback if bounding box is degenerate

    return {
        "mse":         mse,
        "mae":         mae,
        "psnr":        psnr,
        "ssim":        ssim,
        "masked_mse":  masked_mse,
        "masked_mae":  masked_mae,
        "masked_psnr": masked_psnr,
        "masked_ssim": masked_ssim,   # <-- new: the most honest single metric
    }


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(pipe, val_loader, epoch: int, output_dir: str) -> dict:
    """
    Runs full pipeline inference on the validation set and computes
    all metrics. Saves visual comparisons for qualitative inspection.
    """
    pipe.unet.eval()

    eval_dir = os.path.join(output_dir, f"eval_epoch_{epoch:03d}")
    os.makedirs(eval_dir, exist_ok=True)

    all_metrics = []

    for i, batch in enumerate(val_loader):
        pixel_values = batch["pixel_values"].to(DEVICE, dtype=DTYPE)
        mask         = batch["mask"].to(DEVICE, dtype=DTYPE)
        masked_image = batch["masked_image"].to(DEVICE, dtype=DTYPE)

        target_uint8    = tensor_to_uint8(pixel_values[0])
        masked_for_pipe = tensor_to_uint8(masked_image[0])
        mask_uint8      = (mask[0, 0].detach().cpu().numpy() * 255).astype(np.uint8)

        pil_masked = Image.fromarray(masked_for_pipe)
        pil_mask   = Image.fromarray(mask_uint8).convert("L")

        result = pipe(
            prompt=batch["prompt"][0],
            image=pil_masked,
            mask_image=pil_mask,
            num_inference_steps=EVAL_INFERENCE_STEPS,
            guidance_scale=EVAL_GUIDANCE_SCALE,
            strength=1.0,
        ).images[0]

        pred_uint8 = np.array(result)

        metrics = calculate_metrics(
            pred_uint8=pred_uint8,
            target_uint8=target_uint8,
            mask_uint8=mask_uint8,
        )
        all_metrics.append(metrics)

        # Save visual comparisons for the first N val images
        if i < NUM_EVAL_IMAGES_TO_SAVE:
            # Side-by-side composite: masked input | prediction | target
            composite = np.concatenate(
                [masked_for_pipe, pred_uint8, target_uint8], axis=1
            )
            cv2.imwrite(
                os.path.join(eval_dir, f"{i:03d}_composite_masked_pred_target.png"),
                cv2.cvtColor(composite, cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                os.path.join(eval_dir, f"{i:03d}_mask.png"),
                mask_uint8,
            )

    # Aggregate
    mean_metrics = {
        k: float(np.mean([m[k] for m in all_metrics]))
        for k in all_metrics[0].keys()
    }

    with open(os.path.join(eval_dir, "metrics.json"), "w") as f:
        json.dump(mean_metrics, f, indent=4)

    print(f"\nValidation metrics — epoch {epoch}:")
    for k, v in mean_metrics.items():
        print(f"  {k:20s}: {v:.6f}")

    pipe.unet.train()
    return mean_metrics


# ============================================================
# TRAINING
# ============================================================

def main():
    set_seed(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ---- Experiment tracking ----
    use_wandb = USE_WANDB and WANDB_AVAILABLE
    if use_wandb:
        wandb.init(
            project=WANDB_PROJECT,
            name=WANDB_RUN_NAME,
            config={
                "base_model":       BASE_MODEL,
                "lora_rank":        LORA_RANK,
                "lora_alpha":       LORA_ALPHA,
                "lora_dropout":     LORA_DROPOUT,
                "learning_rate":    LEARNING_RATE,
                "num_epochs":       NUM_EPOCHS,
                "batch_size":       BATCH_SIZE,
                "grad_accum_steps": GRADIENT_ACCUMULATION_STEPS,
                "resolution":       RESOLUTION,
                "max_teeth":        MAX_TEETH_PER_SAMPLE,
                "device":           DEVICE,
            },
        )

    # ---- Datasets ----
    # Training set gets augmentation; validation set does not
    full_dataset = DentalInpaintingDataset(DATA_DIR, augment=False)
    train_size   = int(len(full_dataset) * TRAIN_SPLIT)
    val_size     = len(full_dataset) - train_size

    train_indices, val_indices = random_split(
        range(len(full_dataset)),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )

    # Rebuild datasets with correct augmentation flags
    train_dataset = DentalInpaintingDataset(DATA_DIR, augment=True)
    val_dataset   = DentalInpaintingDataset(DATA_DIR, augment=False)

    # Use the same index split
    from torch.utils.data import Subset
    train_dataset = Subset(train_dataset, list(train_indices))
    val_dataset   = Subset(val_dataset,   list(val_indices))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=(DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=(DEVICE == "cuda"),
    )

    print(f"Total images : {len(full_dataset)}")
    print(f"Train images : {len(train_dataset)}")
    print(f"Val images   : {len(val_dataset)}")
    print(f"Device       : {DEVICE}  |  dtype: {DTYPE}")

    # ---- Model ----
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        BASE_MODEL,
        torch_dtype=DTYPE,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(DEVICE)

    # Freeze everything; only LoRA adapters will be trained
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.unet.requires_grad_(False)

    # ---- LoRA config ----
    # rank 16 gives ~4× more capacity than rank 4 for domain adaptation
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        lora_dropout=LORA_DROPOUT,
    )
    pipe.unet.add_adapter(lora_config)

    trainable_params = [p for p in pipe.unet.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"Trainable LoRA parameters: {n_trainable:,}")

    # ---- Optimizer + LR scheduler ----
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE)

    # Cosine annealing: smoothly decays LR to near-zero over all epochs,
    # avoiding oscillations late in training
    lr_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=NUM_EPOCHS,
        eta_min=1e-8,
    )

    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    pipe.unet.train()

    training_log = []
    global_step  = 0
    best_masked_ssim = -1.0

    for epoch in range(1, NUM_EPOCHS + 1):
        print("\n" + "=" * 80)
        print(f"Epoch {epoch}/{NUM_EPOCHS}  |  LR: {lr_scheduler.get_last_lr()}")

        epoch_losses = []
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            pixel_values = batch["pixel_values"].to(DEVICE, dtype=DTYPE)
            masked_image = batch["masked_image"].to(DEVICE, dtype=DTYPE)
            mask         = batch["mask"].to(DEVICE, dtype=DTYPE)
            prompts      = batch["prompt"]

            # ---- Encode images to latent space (frozen VAE) ----
            with torch.no_grad():
                latents = pipe.vae.encode(pixel_values).latent_dist.sample()
                if torch.isnan(latents).any():
                    print("WARNING: NaN in latents — skipping batch.")
                    optimizer.zero_grad()
                    continue
                latents *= pipe.vae.config.scaling_factor

                masked_latents = pipe.vae.encode(masked_image).latent_dist.sample()
                if torch.isnan(masked_latents).any():
                    print("WARNING: NaN in masked_latents — skipping batch.")
                    optimizer.zero_grad()
                    continue
                masked_latents *= pipe.vae.config.scaling_factor

                # Resize mask from 512×512 → 64×64 (latent resolution)
                mask_resized = F.interpolate(
                    mask, size=latents.shape[-2:], mode="nearest"
                )

                # Encode text prompt (frozen text encoder)
                text_inputs = pipe.tokenizer(
                    prompts,
                    padding="max_length",
                    max_length=pipe.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(DEVICE)
                encoder_hidden_states = pipe.text_encoder(text_inputs)[0]

            # ---- Diffusion forward process ----
            noise     = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=DEVICE,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # 9-channel SD-inpainting input:
            # [noisy_latent(4) | mask(1) | masked_latent(4)]
            model_input = torch.cat(
                [noisy_latents, mask_resized, masked_latents], dim=1
            )

            # ---- UNet forward (LoRA layers are active) ----
            noise_pred = pipe.unet(
                model_input,
                timesteps,
                encoder_hidden_states,
            ).sample

            loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  WARNING: NaN/Inf loss at step {step} — skipping.")
                optimizer.zero_grad()
                continue

            (loss / GRADIENT_ACCUMULATION_STEPS).backward()

            epoch_losses.append(float(loss.detach().cpu()))

            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                if use_wandb:
                    wandb.log({
                        "train/loss":        loss.item(),
                        "train/global_step": global_step,
                        "train/lr":          lr_scheduler.get_last_lr()[0],
                    })

                print(
                    f"  step {global_step:5d} | "
                    f"batch {step+1:4d}/{len(train_loader)} | "
                    f"loss {loss.item():.6f}"
                )

        # Step LR scheduler once per epoch
        lr_scheduler.step()

        mean_train_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        print(f"\nEpoch {epoch} mean train loss: {mean_train_loss:.6f}")

        # ---- Save LoRA checkpoint ----
        epoch_dir = os.path.join(OUTPUT_DIR, f"epoch_{epoch:03d}")
        os.makedirs(epoch_dir, exist_ok=True)
        lora_state_dict = get_peft_model_state_dict(pipe.unet)
        pipe.save_lora_weights(epoch_dir, unet_lora_layers=lora_state_dict)
        print(f"Saved LoRA checkpoint: {epoch_dir}")

        # ---- Validation ----
        val_metrics = {}
        if EVAL_EVERY_EPOCH and len(val_dataset) > 0:
            val_metrics = evaluate(
                pipe=pipe,
                val_loader=val_loader,
                epoch=epoch,
                output_dir=OUTPUT_DIR,
            )

            if use_wandb:
                wandb.log({
                    f"val/{k}": v for k, v in val_metrics.items()
                } | {"epoch": epoch})

            # Save a separate "best model" checkpoint based on masked SSIM
            current_masked_ssim = val_metrics.get("masked_ssim", -1.0)
            if current_masked_ssim > best_masked_ssim:
                best_masked_ssim = current_masked_ssim
                best_dir = os.path.join(OUTPUT_DIR, "best_model")
                os.makedirs(best_dir, exist_ok=True)
                pipe.save_lora_weights(best_dir, unet_lora_layers=lora_state_dict)
                print(
                    f"  *** New best masked_ssim: {best_masked_ssim:.6f} "
                    f"— saved to {best_dir}"
                )

        # ---- Training log ----
        training_log.append({
            "epoch":           epoch,
            "mean_train_loss": mean_train_loss,
            "lr":              lr_scheduler.get_last_lr()[0],
            "validation":      val_metrics,
            "lora_path":       epoch_dir,
        })
        with open(os.path.join(OUTPUT_DIR, "training_log.json"), "w") as f:
            json.dump(training_log, f, indent=4)

    print("\n" + "=" * 80)
    print("Training complete.")
    print(f"Best masked_ssim: {best_masked_ssim:.6f}")
    print(f"All outputs saved to: {OUTPUT_DIR}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()

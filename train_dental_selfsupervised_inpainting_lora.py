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

from diffusers import StableDiffusionInpaintPipeline, DDPMScheduler
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from skimage.metrics import structural_similarity as ssim_metric


# ============================================================
# USER PARAMETERS
# ============================================================

DATA_DIR = "/home/isakov/Desktop/Forensic_identification_Postdoc/Teeth_removal/data_original_and_segmented/"
OUTPUT_DIR = "/home/isakov/Desktop/Forensic_identification_Postdoc/trained_dental_inpainting_lora"

BASE_MODEL = "runwayml/stable-diffusion-inpainting"

IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]

RESOLUTION = 512
TRAIN_SPLIT = 0.85

BATCH_SIZE = 1
NUM_EPOCHS = 10
LEARNING_RATE = 1e-6
GRADIENT_ACCUMULATION_STEPS = 4

RANDOM_SEED = 42

MIN_TOOTH_AREA = 500
MAX_TOOTH_AREA = 50000
TOOTH_MASK_DILATION = 12

LORA_RANK = 4
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

EVAL_EVERY_EPOCH = True
NUM_EVAL_IMAGES_TO_SAVE = 8

DEVICE = "cpu"
DTYPE = torch.float32 


# ============================================================
# DATA HELPERS
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def list_images(folder):
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]


def split_original_and_segmented(img_bgr):
    h, w = img_bgr.shape[:2]
    mid = w // 2
    return img_bgr[:, :mid], img_bgr[:, mid:]


def get_colored_segmentation_mask(seg_bgr):
    b, g, r = cv2.split(seg_bgr.astype(np.int16))
    colorfulness = np.abs(r - g) + np.abs(r - b) + np.abs(g - b)

    mask = (colorfulness > 35).astype(np.uint8) * 255

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def extract_tooth_masks(binary_mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8,
    )

    tooth_masks = []

    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]

        if area < MIN_TOOTH_AREA or area > MAX_TOOTH_AREA:
            continue

        tooth_mask = (labels == label_id).astype(np.uint8) * 255
        tooth_masks.append(tooth_mask)

    return tooth_masks


# ============================================================
# DATASET
# ============================================================

class DentalInpaintingDataset(Dataset):
    def __init__(self, data_dir):
        self.paths = list_images(data_dir)

        if len(self.paths) == 0:
            raise RuntimeError(f"No images found in {data_dir}")

        self.image_transform = transforms.Compose([
            transforms.Resize((RESOLUTION, RESOLUTION)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5],
                                 [0.5, 0.5, 0.5])
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((RESOLUTION, RESOLUTION)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_bgr = cv2.imread(self.paths[idx])

        if img_bgr is None:
            raise RuntimeError(f"Could not read image: {self.paths[idx]}")

        original_bgr, segmented_bgr = split_original_and_segmented(img_bgr)

        binary_seg = get_colored_segmentation_mask(segmented_bgr)
        tooth_masks = extract_tooth_masks(binary_seg)

        if len(tooth_masks) == 0:
            mask = np.zeros(original_bgr.shape[:2], dtype=np.uint8)
        else:
            mask = random.choice(tooth_masks)

        kernel = np.ones((TOOTH_MASK_DILATION, TOOTH_MASK_DILATION), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

        original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)

        image_pil = Image.fromarray(original_rgb)
        mask_pil = Image.fromarray(mask).convert("L")

        image = self.image_transform(image_pil)
        mask_tensor = self.mask_transform(mask_pil)

        mask_tensor = (mask_tensor > 0.5).float()

        masked_image = image * (1.0 - mask_tensor)

        return {
            "pixel_values": image,
            "masked_image": masked_image,
            "mask": mask_tensor,
            "prompt": "grayscale panoramic dental xray, realistic dental radiograph",
            "path": self.paths[idx],
        }


# ============================================================
# METRICS
# ============================================================

def tensor_to_uint8_image(tensor):
    """
    Converts tensor [-1, 1] CHW to uint8 HWC.
    """
    tensor = tensor.detach().cpu().float()
    tensor = (tensor + 1.0) / 2.0
    tensor = tensor.clamp(0, 1)
    array = tensor.permute(1, 2, 0).numpy()
    return (array * 255).astype(np.uint8)


def calculate_metrics(pred_uint8, target_uint8, mask_uint8):
    pred = pred_uint8.astype(np.float32) / 255.0
    target = target_uint8.astype(np.float32) / 255.0
    mask = (mask_uint8 > 0).astype(np.float32)

    mse = float(np.mean((pred - target) ** 2))
    mae = float(np.mean(np.abs(pred - target)))

    psnr = float(20 * np.log10(1.0 / np.sqrt(mse + 1e-8)))

    target_gray = cv2.cvtColor(target_uint8, cv2.COLOR_RGB2GRAY)
    pred_gray = cv2.cvtColor(pred_uint8, cv2.COLOR_RGB2GRAY)

    ssim = float(
        ssim_metric(
            target_gray,
            pred_gray,
            data_range=255,
        )
    )

    mask_3 = mask[..., None]

    masked_pixels = np.sum(mask_3)

    if masked_pixels > 0:
        masked_mse = float(np.sum(((pred - target) ** 2) * mask_3) / masked_pixels)
        masked_mae = float(np.sum(np.abs(pred - target) * mask_3) / masked_pixels)
    else:
        masked_mse = 0.0
        masked_mae = 0.0

    return {
        "mse": mse,
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim,
        "masked_mse": masked_mse,
        "masked_mae": masked_mae,
    }


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(pipe, val_loader, epoch, output_dir):
    pipe.unet.eval()

    eval_dir = os.path.join(output_dir, f"eval_epoch_{epoch}")
    os.makedirs(eval_dir, exist_ok=True)

    all_metrics = []

    for i, batch in enumerate(val_loader):
        pixel_values = batch["pixel_values"].to(DEVICE, dtype=DTYPE)
        mask = batch["mask"].to(DEVICE, dtype=DTYPE)
        masked_image = batch["masked_image"].to(DEVICE, dtype=DTYPE)

        target_uint8 = tensor_to_uint8_image(pixel_values[0])

        masked_for_pipe = tensor_to_uint8_image(masked_image[0])
        mask_uint8 = (mask[0, 0].detach().cpu().numpy() * 255).astype(np.uint8)

        pil_masked = Image.fromarray(masked_for_pipe)
        pil_mask = Image.fromarray(mask_uint8).convert("L")

        result = pipe(
            prompt=batch["prompt"][0],
            image=pil_masked,
            mask_image=pil_mask,
            num_inference_steps=30,
            guidance_scale=7.5,
            strength=1.0,
        ).images[0]

        pred_uint8 = np.array(result)

        metrics = calculate_metrics(
            pred_uint8=pred_uint8,
            target_uint8=target_uint8,
            mask_uint8=mask_uint8,
        )

        all_metrics.append(metrics)

        if i < NUM_EVAL_IMAGES_TO_SAVE:
            cv2.imwrite(
                os.path.join(eval_dir, f"{i}_target.png"),
                cv2.cvtColor(target_uint8, cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                os.path.join(eval_dir, f"{i}_masked_input.png"),
                cv2.cvtColor(masked_for_pipe, cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                os.path.join(eval_dir, f"{i}_prediction.png"),
                cv2.cvtColor(pred_uint8, cv2.COLOR_RGB2BGR),
            )
            cv2.imwrite(
                os.path.join(eval_dir, f"{i}_mask.png"),
                mask_uint8,
            )

    mean_metrics = {}

    for key in all_metrics[0].keys():
        mean_metrics[key] = float(np.mean([m[key] for m in all_metrics]))

    metrics_path = os.path.join(eval_dir, "metrics.json")

    with open(metrics_path, "w") as f:
        json.dump(mean_metrics, f, indent=4)

    print(f"\nValidation metrics epoch {epoch}:")
    for k, v in mean_metrics.items():
        print(f"  {k}: {v:.6f}")

    pipe.unet.train()

    return mean_metrics


# ============================================================
# TRAINING
# ============================================================

def main():
    set_seed(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    dataset = DentalInpaintingDataset(DATA_DIR)

    train_size = int(len(dataset) * TRAIN_SPLIT)
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
    )

    print(f"Total images: {len(dataset)}")
    print(f"Train images: {len(train_dataset)}")
    print(f"Val images: {len(val_dataset)}")
    print(f"Device: {DEVICE}")

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        BASE_MODEL,
        torch_dtype=DTYPE,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(DEVICE)

    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=[
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
        ],
        lora_dropout=LORA_DROPOUT,
    )

    pipe.unet.add_adapter(lora_config)

    trainable_params = [
        p for p in pipe.unet.parameters()
        if p.requires_grad
    ]

    print(f"Trainable LoRA parameters: {sum(p.numel() for p in trainable_params):,}")

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=LEARNING_RATE,
    )

    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    pipe.unet.train()

    training_log = []
    global_step = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        print("\n" + "=" * 80)
        print(f"Epoch {epoch}/{NUM_EPOCHS}")

        epoch_losses = []

        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            pixel_values = batch["pixel_values"].to(DEVICE, dtype=DTYPE)
            masked_image = batch["masked_image"].to(DEVICE, dtype=DTYPE)
            mask = batch["mask"].to(DEVICE, dtype=DTYPE)

            prompts = batch["prompt"]

            with torch.no_grad():
                latents = pipe.vae.encode(pixel_values).latent_dist.sample()
                if torch.isnan(latents).any():
                    raise RuntimeError("NaNs in latents")
                latents = latents * pipe.vae.config.scaling_factor

                masked_latents = pipe.vae.encode(masked_image).latent_dist.sample()
                if torch.isnan(masked_latents).any():
                    raise RuntimeError("NaNs in masked latents")
                masked_latents = masked_latents * pipe.vae.config.scaling_factor

                mask_resized = F.interpolate(
                    mask,
                    size=latents.shape[-2:],
                    mode="nearest",
                )

                text_inputs = pipe.tokenizer(
                    prompts,
                    padding="max_length",
                    max_length=pipe.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(DEVICE)

                encoder_hidden_states = pipe.text_encoder(text_inputs)[0]

            noise = torch.randn_like(latents)

            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=DEVICE,
            ).long()

            noisy_latents = noise_scheduler.add_noise(
                latents,
                noise,
                timesteps,
            )

            model_input = torch.cat(
                [noisy_latents, mask_resized, masked_latents],
                dim=1,
            )

            noise_pred = pipe.unet(
                model_input,
                timesteps,
                encoder_hidden_states,
            ).sample

            loss = F.mse_loss(
                noise_pred.float(),
                noise.float(),
                reduction="mean",
            )

            loss_for_backward = loss / GRADIENT_ACCUMULATION_STEPS
            if torch.isnan(loss) or torch.isinf(loss):
                print("WARNING: NaN/Inf loss detected. Skipping batch.")
                optimizer.zero_grad()
                continue
                
            loss_for_backward.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)

            epoch_losses.append(float(loss.detach().cpu()))

            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                print(
                    f"global_step={global_step}, "
                    f"step={step + 1}/{len(train_loader)}, "
                    f"loss={loss.item():.6f}"
                )

        mean_train_loss = float(np.mean(epoch_losses))

        epoch_dir = os.path.join(OUTPUT_DIR, f"epoch_{epoch}")
        os.makedirs(epoch_dir, exist_ok=True)

        lora_state_dict = get_peft_model_state_dict(pipe.unet)

        pipe.save_lora_weights(
            epoch_dir,
            unet_lora_layers=lora_state_dict,
        )

        print(f"Saved LoRA: {epoch_dir}")
        print(f"Mean train loss: {mean_train_loss:.6f}")

        if EVAL_EVERY_EPOCH and len(val_dataset) > 0:
            val_metrics = evaluate(
                pipe=pipe,
                val_loader=val_loader,
                epoch=epoch,
                output_dir=OUTPUT_DIR,
            )
        else:
            val_metrics = {}

        log_entry = {
            "epoch": epoch,
            "mean_train_loss": mean_train_loss,
            "validation": val_metrics,
            "lora_path": epoch_dir,
        }

        training_log.append(log_entry)

        with open(os.path.join(OUTPUT_DIR, "training_log.json"), "w") as f:
            json.dump(training_log, f, indent=4)

    print("\nTraining finished.")
    print(f"Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

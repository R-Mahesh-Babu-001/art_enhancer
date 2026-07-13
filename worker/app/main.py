from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from torchvision.models import VGG19_Weights, vgg19
from torchvision.transforms import functional as TF

app = FastAPI(title="Manga Forge GPU Worker", version="1.0.0")
LOCK = threading.Lock()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SD_MODEL_ID = os.getenv("SD_MODEL_ID", "stabilityai/stable-diffusion-2-1-base")
HF_TOKEN = os.getenv("HF_TOKEN") or None
PIPE = None
VGG = None
SEINEN_PIPE = None
SEINEN_BASE_MODEL_ID = os.getenv("SEINEN_BASE_MODEL_ID", "Lykon/dreamshaper-8")
SEINEN_CONTROLNET_ID = os.getenv("SEINEN_CONTROLNET_ID", "lllyasviel/control_v11p_sd15s2_lineart_anime")

SEINEN_PROMPT = (
    "masterpiece modern digital seinen realism manga, monochrome hand-drawn 2D characters, "
    "believable anatomy, natural proportions, understated expressions, clean thin linework, "
    "photorealistic detailed architecture and landscapes, accurate perspective, calm "
    "slice-of-life cinematic composition, negative space, smooth grayscale gradients, "
    "soft shadows, subtle digital texture, restrained screentones"
)
SEINEN_NEGATIVE_PROMPT = (
    "photograph, photographic portrait, realistic skin pores, 3D render, color, chibi, "
    "exaggerated anime eyes, shonen action style, thick outlines, flat cel shading, harsh "
    "halftones, messy sketch, distorted anatomy, extra limbs, changed panels, new text, watermark"
)


class WorkRequest(BaseModel):
    mode: str
    input_path: str
    style_path: str | None = None
    output_path: str
    prompt: str = "detailed manga illustration"
    negative_prompt: str = "blurry, artifacts, text, watermark"
    strength: float = Field(0.45, ge=0, le=1)
    guidance: float = Field(7.5, ge=1, le=20)
    steps: int = Field(28, ge=5, le=100)
    seed: int = 42
    style_strength: float = Field(0.75, ge=0, le=1)
    iterations: int = Field(120, ge=20, le=500)


def allowed_path(raw: str) -> Path:
    path = Path(raw).resolve()
    data = Path(os.getenv("DATA_DIR", "/data")).resolve()
    if data not in path.parents:
        raise HTTPException(400, "Worker paths must remain inside the shared data directory")
    return path


def load_rgb(path: Path, max_side: int = 768) -> Image.Image:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    width = max(64, image.width - image.width % 8)
    height = max(64, image.height - image.height % 8)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def get_vgg():
    global VGG
    if VGG is None:
        VGG = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.eval().to(DEVICE)
        for parameter in VGG.parameters():
            parameter.requires_grad_(False)
    return VGG


def features(image: torch.Tensor) -> dict[str, torch.Tensor]:
    layers = {"0": "conv1_1", "5": "conv2_1", "10": "conv3_1", "19": "conv4_1", "21": "conv4_2", "28": "conv5_1"}
    values = {}
    current = image
    for name, layer in get_vgg()._modules.items():
        current = layer(current)
        if name in layers:
            values[layers[name]] = current
    return values


def gram(value: torch.Tensor) -> torch.Tensor:
    _, channels, height, width = value.shape
    flattened = value.view(channels, height * width)
    return flattened @ flattened.t() / (channels * height * width)


def neural_style(request: WorkRequest, source: Path, destination: Path) -> None:
    if not request.style_path:
        raise HTTPException(422, "A style reference is required")
    style_path = allowed_path(request.style_path)
    content_image = load_rgb(source, 640)
    style_image = load_rgb(style_path, 640).resize(content_image.size, Image.Resampling.LANCZOS)

    content = TF.to_tensor(content_image).unsqueeze(0).to(DEVICE)
    style = TF.to_tensor(style_image).unsqueeze(0).to(DEVICE)
    normalization_mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    normalization_std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    normalize = lambda value: (value - normalization_mean) / normalization_std

    with torch.no_grad():
        content_features = features(normalize(content))
        style_grams = {name: gram(value) for name, value in features(normalize(style)).items()}

    # A true restyle should preserve composition without simply painting a thin
    # texture over the source. Strong settings begin from a controlled blend of
    # source structure and noise, allowing the target medium to take over.
    noise = torch.rand_like(content)
    noise_mix = min(0.62, request.style_strength * 0.62)
    target = (content * (1 - noise_mix) + noise * noise_mix).requires_grad_(True)
    optimizer = torch.optim.LBFGS([target], max_iter=1)
    style_layers = ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")
    run = [0]
    while run[0] < request.iterations:
        def closure():
            optimizer.zero_grad()
            target_features = features(normalize(target))
            content_loss = F.mse_loss(target_features["conv4_2"], content_features["conv4_2"])
            style_loss = sum(F.mse_loss(gram(target_features[name]), style_grams[name]) for name in style_layers)
            horizontal = torch.mean(torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1]))
            vertical = torch.mean(torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :]))
            total_variation = horizontal + vertical
            total = (
                content_loss * max(0.02, 1.0 - request.style_strength) * 5
                + style_loss * request.style_strength * 8e6
                + total_variation * 0.08
            )
            total.backward()
            run[0] += 1
            return total
        optimizer.step(closure)
        with torch.no_grad():
            target.clamp_(0, 1)

    TF.to_pil_image(target.detach().cpu().squeeze(0)).save(destination, "PNG")


def get_diffusion_pipe():
    global PIPE
    if PIPE is None:
        try:
            from diffusers import StableDiffusionImg2ImgPipeline
            PIPE = StableDiffusionImg2ImgPipeline.from_pretrained(
                SD_MODEL_ID,
                torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
                token=HF_TOKEN,
                use_safetensors=True,
            )
            PIPE.enable_attention_slicing()
            PIPE.enable_vae_slicing()
            PIPE.to(DEVICE)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load {SD_MODEL_ID}. Stable Diffusion 2.x weights may require a Hugging Face token "
                "and license acceptance. Set HF_TOKEN in .env, then restart the worker. Original error: {exc}"
            ) from exc
    return PIPE


def diffuse(request: WorkRequest, source: Path, destination: Path) -> None:
    initial = load_rgb(source, 768)
    width = max(64, min(768, initial.width) // 64 * 64)
    height = max(64, min(768, initial.height) // 64 * 64)
    initial = initial.resize((width, height), Image.Resampling.LANCZOS)
    generator_device = "cuda" if DEVICE.type == "cuda" else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(request.seed)
    with torch.inference_mode():
        result = get_diffusion_pipe()(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            image=initial,
            strength=request.strength,
            guidance_scale=request.guidance,
            num_inference_steps=request.steps,
            generator=generator,
        ).images[0]
    result.save(destination, "PNG")


def detect_dialogue_regions(rgb: np.ndarray) -> np.ndarray:
    """Find enclosed, predominantly white dialogue and narration regions.

    Text is deliberately not OCR'd or regenerated. The final mask includes the
    white interior, original glyphs, outline, and tail so protected regions can
    be composited back exactly from the source pixels.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    page_area = height * width
    scale = max(3, int(round(min(height, width) / 180)))
    if scale % 2 == 0:
        scale += 1

    near_white = np.uint8(gray >= 232) * 255
    # Do not close the thresholded mask: expanding white pixels across a thin
    # black balloon outline would connect its interior to the page background.
    unified = near_white
    # RETR_LIST is essential: speech balloons are normally nested inside panel
    # contours, so an external-only search silently discards them.
    contours, _ = cv2.findContours(unified, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    protected = np.zeros_like(gray, dtype=np.uint8)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < page_area * 0.0005 or area > page_area * 0.22:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < scale * 6 or h < scale * 6:
            continue
        component = np.zeros_like(gray, dtype=np.uint8)
        cv2.drawContours(component, [contour], -1, 255, thickness=cv2.FILLED)
        pixels = gray[component > 0]
        if pixels.size == 0:
            continue
        white_ratio = float(np.mean(pixels >= 220))
        ink_ratio = float(np.mean(pixels <= 95))
        # Speech bubbles are mostly paper-white but contain a meaningful amount
        # of lettering. This rejects blank gutters and large pale backgrounds.
        if white_ratio < 0.68 or not 0.01 <= ink_ratio <= 0.24:
            continue
        perimeter = cv2.arcLength(contour, True)
        compactness = (4 * np.pi * area / (perimeter * perimeter)) if perimeter else 0
        rectangularity = area / max(1, w * h)
        if compactness < 0.20 or rectangularity < 0.50:
            continue

        # A white region is dialogue only when it contains several glyph-sized
        # dark components. This prevents pale clothing, windows, faces, and
        # bedding from being restored as false speech balloons.
        component_roi = component[y:y + h, x:x + w] > 0
        ink_roi = np.uint8((gray[y:y + h, x:x + w] <= 110) & component_roi)
        count, _, stats, _ = cv2.connectedComponentsWithStats(ink_roi, connectivity=8)
        candidate_area = max(1, w * h)
        glyphs = 0
        for label in range(1, count):
            gx, gy, gw, gh, glyph_area = stats[label]
            relative_area = glyph_area / candidate_area
            if (
                0.00008 <= relative_area <= 0.035
                and gh >= max(2, int(h * 0.018))
                and gh <= h * 0.42
                and gw <= w * 0.48
            ):
                glyphs += 1
        if glyphs < 3:
            continue
        protected = cv2.bitwise_or(protected, component)

    outline_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (scale * 2 + 1, scale * 2 + 1))
    return cv2.dilate(protected, outline_kernel, iterations=1)


def get_seinen_pipe():
    global SEINEN_PIPE
    if SEINEN_PIPE is None:
        try:
            from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline, UniPCMultistepScheduler

            dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32
            controlnet = ControlNetModel.from_pretrained(
                SEINEN_CONTROLNET_ID,
                torch_dtype=dtype,
                variant="fp16" if DEVICE.type == "cuda" else None,
                use_safetensors=True,
                token=HF_TOKEN,
            )
            SEINEN_PIPE = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                SEINEN_BASE_MODEL_ID,
                controlnet=controlnet,
                torch_dtype=dtype,
                variant="fp16" if DEVICE.type == "cuda" else None,
                use_safetensors=True,
                token=HF_TOKEN,
            )
            SEINEN_PIPE.scheduler = UniPCMultistepScheduler.from_config(SEINEN_PIPE.scheduler.config)
            SEINEN_PIPE.enable_attention_slicing("max")
            SEINEN_PIPE.enable_vae_slicing()
            if DEVICE.type == "cuda":
                SEINEN_PIPE.enable_model_cpu_offload()
            else:
                SEINEN_PIPE.to(DEVICE)
        except Exception as exc:
            SEINEN_PIPE = None
            raise RuntimeError(
                "The fixed modern-seinen redraw models could not be loaded. "
                f"Base={SEINEN_BASE_MODEL_ID}; ControlNet={SEINEN_CONTROLNET_ID}. Error: {exc}"
            ) from exc
    return SEINEN_PIPE


def modern_seinen_redraw(source: Path, destination: Path, seed: int = 271828) -> dict[str, float | str]:
    with Image.open(source) as opened:
        original_pil = ImageOps.exif_transpose(opened).convert("RGB")
    original = np.asarray(original_pil)
    original_height, original_width = original.shape[:2]

    # SD 1.5 is native at 512px. A 768px long edge retains page-wide cinematic
    # composition while remaining viable on this laptop's 6 GB GPU.
    long_edge = 768
    ratio = min(1.0, long_edge / max(original_width, original_height))
    target_width = max(256, int(round(original_width * ratio / 64)) * 64)
    target_height = max(256, int(round(original_height * ratio / 64)) * 64)
    initial = original_pil.resize((target_width, target_height), Image.Resampling.LANCZOS)

    initial_gray = cv2.cvtColor(np.asarray(initial), cv2.COLOR_RGB2GRAY)
    softened = cv2.bilateralFilter(initial_gray, 7, 45, 45)
    lines = cv2.Canny(softened, 45, 125, L2gradient=True)
    lines = cv2.dilate(lines, np.ones((2, 2), np.uint8), iterations=1)
    control = Image.fromarray(255 - lines).convert("RGB")

    generator_device = "cuda" if DEVICE.type == "cuda" else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    pipe = get_seinen_pipe()
    with torch.inference_mode():
        generated = pipe(
            prompt=SEINEN_PROMPT,
            negative_prompt=SEINEN_NEGATIVE_PROMPT,
            image=initial,
            control_image=control,
            strength=0.62,
            guidance_scale=8.0,
            controlnet_conditioning_scale=1.05,
            num_inference_steps=30,
            generator=generator,
        ).images[0]

    generated = generated.convert("L").resize((original_width, original_height), Image.Resampling.LANCZOS)
    generated_gray = np.asarray(generated)
    original_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    # Retain a small amount of original micro-line structure after the semantic
    # redraw; the generated gradients remain dominant.
    composed = cv2.addWeighted(generated_gray, 0.86, original_gray, 0.14, 0)
    composed = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(10, 10)).apply(composed)
    output = cv2.cvtColor(composed, cv2.COLOR_GRAY2RGB)

    protected = detect_dialogue_regions(original)
    output[protected > 0] = original[protected > 0]
    Image.fromarray(output).save(destination, "PNG", optimize=True)
    return {
        "protected_ratio": float(np.mean(protected > 0)),
        "renderer": "fixed-controlnet-modern-seinen-realism",
        "base_model": SEINEN_BASE_MODEL_ID,
    }


def signature_manga_style(source: Path, destination: Path) -> dict[str, float]:
    with Image.open(source) as opened:
        original = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
    height, width = original.shape[:2]
    gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)

    # Preserve clean forms while extracting the dense architectural and fabric
    # detail characteristic of the supplied seinen reference.
    smooth = cv2.bilateralFilter(gray, 9, 58, 58)
    clahe = cv2.createCLAHE(clipLimit=1.7, tileGridSize=(8, 8)).apply(smooth)
    edges = cv2.Canny(clahe, 42, 118, L2gradient=True)
    fine = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 7)
    ink = cv2.bitwise_or(edges, cv2.bitwise_and(fine, fine, mask=np.uint8(gray < 150) * 255))

    # Five restrained grayscale bands plus ordered micro-dots produce stable
    # screentones at any resolution without inventing or rewriting dialogue.
    bands = np.select(
        [clahe < 42, clahe < 82, clahe < 132, clahe < 194],
        [38, 108, 170, 220],
        default=250,
    ).astype(np.uint8)
    bayer = np.array([
        [0,32,8,40,2,34,10,42],[48,16,56,24,50,18,58,26],
        [12,44,4,36,14,46,6,38],[60,28,52,20,62,30,54,22],
        [3,35,11,43,1,33,9,41],[51,19,59,27,49,17,57,25],
        [15,47,7,39,13,45,5,37],[63,31,55,23,61,29,53,21],
    ], dtype=np.float32) / 64.0
    threshold = np.tile(bayer, (int(np.ceil(height / 8)), int(np.ceil(width / 8))))[:height, :width]
    tone = clahe.astype(np.float32) / 255.0
    dots = np.where(tone > threshold, 255, 118).astype(np.uint8)
    rendered = cv2.addWeighted(bands, 0.84, dots, 0.16, 0)
    rendered[ink > 0] = np.minimum(rendered[ink > 0], 18)

    # Sparse diagonal hatch in deep midtones gives the reference's hand-inked
    # character while avoiding texture in skies and speech regions.
    yy, xx = np.indices((height, width))
    hatch = (((xx + yy) % 11) == 0) & (clahe > 45) & (clahe < 125)
    rendered[hatch] = np.minimum(rendered[hatch], 105)

    protected = detect_dialogue_regions(original)
    output = cv2.cvtColor(rendered, cv2.COLOR_GRAY2RGB)
    output[protected > 0] = original[protected > 0]
    Image.fromarray(output).save(destination, "PNG", optimize=True)
    return {"protected_ratio": float(np.mean(protected > 0))}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "sd_model": SD_MODEL_ID,
        "token_configured": bool(HF_TOKEN),
        "sd_loaded": PIPE is not None,
        "style_loaded": VGG is not None,
        "seinen_loaded": SEINEN_PIPE is not None,
        "seinen_base_model": SEINEN_BASE_MODEL_ID,
        "seinen_controlnet": SEINEN_CONTROLNET_ID,
        "lazy_loading": True,
    }


@app.post("/process")
def process(request: WorkRequest):
    source = allowed_path(request.input_path)
    destination = allowed_path(request.output_path)
    if not source.is_file():
        raise HTTPException(404, "Source image does not exist")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with LOCK:
            if request.mode == "neural-style":
                neural_style(request, source, destination)
            elif request.mode == "stable-diffusion":
                diffuse(request, source, destination)
            elif request.mode == "signature-style":
                metrics = modern_seinen_redraw(source, destination, seed=request.seed)
            else:
                raise HTTPException(422, "Unsupported GPU pipeline")
        return {"status": "complete", "output_path": str(destination), "device": str(DEVICE), "metrics": locals().get("metrics", {})}
    except HTTPException:
        raise
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise HTTPException(507, "GPU memory was exhausted. Reduce image size, steps, or close other GPU applications.") from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc

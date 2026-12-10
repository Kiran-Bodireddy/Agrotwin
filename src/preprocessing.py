"""Module 1: Image Input, Validation, and Preprocessing."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config


@dataclass
class PreprocessingResult:
    """Outputs of Module 1 preserving original image alongside processed arrays."""

    original_rgb: np.ndarray          # Unmodified RGB image (EXIF-corrected), uint8
    resized_rgb: np.ndarray           # Aspect-preserving resized RGB, uint8
    denoised_rgb: np.ndarray          # Edge-preserving denoised RGB, uint8
    enhanced_rgb: np.ndarray          # Contrast-enhanced (CLAHE on LAB L-channel) RGB, uint8
    normalized_float: np.ndarray      # Float32 normalized to [0.0, 1.0] from enhanced_rgb
    original_size: Tuple[int, int]    # (width, height)
    processed_size: Tuple[int, int]   # (width, height)
    scale_factor: float
    source_name: str


def validate_and_load_image(
    source: Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray],
    source_name: str = "uploaded_image.png",
) -> Tuple[np.ndarray, str]:
    """Validate uploaded image format and decode to RGB uint8 NumPy array."""
    if isinstance(source, np.ndarray):
        if source.ndim != 3 or source.shape[2] not in (3, 4):
            raise ValueError("Input array must have shape (H, W, 3) or (H, W, 4).")
        rgb = source[:, :, :3].astype(np.uint8)
        return rgb, source_name

    if isinstance(source, Image.Image):
        pil_img = ImageOps.exif_transpose(source).convert("RGB")
        return np.array(pil_img, dtype=np.uint8), source_name

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        if path.suffix.lower() not in config.ALLOWED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension '{path.suffix}'. Allowed: {config.ALLOWED_IMAGE_EXTENSIONS}"
            )
        source_name = path.name
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    elif hasattr(source, "read"):
        raw_bytes = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        source_name = getattr(source, "name", source_name)
    else:
        raise TypeError(f"Unsupported image input type: {type(source)}")

    ext = Path(source_name).suffix.lower()
    if ext and ext not in config.ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{ext}'. Allowed formats: {', '.join(config.ALLOWED_IMAGE_EXTENSIONS)}"
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            pil_img = ImageOps.exif_transpose(img).convert("RGB")
            arr = np.array(pil_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file '{source_name}': {exc}") from exc

    if arr.shape[0] < 32 or arr.shape[1] < 32:
        raise ValueError(f"Image resolution {arr.shape[1]}x{arr.shape[0]} is too small (minimum 32x32).")

    return arr, source_name


def resize_preserve_aspect(image_rgb: np.ndarray, max_dim: int = config.MAX_IMAGE_DIM) -> Tuple[np.ndarray, float]:
    """Resize image so max(height, width) <= max_dim while preserving aspect ratio."""
    h, w = image_rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image_rgb.copy(), 1.0
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def apply_clahe_rgb(image_rgb: np.ndarray, clip_limit: float = config.CLAHE_CLIP_LIMIT) -> np.ndarray:
    """Apply CLAHE contrast enhancement on LAB luminance channel without distorting hue."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=config.CLAHE_TILE_GRID)
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_image(
    source: Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray],
    source_name: str = "uploaded_image.png",
    max_dim: int = config.MAX_IMAGE_DIM,
    enable_denoise: bool = True,
    enable_clahe: bool = True,
) -> PreprocessingResult:
    """Execute full Module 1 preprocessing pipeline."""
    original_rgb, resolved_name = validate_and_load_image(source, source_name=source_name)
    orig_h, orig_w = original_rgb.shape[:2]

    resized_rgb, scale = resize_preserve_aspect(original_rgb, max_dim=max_dim)
    proc_h, proc_w = resized_rgb.shape[:2]

    if enable_denoise:
        denoised_rgb = cv2.bilateralFilter(
            resized_rgb,
            d=config.DENOISE_D,
            sigmaColor=config.DENOISE_SIGMA_COLOR,
            sigmaSpace=config.DENOISE_SIGMA_SPACE,
        )
    else:
        denoised_rgb = resized_rgb.copy()

    if enable_clahe:
        enhanced_rgb = apply_clahe_rgb(denoised_rgb)
    else:
        enhanced_rgb = denoised_rgb.copy()

    normalized_float = enhanced_rgb.astype(np.float32) / 255.0

    return PreprocessingResult(
        original_rgb=original_rgb,
        resized_rgb=resized_rgb,
        denoised_rgb=denoised_rgb,
        enhanced_rgb=enhanced_rgb,
        normalized_float=normalized_float,
        original_size=(orig_w, orig_h),
        processed_size=(proc_w, proc_h),
        scale_factor=scale,
        source_name=resolved_name,
    )

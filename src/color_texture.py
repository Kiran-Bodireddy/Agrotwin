"""Module 5: Masked Colour (RGB/HSV) and Texture (LBP/GLCM) Analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


@dataclass
class ColorTextureResult:
    """Visual colour and texture characteristics computed strictly within the leaf mask."""

    green_pct: float
    yellow_pct: float
    brown_pct: float
    dark_region_pct: float
    other_tone_pct: float
    average_brightness: float       # Mean HSV Value [0-255] inside leaf mask
    mean_rgb: List[float]
    mean_hsv: List[float]
    rgb_histograms: Dict[str, List[float]]   # 32-bin normalized histograms for R, G, B
    hsv_histograms: Dict[str, List[float]]   # 32-bin normalized histograms for H, S, V
    lbp_mean: float
    lbp_std: float
    lbp_entropy: float
    lbp_histogram: List[float]
    glcm_contrast: float
    glcm_homogeneity: float
    glcm_energy: float
    glcm_correlation: float
    glcm_dissimilarity: float
    texture_variation_score: float
    visual_char_mask: np.ndarray    # Categorical map (0=bg, 1=green, 2=yellow, 3=brown, 4=dark, 5=other)
    interpretation_note: str


def analyze_color_and_texture(image_rgb: np.ndarray, binary_mask: np.ndarray) -> ColorTextureResult:
    """Compute RGB/HSV colour percentages, colour histograms, LBP, and GLCM inside leaf mask."""
    mask = binary_mask > 0
    total_leaf_px = int(np.count_nonzero(mask))

    if total_leaf_px < 10:
        zeros_32 = [0.0] * 32
        return ColorTextureResult(
            green_pct=0.0,
            yellow_pct=0.0,
            brown_pct=0.0,
            dark_region_pct=0.0,
            other_tone_pct=0.0,
            average_brightness=0.0,
            mean_rgb=[0.0, 0.0, 0.0],
            mean_hsv=[0.0, 0.0, 0.0],
            rgb_histograms={"R": zeros_32, "G": zeros_32, "B": zeros_32},
            hsv_histograms={"H": zeros_32, "S": zeros_32, "V": zeros_32},
            lbp_mean=0.0,
            lbp_std=0.0,
            lbp_entropy=0.0,
            lbp_histogram=[0.0] * 10,
            glcm_contrast=0.0,
            glcm_homogeneity=0.0,
            glcm_energy=0.0,
            glcm_correlation=0.0,
            glcm_dissimilarity=0.0,
            texture_variation_score=0.0,
            visual_char_mask=np.zeros(image_rgb.shape[:2], dtype=np.uint8),
            interpretation_note="Insufficient masked leaf pixels for colour/texture analysis.",
        )

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Mutually exclusive visual colour categories inside leaf mask (OpenCV HSV: H in 0..179, S/V in 0..255)
    dark_mask = mask & (v_ch < 58)
    brown_mask = mask & (~dark_mask) & (h_ch >= 5) & (h_ch <= 21) & (s_ch >= 35) & (v_ch < 185)
    yellow_mask = mask & (~dark_mask) & (~brown_mask) & (h_ch >= 19) & (h_ch <= 34) & (s_ch >= 45)
    green_mask = mask & (~dark_mask) & (~brown_mask) & (~yellow_mask) & (h_ch >= 35) & (h_ch <= 92) & (s_ch >= 25)
    other_mask = mask & (~dark_mask) & (~brown_mask) & (~yellow_mask) & (~green_mask)

    char_map = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
    char_map[green_mask] = 1
    char_map[yellow_mask] = 2
    char_map[brown_mask] = 3
    char_map[dark_mask] = 4
    char_map[other_mask] = 5

    green_pct = 100.0 * np.count_nonzero(green_mask) / total_leaf_px
    yellow_pct = 100.0 * np.count_nonzero(yellow_mask) / total_leaf_px
    brown_pct = 100.0 * np.count_nonzero(brown_mask) / total_leaf_px
    dark_pct = 100.0 * np.count_nonzero(dark_mask) / total_leaf_px
    other_pct = 100.0 * np.count_nonzero(other_mask) / total_leaf_px

    leaf_rgb = image_rgb[mask]
    leaf_hsv = hsv[mask]
    avg_brightness = float(leaf_hsv[:, 2].mean())
    mean_rgb = [round(float(x), 2) for x in leaf_rgb.mean(axis=0)]
    mean_hsv = [round(float(x), 2) for x in leaf_hsv.mean(axis=0)]

    # 32-bin normalized colour histograms inside mask
    rgb_hists = {}
    for idx, ch_name in enumerate(("R", "G", "B")):
        hist, _ = np.histogram(leaf_rgb[:, idx], bins=32, range=(0, 256))
        hist_norm = (hist / max(1, hist.sum())).astype(float).tolist()
        rgb_hists[ch_name] = [round(v, 5) for v in hist_norm]

    hsv_hists = {}
    hsv_ranges = {"H": (0, 180), "S": (0, 256), "V": (0, 256)}
    for idx, (ch_name, rng) in enumerate(hsv_ranges.items()):
        hist, _ = np.histogram(leaf_hsv[:, idx], bins=32, range=rng)
        hist_norm = (hist / max(1, hist.sum())).astype(float).tolist()
        hsv_hists[ch_name] = [round(v, 5) for v in hist_norm]

    # Texture descriptors inside bounding crop of mask
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    lbp_radius = 2
    lbp_points = 8 * lbp_radius
    lbp = local_binary_pattern(gray, P=lbp_points, R=lbp_radius, method="uniform")
    lbp_masked = lbp[mask]
    n_bins = lbp_points + 2
    lbp_hist, _ = np.histogram(lbp_masked, bins=n_bins, range=(0, n_bins))
    lbp_prob = lbp_hist / max(1.0, float(lbp_hist.sum()))
    lbp_entropy = float(-np.sum(lbp_prob * np.log2(lbp_prob + 1e-12)))

    # GLCM on leaf bounding crop quantized to 32 grey levels (fast & robust)
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_gray = gray[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]
    # Fill background in crop with median leaf intensity to suppress background-border step artifacts
    leaf_median_gray = int(np.median(gray[mask]))
    crop_filled = np.where(crop_mask, crop_gray, leaf_median_gray)
    quantized = (crop_filled // 8).astype(np.uint8)  # 32 levels (0..31)

    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    contrast = float(graycoprops(glcm, "contrast").mean())
    homogeneity = float(graycoprops(glcm, "homogeneity").mean())
    energy = float(graycoprops(glcm, "energy").mean())
    correlation = float(graycoprops(glcm, "correlation").mean())
    dissimilarity = float(graycoprops(glcm, "dissimilarity").mean())

    # Combined interpretable texture variation metric (higher = rougher/more heterogeneous surface)
    texture_var = float(np.std(gray[mask]) / 255.0 * 0.5 + min(1.0, contrast / 25.0) * 0.5)

    return ColorTextureResult(
        green_pct=round(green_pct, 2),
        yellow_pct=round(yellow_pct, 2),
        brown_pct=round(brown_pct, 2),
        dark_region_pct=round(dark_pct, 2),
        other_tone_pct=round(other_pct, 2),
        average_brightness=round(avg_brightness, 2),
        mean_rgb=mean_rgb,
        mean_hsv=mean_hsv,
        rgb_histograms=rgb_hists,
        hsv_histograms=hsv_hists,
        lbp_mean=round(float(lbp_masked.mean()), 4),
        lbp_std=round(float(lbp_masked.std()), 4),
        lbp_entropy=round(lbp_entropy, 4),
        lbp_histogram=[round(float(v), 5) for v in lbp_prob],
        glcm_contrast=round(contrast, 4),
        glcm_homogeneity=round(homogeneity, 4),
        glcm_energy=round(energy, 4),
        glcm_correlation=round(correlation, 4),
        glcm_dissimilarity=round(dissimilarity, 4),
        texture_variation_score=round(texture_var, 4),
        visual_char_mask=char_map,
        interpretation_note=(
            "Green, yellow, brown, and dark pixel percentages describe visual colour characteristics "
            "within the segmented leaf mask. Yellow or brown regions are not automatically classified as "
            "disease unless corroborated by trained disease-specific detections."
        ),
    )

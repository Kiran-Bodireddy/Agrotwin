"""Module 2: Leaf Segmentation using Colour/Border Saliency, Morphology, Contours, and GrabCut Fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class SegmentationResult:
    """Outputs of Module 2: Leaf Segmentation."""

    original_rgb: np.ndarray        # Input RGB image (processed resolution)
    binary_mask: np.ndarray         # Binary mask (0 or 255 uint8)
    transparent_rgba: np.ndarray    # Extracted leaf with alpha channel (RGBA uint8)
    boundary_overlay: np.ndarray    # Original RGB with contour boundary and dimmed background
    leaf_area_ratio: float          # Fraction of image pixels covered by segmented leaf
    method_used: str                # Description of segmentation strategy used
    fallback_used: bool
    quality_note: str


def _compute_border_background_distance(
    lab: np.ndarray,
    colour_score: np.ndarray,
    border_px: int = 10,
) -> np.ndarray:
    """Measure pixel dissimilarity in CIELAB against non-foliar border pixels."""
    h, w = lab.shape[:2]
    b = max(2, min(border_px, h // 10, w // 10))
    top = lab[:b, :, :].reshape(-1, 3)
    bottom = lab[-b:, :, :].reshape(-1, 3)
    left = lab[:, :b, :].reshape(-1, 3)
    right = lab[:, -b:, :].reshape(-1, 3)
    border_samples = np.vstack([top, bottom, left, right]).astype(np.float32)

    c_top = colour_score[:b, :].ravel()
    c_bot = colour_score[-b:, :].ravel()
    c_left = colour_score[:, :b].ravel()
    c_right = colour_score[:, -b:].ravel()
    border_c = np.concatenate([c_top, c_bot, c_left, c_right])

    # If leaf touches parts of the border, sample background from non-foliar border pixels (lowest 40% leaf score)
    cutoff = float(np.percentile(border_c, 40.0))
    non_leaf = border_samples[border_c <= cutoff]
    bg_samples = non_leaf if len(non_leaf) >= 20 else border_samples

    median_bg = np.median(bg_samples, axis=0)
    mad_bg = np.median(np.abs(bg_samples - median_bg), axis=0) + 6.0
    diff = np.abs(lab.astype(np.float32) - median_bg) / mad_bg
    dist = np.sqrt(np.sum(diff ** 2, axis=2))
    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return dist_norm


def _compute_leaf_colour_score(image_rgb: np.ndarray) -> np.ndarray:
    """Score pixels likely belonging to leaf tissue (healthy green, dark shaded green,
    chlorotic yellow, or necrotic brown lesions) while suppressing warm skin/neutral backgrounds.
    """
    rgb_f = image_rgb.astype(np.float32) / 255.0
    r, g, b = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]

    # Excess Green + CIELAB a* green-magenta axis (skin has high +a*, foliage has low/negative a*)
    exg = 2.0 * g - r - b
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a_ch = lab[:, :, 1]  # < 128 is green, > 135 is red/magenta/skin

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Core green/yellow-green/dark-green foliage (including shadowed dark green V>=18)
    green_yellow = ((h_ch >= 16) & (h_ch <= 98) & (s_ch >= 22) & (v_ch >= 18)).astype(np.float32)
    # Brown/olive necrotic lesions (adjacent to foliage: moderate hue without bright pink skin bias)
    necrotic_brown = ((h_ch >= 8) & (h_ch < 22) & (s_ch >= 25) & (v_ch >= 18) & (v_ch <= 175) & (a_ch <= 142)).astype(np.float32)

    # Suppress out-of-focus smooth bokeh background slightly using local sharpness
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
    sharp = np.clip(cv2.GaussianBlur(np.sqrt(grad), (15, 15), 0) / 35.0, 0.0, 1.0)

    veg_norm = np.clip((exg + 0.20) / 0.80, 0.0, 1.0)
    a_green = np.clip((136.0 - a_ch) / 28.0, 0.0, 1.0)
    base_col = 0.38 * veg_norm + 0.24 * a_green + 0.38 * np.maximum(green_yellow, 0.90 * necrotic_brown)
    score = base_col * (0.78 + 0.22 * sharp)
    return (np.clip(score, 0.0, 1.0) * 255).astype(np.uint8)


def _select_main_leaf_component(mask: np.ndarray) -> np.ndarray:
    """Keep dominant foreground leaf component(s) and bridge/fill internal lesion gaps."""
    h, w = mask.shape[:2]
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    cx_img, cy_img = w / 2.0, h / 2.0
    max_dist = np.hypot(cx_img, cy_img) + 1e-6
    best_label = -1
    best_score = -1.0
    best_area = 0

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 0.005 * h * w:
            continue
        cx, cy = centroids[lbl]
        center_weight = 1.0 - 0.45 * (np.hypot(cx - cx_img, cy - cy_img) / max_dist)
        score = area * center_weight
        if score > best_score:
            best_score = score
            best_label = lbl
            best_area = area

    if best_label == -1:
        return np.zeros_like(mask)

    # Also retain large adjacent leaf lobes (e.g., upper/lower lobes split by a dark necrotic lesion)
    keep = np.zeros_like(mask)
    min_secondary_area = max(int(0.03 * h * w), int(0.18 * best_area))
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if lbl == best_label or area >= min_secondary_area:
            keep[labels == lbl] = 255

    # Fill internal holes (e.g., dark necrotic spots inside the leaf blade)
    # and close narrow bays where a marginal necrotic lesion touches the leaf edge
    k_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    bridged = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, k_bridge)
    contours, _ = cv2.findContours(bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(keep)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    # Trim excess outward morphological bulge outside the bridged contours while keeping filled holes/lesions
    return cv2.bitwise_or(keep, cv2.bitwise_and(filled, bridged))


def _refine_with_grabcut(
    image_rgb: np.ndarray,
    rough_mask: np.ndarray,
    colour_score: np.ndarray,
) -> np.ndarray:
    """Refine mask boundaries using GrabCut initialized from colour + morphological trimap."""
    h, w = image_rgb.shape[:2]
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))

    sure_fg = cv2.erode(rough_mask, kernel_erode, iterations=1)
    prob_area = cv2.dilate(rough_mask, kernel_dilate, iterations=1)

    # Only mark distant pixels as hard background if they also have very low foliar colour score
    gc_mask[(prob_area == 0) & (colour_score < 85)] = cv2.GC_BGD
    gc_mask[rough_mask > 0] = cv2.GC_PR_FGD
    gc_mask[colour_score >= 165] = cv2.GC_PR_FGD
    gc_mask[sure_fg > 0] = cv2.GC_FGD

    if np.sum((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) < 20:
        return rough_mask
    if np.sum((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)) < 20:
        return rough_mask

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)

    refined = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return refined


def _grabcut_rect_fallback(image_rgb: np.ndarray) -> np.ndarray:
    """Fallback segmentation using centered GrabCut rectangle when colour thresholding fails."""
    h, w = image_rgb.shape[:2]
    margin_x = max(4, int(w * 0.08))
    margin_y = max(4, int(h * 0.08))
    rect = (margin_x, margin_y, max(10, w - 2 * margin_x), max(10, h - 2 * margin_y))

    gc_mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.grabCut(bgr, gc_mask, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)
    mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return mask


def segment_leaf(
    image_rgb: np.ndarray,
    use_grabcut_refinement: bool = True,
) -> SegmentationResult:
    """Segment the primary leaf from background and generate all 4 required visual outputs."""
    h, w = image_rgb.shape[:2]
    total_px = float(h * w)

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    colour_score = _compute_leaf_colour_score(image_rgb)
    bg_dist = _compute_border_background_distance(lab, colour_score)

    # Combine plant-tissue colour cues (stronger weight so leaf lobes & brown lesions stay unified) and border saliency
    combined = cv2.addWeighted(colour_score, 0.65, bg_dist, 0.35, 0)
    combined_blur = cv2.GaussianBlur(combined, (5, 5), 0)
    _, otsu_mask = cv2.threshold(combined_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphological cleanup + wider closing to bridge internal brown lesions across leaf blade
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    clean_mask = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, k_open)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, k_close)
    clean_mask = _select_main_leaf_component(clean_mask)

    area_ratio = float(np.count_nonzero(clean_mask)) / total_px
    fallback_used = False
    method_used = "LAB Border-Saliency + HSV Leaf-Cue + Otsu + Morphology"
    quality_note = "Segmentation succeeded cleanly."

    if use_grabcut_refinement and 0.04 <= area_ratio <= 0.94:
        try:
            gc_refined = _refine_with_grabcut(image_rgb, clean_mask, colour_score)
            gc_refined = cv2.morphologyEx(gc_refined, cv2.MORPH_CLOSE, k_close)
            gc_refined = _select_main_leaf_component(gc_refined)
            gc_ratio = float(np.count_nonzero(gc_refined)) / total_px
            if 0.04 <= gc_ratio <= 0.96:
                clean_mask = gc_refined
                area_ratio = gc_ratio
                method_used += " + GrabCut Refinement"
        except Exception:
            pass

    # Fallback 1: GrabCut centered rectangle if initial mask failed
    if area_ratio < 0.03 or area_ratio > 0.96:
        fallback_used = True
        try:
            fb_mask = _grabcut_rect_fallback(image_rgb)
            fb_mask = _select_main_leaf_component(fb_mask)
            fb_ratio = float(np.count_nonzero(fb_mask)) / total_px
            if 0.03 <= fb_ratio <= 0.96:
                clean_mask = fb_mask
                area_ratio = fb_ratio
                method_used = "GrabCut Rectangle Fallback"
                quality_note = "Primary colour/saliency segmentation was uncertain; used GrabCut rectangle fallback."
        except Exception:
            pass

    # Fallback 2: Central ellipse emergency fallback if image has extreme uniform/ambiguous background
    if area_ratio < 0.03 or area_ratio > 0.96:
        fallback_used = True
        clean_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(clean_mask, (w // 2, h // 2), (int(w * 0.36), int(h * 0.40)), 0, 0, 360, 255, -1)
        area_ratio = float(np.count_nonzero(clean_mask)) / total_px
        method_used = "Central Elliptical ROI Fallback"
        quality_note = (
            "Automatic background separation could not isolate clear leaf boundaries; "
            "applied conservative central ROI fallback."
        )

    # Smooth mask edges slightly for clean alpha compositing
    alpha = cv2.GaussianBlur(clean_mask, (5, 5), 0)
    alpha = np.where(clean_mask > 0, np.maximum(alpha, 180), 0).astype(np.uint8)
    alpha[clean_mask == 255] = 255

    transparent_rgba = np.dstack([image_rgb, alpha])

    # Boundary overlay: dim background & draw vivid contour line
    dimmed = (image_rgb.astype(np.float32) * 0.35).astype(np.uint8)
    boundary_overlay = np.where(clean_mask[:, :, None] > 0, image_rgb, dimmed)
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(boundary_overlay, contours, -1, (0, 230, 118), thickness=max(2, min(h, w) // 180))

    return SegmentationResult(
        original_rgb=image_rgb,
        binary_mask=clean_mask,
        transparent_rgba=transparent_rgba,
        boundary_overlay=boundary_overlay,
        leaf_area_ratio=area_ratio,
        method_used=method_used,
        fallback_used=fallback_used,
        quality_note=quality_note,
    )

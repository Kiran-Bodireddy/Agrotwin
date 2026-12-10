"""Module 4: Leaf Morphological and Venation Approximation Analysis (pixel-unit measurements)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.filters import frangi


@dataclass
class MorphologyResult:
    """Morphological measurements reported strictly in pixel units."""

    area_px: float
    perimeter_px: float
    length_px: float
    width_px: float
    aspect_ratio: float
    compactness: float              # Isoperimetric quotient: 4*pi*area / perimeter^2 (1.0 = circle)
    solidity: float                 # area / convex_hull_area
    symmetry_score: float           # Bilateral overlap across major principal axis (0.0 to 1.0)
    principal_angle_deg: float
    contour_count: int
    vein_density_index: float       # Relative proportion of strong internal ridge responses
    measurement_unit_note: str
    morphology_overlay_rgb: np.ndarray
    vein_map: np.ndarray            # Grayscale 0-255 detected internal vein/ridge map


def _compute_symmetry_score(mask: np.ndarray, center: Tuple[float, float], angle_deg: float) -> float:
    """Rotate leaf mask to align major axis vertically, reflect horizontally, and compute IoU."""
    h, w = mask.shape[:2]
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    aligned = cv2.warpAffine(mask, rot_mat, (w, h), flags=cv2.INTER_NEAREST)
    ys, xs = np.where(aligned > 0)
    if len(xs) < 10:
        return 0.0
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    crop = (aligned[y_min : y_max + 1, x_min : x_max + 1] > 0)
    flipped = np.fliplr(crop)
    intersection = np.logical_and(crop, flipped).sum()
    union = np.logical_or(crop, flipped).sum()
    return float(intersection / union) if union > 0 else 0.0


def _detect_vein_structures(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
) -> Tuple[np.ndarray, float]:
    """Approximate secondary veins using ridge/Frangi filtering inside eroded leaf mask."""
    # Green/LAB contrast enhances plant venation
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0]
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_ch)

    # Erode mask to ignore leaf outer boundary edge artifacts
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inner_mask = cv2.erode(mask, k_erode, iterations=1)

    norm = clahe.astype(np.float32) / 255.0
    # Detect both bright and dark thin tubular vein structures via Frangi filter
    ridges_dark = frangi(norm, sigmas=range(1, 4), black_ridges=True)
    ridges_light = frangi(norm, sigmas=range(1, 4), black_ridges=False)
    combined = np.maximum(ridges_dark, ridges_light)
    combined = np.where(inner_mask > 0, combined, 0.0)

    max_val = float(combined.max())
    if max_val > 1e-8:
        vein_u8 = np.clip((combined / max_val) * 255.0, 0, 255).astype(np.uint8)
    else:
        vein_u8 = np.zeros_like(mask)

    # Keep top ridge responses inside leaf
    active_veins = vein_u8 > 55
    inner_pixels = max(1, int(np.count_nonzero(inner_mask)))
    vein_density = float(np.count_nonzero(active_veins) / inner_pixels)
    return vein_u8, vein_density


def analyze_morphology(image_rgb: np.ndarray, binary_mask: np.ndarray) -> MorphologyResult:
    """Compute morphological features and main/secondary vein approximations in pixel units."""
    mask_bin = (binary_mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        empty_overlay = image_rgb.copy()
        return MorphologyResult(
            area_px=0.0,
            perimeter_px=0.0,
            length_px=0.0,
            width_px=0.0,
            aspect_ratio=0.0,
            compactness=0.0,
            solidity=0.0,
            symmetry_score=0.0,
            principal_angle_deg=0.0,
            contour_count=0,
            vein_density_index=0.0,
            measurement_unit_note=(
                "All measurements are in pixel units (px / px^2). "
                "Real-world metric dimensions require a physical calibration reference."
            ),
            morphology_overlay_rgb=empty_overlay,
            vein_map=np.zeros(image_rgb.shape[:2], dtype=np.uint8),
        )

    main_contour = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(main_contour))
    perimeter_px = float(cv2.arcLength(main_contour, True))

    # Minimum area rotated bounding box -> length (major) and width (minor)
    rect = cv2.minAreaRect(main_contour)
    (cx, cy), (rw, rh), angle = rect
    length_px = float(max(rw, rh))
    width_px = float(min(rw, rh))
    aspect_ratio = float(length_px / width_px) if width_px > 1e-6 else 0.0

    compactness = float((4.0 * np.pi * area_px) / (perimeter_px ** 2)) if perimeter_px > 1e-6 else 0.0
    hull = cv2.convexHull(main_contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area_px / hull_area) if hull_area > 1e-6 else 0.0

    # PCA on foreground coordinates for robust central vein / major axis orientation
    ys, xs = np.where(mask_bin > 0)
    coords = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    mean_pt = coords.mean(axis=0)
    centered = coords - mean_pt
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major_vec = eigvecs[:, int(np.argmax(eigvals))]
    minor_vec = eigvecs[:, int(np.argmin(eigvals))]

    proj_major = centered @ major_vec
    proj_minor = centered @ minor_vec
    # Recompute span along PCA axis as well if rotated rect is noisy, keeping minAreaRect for standard length/width
    p1_f = mean_pt + proj_major.min() * major_vec
    p2_f = mean_pt + proj_major.max() * major_vec
    p1 = (int(round(p1_f[0])), int(round(p1_f[1])))
    p2 = (int(round(p2_f[0])), int(round(p2_f[1])))

    # Angle to rotate major axis vertically
    principal_angle_deg = float(np.degrees(np.arctan2(major_vec[1], major_vec[0])) - 90.0)
    symmetry_score = _compute_symmetry_score(mask_bin, (float(mean_pt[0]), float(mean_pt[1])), principal_angle_deg)

    vein_map, vein_density = _detect_vein_structures(image_rgb, mask_bin, p1, p2)

    # Render informative morphology & venation overlay
    overlay = image_rgb.copy()
    # Tint secondary vein ridges in cyan-yellow
    vein_highlight = vein_map > 65
    overlay[vein_highlight] = (
        0.45 * overlay[vein_highlight] + 0.55 * np.array([0, 229, 255], dtype=np.float32)
    ).astype(np.uint8)

    # Draw outer contour (green) & convex hull (subtle orange)
    cv2.drawContours(overlay, [hull], -1, (255, 167, 38), 1)
    cv2.drawContours(overlay, [main_contour], -1, (0, 230, 118), 2)

    # Draw rotated bounding box (blue)
    box_pts = np.int32(cv2.boxPoints(rect))
    cv2.drawContours(overlay, [box_pts], 0, (66, 165, 245), 1)

    # Draw approximated central midrib vein clipped inside mask
    midrib_canvas = np.zeros_like(mask_bin)
    cv2.line(midrib_canvas, p1, p2, 255, thickness=2)
    midrib_clipped = cv2.bitwise_and(midrib_canvas, mask_bin)
    overlay[midrib_clipped > 0] = (255, 235, 59)

    # Draw minor width axis at centroid
    w1_f = mean_pt + proj_minor.min() * minor_vec
    w2_f = mean_pt + proj_minor.max() * minor_vec
    w1 = (int(round(w1_f[0])), int(round(w1_f[1])))
    w2 = (int(round(w2_f[0])), int(round(w2_f[1])))
    width_canvas = np.zeros_like(mask_bin)
    cv2.line(width_canvas, w1, w2, 255, thickness=1)
    width_clipped = cv2.bitwise_and(width_canvas, mask_bin)
    overlay[width_clipped > 0] = (255, 82, 82)

    return MorphologyResult(
        area_px=round(area_px, 2),
        perimeter_px=round(perimeter_px, 2),
        length_px=round(length_px, 2),
        width_px=round(width_px, 2),
        aspect_ratio=round(aspect_ratio, 3),
        compactness=round(compactness, 4),
        solidity=round(solidity, 4),
        symmetry_score=round(symmetry_score, 4),
        principal_angle_deg=round(principal_angle_deg, 2),
        contour_count=len(contours),
        vein_density_index=round(vein_density, 4),
        measurement_unit_note=(
            "All morphological measurements are reported in uncalibrated pixel units (px / px^2). "
            "Physical centimetre values cannot be claimed without an in-frame calibration reference."
        ),
        morphology_overlay_rgb=overlay,
        vein_map=vein_map,
    )

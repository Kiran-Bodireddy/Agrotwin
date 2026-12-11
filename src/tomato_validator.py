"""Data-driven Tomato Leaf Domain Validator (Deep Embedding Prototypes + Botanical Shape OOD Gate)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.models as models
from torchvision import transforms

import config


@dataclass
class TomatoValidationResult:
    """Technical result of tomato-leaf domain verification."""

    is_tomato_leaf: bool
    embedding_similarity: float
    similarity_threshold: float
    shape_mahalanobis: float
    shape_threshold: float
    leaf_coverage_pct: float
    reason: str
    metrics: Dict[str, str]


_PREPROCESS_TFM = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


@lru_cache(maxsize=1)
def _get_embedder() -> torch.nn.Module:
    """Load cached MobileNetV3-Small feature extractor (576-D penultimate pooling)."""
    net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    net.eval()
    return net


def _compose_neutral_backdrop(image_rgb: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
    """Mask out cluttered outdoor backgrounds onto neutral studio gray before embedding."""
    alpha = cv2.GaussianBlur((binary_mask > 0).astype(np.float32), (5, 5), 0)[:, :, None]
    studio_bg = np.full_like(image_rgb, (164, 160, 155), dtype=np.float32)
    blended = image_rgb.astype(np.float32) * alpha + studio_bg * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def extract_leaf_embedding(image_rgb: np.ndarray, binary_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Extract an L2-normalized 576-D visual embedding focused on the segmented leaf."""
    if binary_mask is not None and np.count_nonzero(binary_mask) > 50:
        norm_img = _compose_neutral_backdrop(image_rgb, binary_mask)
        ys, xs = np.where(binary_mask > 0)
        h, w = norm_img.shape[:2]
        pad = 12
        y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
        x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
        crop = norm_img[y1:y2, x1:x2]
    else:
        crop = image_rgb

    tensor = _PREPROCESS_TFM(crop).unsqueeze(0)
    net = _get_embedder()
    with torch.no_grad():
        feats = net.features(tensor)
        pooled = net.avgpool(feats).flatten(1)[0].cpu().numpy().astype(np.float32)
    norm = float(np.linalg.norm(pooled)) + 1e-8
    return pooled / norm


def extract_shape_vector(binary_mask: np.ndarray) -> np.ndarray:
    """Compute morphological shape descriptors [solidity, compactness, hull_perim_ratio, aspect_ratio]."""
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)

    main_cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(main_cnt))
    perim = float(cv2.arcLength(main_cnt, True)) + 1e-6
    hull = cv2.convexHull(main_cnt)
    hull_area = float(cv2.contourArea(hull)) + 1e-6
    hull_perim = float(cv2.arcLength(hull, True)) + 1e-6

    solidity = float(np.clip(area / hull_area, 0.0, 1.0))
    compactness = float((4.0 * np.pi * area) / (perim ** 2))
    hull_perim_ratio = float(perim / hull_perim)  # >1.0 indicates lobed/serrated tomato margins

    rect = cv2.minAreaRect(main_cnt)
    rw, rh = rect[1]
    long_side = max(float(rw), float(rh), 1.0)
    short_side = max(min(float(rw), float(rh)), 1.0)
    aspect_ratio = float(long_side / short_side)
    return np.array([solidity, compactness, hull_perim_ratio, aspect_ratio], dtype=np.float32)


def _foliar_color_ratio(image_rgb: np.ndarray, binary_mask: np.ndarray) -> float:
    """Compute fraction of segmented foreground pixels falling in plant foliar hue/tone ranges."""
    mask_bool = binary_mask > 0
    if np.count_nonzero(mask_bool) == 0:
        return 0.0
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0][mask_bool]
    s = hsv[:, :, 1][mask_bool]
    v = hsv[:, :, 2][mask_bool]
    # Plant leaf tones: green/yellow-green/chlorotic yellow/necrotic brown-orange
    foliar = (s >= 22) & (v >= 25) & (((h >= 10) & (h <= 98)) | (v < 75))
    return float(np.mean(foliar))


def validate_tomato_leaf(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    leaf_area_ratio: float,
    profile_path: Optional[Path] = None,
) -> TomatoValidationResult:
    """Verify whether an image belongs to the empirical Tomato Leaf domain."""
    prof_path = Path(profile_path) if profile_path else config.TOMATO_DOMAIN_PROFILE
    coverage_pct = float(leaf_area_ratio * 100.0)
    foliar_ratio = _foliar_color_ratio(image_rgb, binary_mask)

    if leaf_area_ratio < 0.03 or np.count_nonzero(binary_mask) < 800:
        return TomatoValidationResult(
            is_tomato_leaf=False,
            embedding_similarity=0.0,
            similarity_threshold=0.0,
            shape_mahalanobis=99.0,
            shape_threshold=0.0,
            leaf_coverage_pct=round(coverage_pct, 1),
            reason=f"No distinct leaf foreground detected (coverage {coverage_pct:.1f}%).",
            metrics={
                "tomato_match": "Rejected (No Leaf)",
                "leaf_coverage": f"{coverage_pct:.1f}%",
            },
        )

    if foliar_ratio < 0.18:
        return TomatoValidationResult(
            is_tomato_leaf=False,
            embedding_similarity=0.0,
            similarity_threshold=0.0,
            shape_mahalanobis=99.0,
            shape_threshold=0.0,
            leaf_coverage_pct=round(coverage_pct, 1),
            reason=f"Foreground does not match plant foliar pigmentation (foliar share {foliar_ratio:.1%}).",
            metrics={
                "tomato_match": "Rejected (Non-Foliar)",
                "foliar_share": f"{foliar_ratio:.1%}",
            },
        )

    if not prof_path.exists():
        # Profile not calibrated yet — do not fabricate an arbitrary threshold
        return TomatoValidationResult(
            is_tomato_leaf=True,
            embedding_similarity=1.0,
            similarity_threshold=0.0,
            shape_mahalanobis=0.0,
            shape_threshold=0.0,
            leaf_coverage_pct=round(coverage_pct, 1),
            reason="Domain profile not calibrated yet; proceeding.",
            metrics={"tomato_match": "Unverified (No Profile)"},
        )

    prof = np.load(str(prof_path))
    centroids = prof["centroids"]          # (K, 576) L2-normalized
    sim_thresh = float(prof["sim_threshold"])
    shape_mean = prof["shape_mean"]        # (4,)
    shape_inv_cov = prof["shape_inv_cov"]  # (4, 4)
    shape_thresh = float(prof["shape_threshold"])
    sol_upper = float(prof["sol_upper"]) if "sol_upper" in prof else 0.96
    hull_lower = float(prof["hull_lower"]) if "hull_lower" in prof else 1.09
    ar_upper = float(prof["ar_upper"]) if "ar_upper" in prof else 2.60

    # Multi-crop leaflet prototype matching: handles both single leaflets and compound pinnate tomato leaves
    norm_img = _compose_neutral_backdrop(image_rgb, binary_mask)
    ys, xs = np.where(binary_mask > 0)
    h, w = norm_img.shape[:2]
    y1, y2 = max(0, int(ys.min()) - 10), min(h, int(ys.max()) + 10)
    x1, x2 = max(0, int(xs.min()) - 10), min(w, int(xs.max()) + 10)
    cw, ch = max(1, x2 - x1), max(1, y2 - y1)

    ym, xm = (y1 + y2) // 2, (x1 + x2) // 2
    sims = [float(np.max(centroids @ extract_leaf_embedding(image_rgb, binary_mask)))]
    sub_boxes = [
        (y1, y2, x1, x1 + max(40, int(cw * 0.58))),
        (y1, y2, x1 + int(cw * 0.42), x2),
        (y1 + int(ch * 0.12), max(y1 + 20, y2 - int(ch * 0.12)), x1 + int(cw * 0.12), max(x1 + 20, x2 - int(cw * 0.12))),
        (y1 + int(ch * 0.22), max(y1 + 24, y2 - int(ch * 0.22)), x1 + int(cw * 0.22), max(x1 + 24, x2 - int(cw * 0.22))),
        (y1, ym, x1, xm),
        (y1, ym, xm, x2),
        (ym, y2, x1, xm),
        (ym, y2, xm, x2),
    ]
    for r0, r1, c0, c1 in sub_boxes:
        if (r1 - r0) >= 32 and (c1 - c0) >= 32 and np.count_nonzero(binary_mask[r0:r1, c0:c1]) > 150:
            sub = norm_img[r0:r1, c0:c1]
            sims.append(float(np.max(centroids @ extract_leaf_embedding(sub, None))))
    max_sim = float(max(sims))

    shape_vec = extract_shape_vector(binary_mask)  # [solidity, compactness, hull_perim_ratio, aspect_ratio]
    solidity, _, hull_perim_ratio, aspect_ratio = [float(v) for v in shape_vec]
    diff = shape_vec - shape_mean
    maha_sq = float(diff @ shape_inv_cov @ diff)
    maha = float(np.sqrt(max(0.0, maha_sq)))

    # Detect if zoomed-in macro close-up clips the leaf against the image edges (don't penalize frame edges as smooth margins)
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    perim_border = int(
        np.count_nonzero(mask_u8[0, :])
        + np.count_nonzero(mask_u8[-1, :])
        + np.count_nonzero(mask_u8[:, 0])
        + np.count_nonzero(mask_u8[:, -1])
    )
    is_frame_clipped = (leaf_area_ratio > 0.65) or (perim_border > int(0.35 * (h + w)))

    # Smooth, unlobed, elongated leaves (e.g., mango/banana/willow) lack tomato lobing & serration
    # AND do not strongly match tomato leaflet visual prototypes; compound/close-up tomato leaves are allowed.
    is_smooth_non_tomato = (not is_frame_clipped) and (max_sim < 0.80) and (
        (solidity > sol_upper and hull_perim_ratio < hull_lower)
        or (aspect_ratio > ar_upper and hull_perim_ratio < hull_lower)
    )

    # Joint empirical check: accept if embedding passes sim_thresh OR if strong serrated tomato shape
    # (low Mahalanobis + serrated hull ratio) reinforces near-boundary embedding similarity (e.g. heavy chlorosis/curl).
    strong_tomato_shape = (maha <= shape_thresh) and (hull_perim_ratio >= hull_lower) and (solidity <= sol_upper)
    emb_ok = (max_sim >= sim_thresh) or (strong_tomato_shape and max_sim >= (sim_thresh - 0.08))

    passed = emb_ok and (not is_smooth_non_tomato)
    if passed:
        reason = (
            f"Verified tomato-leaf structure (leaflet similarity {max_sim:.3f} >= {sim_thresh:.3f}, "
            f"margin lobing {hull_perim_ratio:.2f}, solidity {solidity:.2f})."
        )
        badge = f"Tomato Verified ({max_sim:.2f})"
    elif max_sim < sim_thresh:
        reason = (
            f"Rejected: Non-tomato leaf or out-of-domain specimen "
            f"(leaflet similarity {max_sim:.3f} < empirical threshold {sim_thresh:.3f})."
        )
        badge = f"Rejected ({max_sim:.2f} < {sim_thresh:.2f})"
    else:
        reason = (
            f"Rejected: Smooth unlobed leaf morphology lacks tomato leaflet serration/lobing "
            f"(solidity {solidity:.2f} > {sol_upper:.2f}, margin ratio {hull_perim_ratio:.2f} < {hull_lower:.2f})."
        )
        badge = f"Rejected (Smooth Margin)"

    return TomatoValidationResult(
        is_tomato_leaf=passed,
        embedding_similarity=round(max_sim, 4),
        similarity_threshold=round(sim_thresh, 4),
        shape_mahalanobis=round(maha, 3),
        shape_threshold=round(shape_thresh, 3),
        leaf_coverage_pct=round(coverage_pct, 1),
        reason=reason,
        metrics={
            "tomato_match": badge,
            "domain_sim": f"{max_sim:.3f} (min {sim_thresh:.3f})",
            "shape_dist": f"{maha:.2f} (max {shape_thresh:.2f})",
        },
    )


def score_chromatic_health(
    green_pct: float,
    yellow_pct: float,
    brown_pct: float,
    dark_pct: float,
    other_pct: float,
    profile_path: Optional[Path] = None,
) -> Tuple[Optional[float], float]:
    """Evaluate empirical P(healthy) using the fitted masked chromatic LogisticRegression."""
    prof_path = Path(profile_path) if profile_path else config.TOMATO_DOMAIN_PROFILE
    if not prof_path.exists():
        return None, 0.60

    prof = np.load(str(prof_path))
    if "health_coef" not in prof:
        return None, 0.60

    x = np.array([green_pct, yellow_pct, brown_pct, dark_pct, other_pct], dtype=np.float32)
    z = (x - prof["health_mean"]) / (prof["health_scale"] + 1e-8)
    logit_diseased = float(np.dot(prof["health_coef"], z) + prof["health_intercept"][0])
    p_diseased = 1.0 / (1.0 + float(np.exp(-np.clip(logit_diseased, -30.0, 30.0))))
    p_healthy = float(1.0 - p_diseased)
    thresh = float(prof["health_threshold"]) if "health_threshold" in prof else 0.60
    return round(p_healthy, 4), round(thresh, 4)

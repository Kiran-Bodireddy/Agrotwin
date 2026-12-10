"""Module 7: Damage Area Estimation with Strict Separation of Pixel Masks, BBox Coverage, and Visual Estimates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np

import config
from src.disease_detector import DetectionResult


@dataclass
class DamageEstimateResult:
    """Damage estimation summary with transparent provenance and provisional severity category."""

    estimation_mode: str                    # "pixel_disease_mask", "bbox_coverage_plus_visual", "visual_anomaly_estimate"
    pixel_affected_area_pct: Optional[float]  # Only populated if actual pixel-level disease masks exist
    bbox_coverage_pct: Optional[float]      # Union of detection boxes inside leaf / total leaf pixels (NOT surface lesion area)
    visual_anomaly_area_pct: float          # Explicit image-processing visual estimate inside leaf mask
    primary_metric_for_severity_pct: float
    detected_region_count: int
    visual_anomaly_region_count: int
    quadrant_distribution_pct: Dict[str, float]
    severity_category: str                  # "Low visible damage", "Moderate visible damage", "High visible damage"
    thresholds_used: Dict[str, float]
    provisional_disclaimer: str
    anomaly_binary_mask: np.ndarray         # 0/255 binary mask of high-anomaly pixels (for visual overlay)


def _classify_severity(pct: float, low_max: float, mod_max: float) -> str:
    if pct < low_max:
        return "Low visible damage"
    if pct < mod_max:
        return "Moderate visible damage"
    return "High visible damage"


def _compute_quadrant_distribution(region_mask: np.ndarray, leaf_mask: np.ndarray) -> Dict[str, float]:
    """Compute how affected/anomalous pixels are distributed across leaf bounding quadrants."""
    ys, xs = np.where(leaf_mask > 0)
    if len(xs) == 0:
        return {"Top-Left": 0.0, "Top-Right": 0.0, "Bottom-Left": 0.0, "Bottom-Right": 0.0}

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    ym, xm = (y0 + y1) // 2, (x0 + x1) // 2

    reg = region_mask > 0
    total = int(np.count_nonzero(reg))
    if total == 0:
        return {"Top-Left": 0.0, "Top-Right": 0.0, "Bottom-Left": 0.0, "Bottom-Right": 0.0}

    tl = int(np.count_nonzero(reg[y0:ym, x0:xm]))
    tr = int(np.count_nonzero(reg[y0:ym, xm : x1 + 1]))
    bl = int(np.count_nonzero(reg[ym : y1 + 1, x0:xm]))
    br = int(np.count_nonzero(reg[ym : y1 + 1, xm : x1 + 1]))

    return {
        "Top-Left": round(100.0 * tl / total, 1),
        "Top-Right": round(100.0 * tr / total, 1),
        "Bottom-Left": round(100.0 * bl / total, 1),
        "Bottom-Right": round(100.0 * br / total, 1),
    }


def estimate_damage_area(
    binary_mask: np.ndarray,
    anomaly_score_map: np.ndarray,
    detection_result: DetectionResult,
    anomaly_threshold: float = 0.42,
    low_max_pct: float = config.PROVISIONAL_SEVERITY_THRESHOLDS["low_max_pct"],
    moderate_max_pct: float = config.PROVISIONAL_SEVERITY_THRESHOLDS["moderate_max_pct"],
) -> DamageEstimateResult:
    """Estimate visible affected area without conflating bounding boxes with pixel lesion masks."""
    leaf_mask = binary_mask > 0
    h, w = leaf_mask.shape
    total_leaf_px = max(1, int(np.count_nonzero(leaf_mask)))

    # Visual anomaly region mask (explicitly labelled as image-processing visual estimate)
    anom_bin = np.where(leaf_mask & (anomaly_score_map >= anomaly_threshold), 255, 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    anom_bin = cv2.morphologyEx(anom_bin, cv2.MORPH_OPEN, k)
    visual_anomaly_pct = round(100.0 * np.count_nonzero(anom_bin) / total_leaf_px, 2)

    anom_num_labels, _, anom_stats, _ = cv2.connectedComponentsWithStats(anom_bin, connectivity=8)
    visual_region_count = sum(
        1 for lbl in range(1, anom_num_labels) if anom_stats[lbl, cv2.CC_STAT_AREA] >= 15
    )

    pixel_affected_pct: Optional[float] = None
    bbox_coverage_pct: Optional[float] = None
    region_for_quadrants = anom_bin

    # Case 1: Actual pixel-level disease masks (polygon-trained model)
    if detection_result.has_pixel_masks and detection_result.detections:
        disease_mask = np.zeros((h, w), dtype=np.uint8)
        for det in detection_result.detections:
            if det.polygon_xy and len(det.polygon_xy) >= 3:
                pts = np.array(det.polygon_xy, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(disease_mask, [pts], 255)
        disease_in_leaf = np.logical_and(disease_mask > 0, leaf_mask)
        pixel_affected_pct = round(100.0 * np.count_nonzero(disease_in_leaf) / total_leaf_px, 2)
        estimation_mode = "pixel_disease_mask"
        primary_pct = pixel_affected_pct
        detected_count = len(detection_result.detections)
        region_for_quadrants = disease_in_leaf.astype(np.uint8) * 255

    # Case 2: Fine-tuned bounding boxes only -> report bbox coverage separately!
    elif detection_result.model_status == "fine_tuned_yolo" and any(
        d.bbox_xyxy is not None for d in detection_result.detections
    ):
        bbox_union = np.zeros((h, w), dtype=np.uint8)
        for det in detection_result.detections:
            if det.bbox_xyxy is not None:
                x1, y1, x2, y2 = [max(0, int(round(v))) for v in det.bbox_xyxy]
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    bbox_union[y1:y2, x1:x2] = 255
        bbox_in_leaf = np.logical_and(bbox_union > 0, leaf_mask)
        bbox_coverage_pct = round(100.0 * np.count_nonzero(bbox_in_leaf) / total_leaf_px, 2)
        estimation_mode = "bbox_coverage_plus_visual"
        # Use visual anomaly estimate (or bbox coverage if anomaly minimal) while keeping both transparent
        primary_pct = visual_anomaly_pct
        detected_count = len(detection_result.detections)
        region_for_quadrants = bbox_in_leaf.astype(np.uint8) * 255

    # Case 3: No reliable disease-region annotations/detections -> explicit visual estimate
    else:
        estimation_mode = "visual_anomaly_estimate"
        primary_pct = visual_anomaly_pct
        detected_count = visual_region_count

    severity = _classify_severity(primary_pct, low_max_pct, moderate_max_pct)
    quadrants = _compute_quadrant_distribution(region_for_quadrants, binary_mask)

    disclaimer = (
        f"Provisional thresholds (< {low_max_pct}% Low, {low_max_pct}%-{moderate_max_pct}% Moderate, "
        f">= {moderate_max_pct}% High) are configurable research heuristics and are NOT clinically or "
        "agronomically validated."
    )
    if estimation_mode == "bbox_coverage_plus_visual":
        disclaimer += (
            " Bounding-box coverage measures rectangular box overlap with the leaf mask and is reported "
            "separately from actual diseased surface area."
        )
    elif estimation_mode == "visual_anomaly_estimate":
        disclaimer += (
            " No pixel-level or fine-tuned disease-region detections were available; affected area is an "
            "explicitly provisional image-processing visual estimate."
        )

    return DamageEstimateResult(
        estimation_mode=estimation_mode,
        pixel_affected_area_pct=pixel_affected_pct,
        bbox_coverage_pct=bbox_coverage_pct,
        visual_anomaly_area_pct=visual_anomaly_pct,
        primary_metric_for_severity_pct=primary_pct,
        detected_region_count=detected_count,
        visual_anomaly_region_count=visual_region_count,
        quadrant_distribution_pct=quadrants,
        severity_category=severity,
        thresholds_used={"low_max_pct": low_max_pct, "moderate_max_pct": moderate_max_pct},
        provisional_disclaimer=disclaimer,
        anomaly_binary_mask=anom_bin,
    )

"""Module 6: Disease Region & Visual Attention Visualization (distinguishing bbox, attention, and pixel masks)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.disease_detector import DetectionResult, draw_detections_on_image


@dataclass
class VisualizationResult:
    """Visualizations explicitly distinguishing detection boxes, visual attention, and pixel masks."""

    detection_overlay_rgb: np.ndarray        # A. Object detection regions (boxes + labels)
    attention_heatmap_rgb: np.ndarray        # B. Estimated visual attention / anomaly heatmap inside mask
    pixel_segmentation_rgb: Optional[np.ndarray]  # C. Actual pixel-level disease segmentation (ONLY if polygon masks exist)
    combined_visualization_rgb: np.ndarray   # Composite output image
    anomaly_score_map: np.ndarray            # Float32 [0.0, 1.0] inside leaf mask
    has_pixel_level_disease_masks: bool
    distinction_note: str


def compute_visual_anomaly_attention(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    detection_result: DetectionResult,
) -> np.ndarray:
    """Compute an image-based visual anomaly/attention heatmap strictly within the leaf mask.

    Combines:
    1. Chromatic deviation in CIELAB (a*, b*) relative to healthy green leaf tissue.
    2. Local texture/gradient contrast (necrotic spot edges).
    3. Soft spatial prior from any fine-tuned bounding-box detections.
    """
    h, w = image_rgb.shape[:2]
    mask = binary_mask > 0
    if np.count_nonzero(mask) < 10:
        return np.zeros((h, w), dtype=np.float32)

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

    # Identify healthy green reference pixels inside leaf; fallback to leaf median if none
    healthy_ref = mask & (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 55)
    ref_pixels = lab[healthy_ref] if np.count_nonzero(healthy_ref) > 50 else lab[mask]
    ref_ab = np.median(ref_pixels[:, 1:3], axis=0)
    ref_l = float(np.median(ref_pixels[:, 0]))

    # Chromatic shift (chlorosis / browning) + darkening (necrosis)
    ab_dist = np.sqrt(np.sum((lab[:, :, 1:3] - ref_ab) ** 2, axis=2))
    l_drop = np.maximum(0.0, ref_l - lab[:, :, 0]) * 0.45
    color_dev = ab_dist + l_drop

    # Local texture gradient inside leaf (fixed physical scale so clean veins stay low)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    lap_smooth = cv2.GaussianBlur(lap, (11, 11), 0)

    c_norm = np.clip(color_dev / 68.0, 0.0, 1.0)
    t_norm = np.clip(lap_smooth / 55.0, 0.0, 1.0)
    anomaly = 0.80 * c_norm + 0.20 * t_norm

    # Boost attention slightly ONLY for localized non-healthy detections (< 65% of leaf area)
    leaf_area = max(1, int(np.count_nonzero(mask)))
    if detection_result.model_status == "fine_tuned_yolo" and detection_result.detections:
        det_prior = np.zeros((h, w), dtype=np.float32)
        has_local_box = False
        for det in detection_result.detections:
            if "healthy" in det.class_name.lower() or det.bbox_xyxy is None:
                continue
            x1, y1, x2, y2 = [max(0, int(round(v))) for v in det.bbox_xyxy]
            x2, y2 = min(w, x2), min(h, y2)
            box_area = max(0, x2 - x1) * max(0, y2 - y1)
            if x2 > x1 and y2 > y1 and (box_area / float(leaf_area)) < 0.65:
                det_prior[y1:y2, x1:x2] = np.maximum(det_prior[y1:y2, x1:x2], det.confidence)
                has_local_box = True
        if has_local_box:
            det_prior = cv2.GaussianBlur(det_prior, (21, 21), 0)
            anomaly = np.clip(0.85 * anomaly + 0.15 * det_prior, 0.0, 1.0)

    anomaly = np.where(mask, anomaly, 0.0)
    anomaly = cv2.GaussianBlur(anomaly, (9, 9), 0)
    anomaly = np.where(mask, anomaly, 0.0)
    return anomaly.astype(np.float32)


def create_disease_visualizations(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    detection_result: DetectionResult,
) -> VisualizationResult:
    """Generate distinct overlays for (A) detections, (B) visual attention, and (C) pixel masks if available."""
    mask = binary_mask > 0
    detection_overlay = draw_detections_on_image(image_rgb, detection_result.detections)

    anomaly_map = compute_visual_anomaly_attention(image_rgb, binary_mask, detection_result)
    heat_u8 = np.clip(anomaly_map * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    # Blend heatmap only inside leaf mask; keep background dimmed
    dim_bg = (image_rgb.astype(np.float32) * 0.30).astype(np.uint8)
    blended_leaf = cv2.addWeighted(image_rgb, 0.50, heat_rgb, 0.50, 0)
    attention_overlay = np.where(mask[:, :, None], blended_leaf, dim_bg)

    # C. Actual pixel-level disease segmentation ONLY when polygon masks exist
    pixel_seg_rgb: Optional[np.ndarray] = None
    if detection_result.has_pixel_masks:
        pixel_seg_rgb = image_rgb.copy()
        for det in detection_result.detections:
            if det.polygon_xy and len(det.polygon_xy) >= 3:
                pts = np.array(det.polygon_xy, dtype=np.int32).reshape((-1, 1, 2))
                fill = pixel_seg_rgb.copy()
                cv2.fillPoly(fill, [pts], (255, 64, 64))
                pixel_seg_rgb = cv2.addWeighted(fill, 0.45, pixel_seg_rgb, 0.55, 0)
                cv2.polylines(pixel_seg_rgb, [pts], True, (255, 255, 0), 2)

    # Combined visualization: attention overlay + detection boxes + leaf boundary
    combined = draw_detections_on_image(attention_overlay, detection_result.detections)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(combined, contours, -1, (0, 230, 118), 2)

    if detection_result.has_pixel_masks:
        note = (
            "Pixel-level disease masks (C) come from polygon-trained segmentation predictions; "
            "detection boxes (A) and visual anomaly heatmap (B) are also shown."
        )
    else:
        note = (
            "Pixel-level disease segmentation masks are NOT available from this model/dataset format. "
            "Overlay (A) shows object detection bounding boxes (when fine-tuned), while Overlay (B) shows "
            "an estimated image-based visual attention/anomaly heatmap rather than exact lesion boundaries."
        )

    return VisualizationResult(
        detection_overlay_rgb=detection_overlay,
        attention_heatmap_rgb=attention_overlay,
        pixel_segmentation_rgb=pixel_seg_rgb,
        combined_visualization_rgb=combined,
        anomaly_score_map=anomaly_map,
        has_pixel_level_disease_masks=detection_result.has_pixel_masks,
        distinction_note=note,
    )

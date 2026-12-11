"""Shared real-time step-by-step pipeline runner for Web Studio (SSE) and Streamlit."""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Optional

import cv2
import numpy as np
from PIL import Image

import config
from src.color_texture import analyze_color_and_texture
from src.damage_estimator import estimate_damage_area
from src.digital_twin import build_digital_twin
from src.disease_detector import DetectionItem, DetectionResult, DiseaseDetector, draw_detections_on_image
from src.morphology import analyze_morphology
from src.preprocessing import preprocess_image
from src.report_generator import build_diagnostic_report
from src.segmentation import segment_leaf
from src.tomato_validator import validate_tomato_leaf
from src.visualization import create_disease_visualizations


@dataclass(frozen=True)
class PipelineStageSpec:
    """Metadata describing one visual stage of the 8-step diagnostic pipeline."""

    step: int
    key: str
    code: str
    title: str
    subtitle: str
    accent: str
    operations: tuple[str, ...]


PIPELINE_STAGES = [
    PipelineStageSpec(1, "preprocess", "01 · PREPROCESS", "Preprocessing & CLAHE", "EXIF normalization, resize, bilateral denoise & LAB CLAHE", "#ef5533", ("EXIF orientation normalization", "Aspect-preserving resize", "Bilateral denoise + LAB CLAHE")),
    PipelineStageSpec(2, "segment", "02 · SEGMENTATION", "Leaf Segmentation & Gate", "LAB border-saliency, HSV cues, GrabCut & tomato domain gate", "#2f5bff", ("LAB saliency + HSV foliage mask", "Otsu + GrabCut contour refinement", "Tomato leaf domain verification")),
    PipelineStageSpec(3, "detect", "03 · CNN DETECTION", "CNN Disease Detection", "YOLOv8 inference + leaf-mask false-positive filtering", "#ffd84d", ("BGR YOLOv8 multi-class inference", "Leaf-mask box overlap filtering", "Diagnosis status mapping")),
    PipelineStageSpec(4, "morphology", "04 · MORPHOLOGY", "Morphology & Venation", "Pixel-unit geometry, bilateral symmetry & Frangi vein ridges", "#1bc47d", ("Contour area, perimeter & aspect ratio", "Midrib axis & bilateral symmetry", "Multi-scale Frangi venation ridges")),
    PipelineStageSpec(5, "color_texture", "05 · COLOUR & TEXTURE", "Masked Colour & Texture", "Masked RGB/HSV palette, LBP entropy & GLCM surface metrics", "#ee46d3", ("Masked green/yellow/brown shares", "Local Binary Pattern (LBP) entropy", "GLCM contrast, homogeneity & energy")),
    PipelineStageSpec(6, "attention", "06 · ATTENTION MAP", "Visual Attention Heatmap", "Chromatic & texture anomaly score mapping inside lamina", "#18a0fb", ("LAB chromatic deviation scoring", "Local texture anomaly fusion", "Viridis/thermal attention overlay")),
    PipelineStageSpec(7, "damage", "07 · DAMAGE ESTIMATE", "Damage & Severity", "BBox coverage, visual anomaly share & quadrant distribution", "#ef5533", ("Thresholded anomaly area ratio", "Four-quadrant spatial distribution", "Provisional severity grading")),
    PipelineStageSpec(8, "twin_report", "08 · 2.5D DIGITAL TWIN", "2.5D Digital Twin & Report", "Procedural depth relief mesh, underside & health report", "#6465ed", ("Distance-transform laminar dome", "Vein + lesion 2.5D relief mesh", "Markdown, JSON & HTML report")),
]


DIAGNOSIS_DISPLAY_MAP: Dict[str, Dict[str, str]] = {
    "Tomato healthy": {"title": "Healthy Tomato Leaf", "status": "Healthy Foliage"},
    "Tomato Bacterial Spot": {"title": "Bacterial Spot", "status": "Bacterial Infection"},
    "Tomato Early blight": {"title": "Early Blight", "status": "Fungal Infection"},
    "Tomato Late blight": {"title": "Late Blight", "status": "Fungal Infection"},
    "Tomato Leaf Mold": {"title": "Leaf Mold", "status": "Fungal Infection"},
    "Tomato Septoria leaf spot": {"title": "Septoria Leaf Spot", "status": "Fungal Infection"},
    "Tomato Spider mites Two-spotted spider mite": {"title": "Two-Spotted Spider Mite", "status": "Pest Damage"},
    "Tomato Target Spot": {"title": "Target Spot", "status": "Fungal Infection"},
    "Tomato Yellow Leaf Curl Virus": {"title": "Yellow Leaf Curl Virus", "status": "Viral Infection"},
    "Tomato mosaic virus": {"title": "Tomato Mosaic Virus", "status": "Viral Infection"},
}


def format_diagnosis_label(raw_class: str, confidence: float = 0.0) -> Dict[str, str]:
    """Map raw dataset class label to clean tomato diagnosis title and health status."""
    if raw_class in DIAGNOSIS_DISPLAY_MAP:
        return DIAGNOSIS_DISPLAY_MAP[raw_class]
    if raw_class == "No disease region detected":
        return {"title": "Healthy / No Lesions Flagged", "status": "No Active Lesion Detected"}
    clean = raw_class.replace("Tomato ", "").replace("_", " ").strip()
    return {
        "title": clean.title() if clean else "Unknown Specimen",
        "status": "Detected Condition" if confidence > 0 else "Unclassified",
    }


def filter_detections_by_leaf_mask(
    det: DetectionResult,
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    min_overlap: float = config.MIN_LEAF_BOX_OVERLAP,
) -> DetectionResult:
    """Suppress bounding-box false positives that fall predominantly outside the leaf mask."""
    if not det.detections or det.task_type == "classification":
        return det

    h, w = binary_mask.shape[:2]
    mask_bool = binary_mask > 0
    kept: list[DetectionItem] = []

    for item in det.detections:
        if item.bbox_xyxy is None:
            kept.append(item)
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in item.bbox_xyxy]
        x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
        y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
        area = max(1, (x2 - x1) * (y2 - y1))
        overlap_ratio = float(np.count_nonzero(mask_bool[y1:y2, x1:x2])) / float(area)
        if overlap_ratio >= min_overlap:
            kept.append(item)

    if len(kept) == len(det.detections):
        return det

    primary_cls = kept[0].class_name if kept else "No disease region detected"
    primary_conf = kept[0].confidence if kept else 0.0
    annotated = draw_detections_on_image(image_rgb, kept)
    return DetectionResult(
        detections=kept,
        predicted_primary_class=primary_cls,
        primary_confidence=round(primary_conf, 4),
        model_status=det.model_status,
        task_type=det.task_type,
        has_pixel_masks=det.has_pixel_masks,
        annotated_rgb=annotated,
        evaluation_metrics=det.evaluation_metrics,
        limitation_note=det.limitation_note,
    )


def default_pipeline_params() -> Dict[str, Any]:
    """Return default pipeline parameters sourced from config."""
    return {
        "conf_thresh": float(config.CONFIDENCE_THRESHOLD),
        "iou_thresh": float(config.IOU_THRESHOLD),
        "studio_assist": False,
        "max_dim": int(config.MAX_IMAGE_DIM),
        "enable_denoise": True,
        "enable_clahe": True,
        "use_grabcut": True,
        "enforce_tomato_gate": True,
        "anomaly_thresh": 0.42,
        "low_max": float(config.PROVISIONAL_SEVERITY_THRESHOLDS["low_max_pct"]),
        "mod_max": float(config.PROVISIONAL_SEVERITY_THRESHOLDS["moderate_max_pct"]),
    }


def compose_studio_background(image_rgb: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
    """Place segmented leaf onto a neutral studio backdrop for field-photo inference."""
    alpha = cv2.GaussianBlur((binary_mask > 0).astype(np.float32), (5, 5), 0)[:, :, None]
    studio_bg = np.full_like(image_rgb, (164, 160, 155), dtype=np.float32)
    blended = image_rgb.astype(np.float32) * alpha + studio_bg * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def encode_image_data_uri(img_array: np.ndarray, fmt: str = "PNG") -> str:
    """Encode an RGB or RGBA uint8 numpy array into a base64 data URI."""
    mode = "RGBA" if (img_array.ndim == 3 and img_array.shape[2] == 4) else "RGB"
    pil_img = Image.fromarray(img_array.astype(np.uint8), mode=mode)
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def run_pipeline_stream(
    img_source: Any,
    img_name: str,
    params: Optional[Dict[str, Any]] = None,
    detector_factory: Optional[Callable[[float, float, float], DiseaseDetector]] = None,
    include_data_uris: bool = True,
) -> Generator[Dict[str, Any], None, None]:
    """Execute all 8 diagnostic stages and yield real-time stage start/complete events."""
    cfg = {**default_pipeline_params(), **(params or {})}
    timings: Dict[str, float] = {}
    total_t0 = time.perf_counter()

    def _emit_start(spec: PipelineStageSpec, message: str) -> Dict[str, Any]:
        return {
            "event": "step_start",
            "step": spec.step,
            "total_steps": len(PIPELINE_STAGES),
            "key": spec.key,
            "code": spec.code,
            "title": spec.title,
            "subtitle": spec.subtitle,
            "operations": list(spec.operations),
            "accent": spec.accent,
            "progress": int(((spec.step - 1) / len(PIPELINE_STAGES)) * 100),
            "message": message,
        }

    def _emit_done(
        spec: PipelineStageSpec,
        elapsed: float,
        summary: str,
        metrics: Dict[str, Any],
        image_rgb: np.ndarray,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "event": "step_complete",
            "step": spec.step,
            "total_steps": len(PIPELINE_STAGES),
            "key": spec.key,
            "code": spec.code,
            "title": spec.title,
            "subtitle": spec.subtitle,
            "accent": spec.accent,
            "progress": int((spec.step / len(PIPELINE_STAGES)) * 100),
            "elapsed_s": round(elapsed, 3),
            "summary": summary,
            "metrics": metrics,
            "image_rgb": image_rgb,
        }
        if include_data_uris:
            payload["image_uri"] = encode_image_data_uri(image_rgb)
        return payload

    # Step 1: Preprocessing
    s1 = PIPELINE_STAGES[0]
    yield _emit_start(s1, "Validating format, normalizing EXIF orientation, resizing & applying LAB CLAHE...")
    t0 = time.perf_counter()
    prep = preprocess_image(
        img_source,
        source_name=img_name,
        max_dim=int(cfg["max_dim"]),
        enable_denoise=bool(cfg["enable_denoise"]),
        enable_clahe=bool(cfg["enable_clahe"]),
    )
    dt1 = time.perf_counter() - t0
    timings["01_preprocess"] = round(dt1, 3)
    yield _emit_done(
        s1,
        dt1,
        f"Normalized to {prep.resized_rgb.shape[1]}×{prep.resized_rgb.shape[0]} px",
        {
            "resolution": f"{prep.resized_rgb.shape[1]}×{prep.resized_rgb.shape[0]} px",
            "denoise": "On" if cfg["enable_denoise"] else "Off",
            "clahe": "On" if cfg["enable_clahe"] else "Off",
        },
        prep.enhanced_rgb,
    )

    # Step 2: Leaf Segmentation + Tomato Domain Gate
    s2 = PIPELINE_STAGES[1]
    yield _emit_start(s2, "Separating leaf lamina and verifying tomato-leaf domain...")
    t0 = time.perf_counter()
    seg = segment_leaf(prep.enhanced_rgb, use_grabcut_refinement=bool(cfg["use_grabcut"]))
    gate = validate_tomato_leaf(prep.resized_rgb, seg.binary_mask, seg.leaf_area_ratio)
    dt2 = time.perf_counter() - t0
    timings["02_segment"] = round(dt2, 3)

    if cfg.get("enforce_tomato_gate", True) and not gate.is_tomato_leaf:
        yield _emit_done(
            s2,
            dt2,
            gate.reason,
            {
                "frame_coverage": f"{seg.leaf_area_ratio * 100:.1f}%",
                **gate.metrics,
            },
            seg.boundary_overlay,
        )
        rejected_payload: Dict[str, Any] = {
            "event": "domain_rejected",
            "reason": gate.reason,
            "embedding_similarity": gate.embedding_similarity,
            "similarity_threshold": gate.similarity_threshold,
            "shape_mahalanobis": gate.shape_mahalanobis,
            "shape_threshold": gate.shape_threshold,
            "leaf_coverage_pct": gate.leaf_coverage_pct,
            "total_time_s": round(time.perf_counter() - total_t0, 3),
        }
        if include_data_uris:
            rejected_payload["image_uri"] = encode_image_data_uri(seg.boundary_overlay)
        yield rejected_payload
        return

    yield _emit_done(
        s2,
        dt2,
        f"Segmented tomato leaf ({seg.leaf_area_ratio * 100:.1f}% frame) · {gate.metrics.get('tomato_match', '')}",
        {
            "frame_coverage": f"{seg.leaf_area_ratio * 100:.1f}%",
            **gate.metrics,
        },
        seg.boundary_overlay,
    )

    # Step 3: CNN Disease Detection
    s3 = PIPELINE_STAGES[2]
    yield _emit_start(s3, "Running YOLOv8n multi-class inference over leaf specimen...")
    t0 = time.perf_counter()
    weights_mtime = (
        config.FINETUNED_BEST_WEIGHTS.stat().st_mtime
        if config.FINETUNED_BEST_WEIGHTS.exists()
        else 0.0
    )
    if detector_factory is not None:
        detector = detector_factory(float(cfg["conf_thresh"]), float(cfg["iou_thresh"]), weights_mtime)
    else:
        detector = DiseaseDetector(
            conf_threshold=float(cfg["conf_thresh"]),
            iou_threshold=float(cfg["iou_thresh"]),
        )
    inf_img = compose_studio_background(prep.resized_rgb, seg.binary_mask) if cfg["studio_assist"] else prep.resized_rgb
    raw_det = detector.predict(inf_img)
    det = filter_detections_by_leaf_mask(raw_det, prep.resized_rgb, seg.binary_mask)
    diag = format_diagnosis_label(det.predicted_primary_class, det.primary_confidence)
    dt3 = time.perf_counter() - t0
    timings["03_detect"] = round(dt3, 3)
    # Build visualization early so Step 3 & Step 6/7 have overlays ready
    vis = create_disease_visualizations(prep.resized_rgb, seg.binary_mask, det)
    yield _emit_done(
        s3,
        dt3,
        f"{diag['title']} · {diag['status']} ({det.primary_confidence:.1%} conf, {len(det.detections)} region{'s' if len(det.detections) != 1 else ''})",
        {
            "diagnosis": diag["title"],
            "status": diag["status"],
            "confidence": f"{det.primary_confidence:.1%}",
            "regions": len(det.detections),
        },
        vis.detection_overlay_rgb,
    )

    # Step 4: Morphology & Venation
    s4 = PIPELINE_STAGES[3]
    yield _emit_start(s4, "Measuring pixel-unit geometry, bilateral symmetry, midrib axis & Frangi veins...")
    t0 = time.perf_counter()
    morph = analyze_morphology(prep.enhanced_rgb, seg.binary_mask)
    dt4 = time.perf_counter() - t0
    timings["04_morphology"] = round(dt4, 3)
    yield _emit_done(
        s4,
        dt4,
        f"Area {morph.area_px:,.0f} px² · {morph.length_px:.0f}×{morph.width_px:.0f} px · Sym {morph.symmetry_score:.2f}",
        {
            "area_px": f"{morph.area_px:,.0f} px²",
            "dimensions": f"{morph.length_px:.0f}×{morph.width_px:.0f} px",
            "symmetry": f"{morph.symmetry_score:.3f}",
            "vein_density": f"{morph.vein_density_index:.4f}",
        },
        morph.morphology_overlay_rgb,
    )

    # Step 5: Colour & Texture Descriptors
    s5 = PIPELINE_STAGES[4]
    yield _emit_start(s5, "Computing masked RGB/HSV composition, LBP entropy & GLCM surface metrics...")
    t0 = time.perf_counter()
    color_tex = analyze_color_and_texture(prep.resized_rgb, seg.binary_mask)
    if color_tex.green_pct >= config.HEALTHY_GREEN_PCT_THRESHOLD and "healthy" not in det.predicted_primary_class.lower():
        prev_cls = det.predicted_primary_class
        prev_conf = det.primary_confidence
        note = (
            f"Marked Healthy Tomato Leaf because masked green foliage is {color_tex.green_pct:.1f}% "
            f"(>= {config.HEALTHY_GREEN_PCT_THRESHOLD:.1f}% threshold; CNN raw output was '{prev_cls}' at {prev_conf:.1%})."
        )
        det = DetectionResult(
            detections=[],
            predicted_primary_class="Tomato healthy",
            primary_confidence=round(color_tex.green_pct / 100.0, 4),
            model_status=det.model_status,
            task_type=det.task_type,
            has_pixel_masks=False,
            annotated_rgb=prep.resized_rgb.copy(),
            evaluation_metrics=det.evaluation_metrics,
            limitation_note=note,
        )
        vis = create_disease_visualizations(prep.resized_rgb, seg.binary_mask, det)
    dt5 = time.perf_counter() - t0
    timings["05_color_texture"] = round(dt5, 3)
    yield _emit_done(
        s5,
        dt5,
        f"Green {color_tex.green_pct:.1f}% · Yellow {color_tex.yellow_pct:.1f}% · LBP {color_tex.lbp_entropy:.2f}",
        {
            "green_pct": f"{color_tex.green_pct:.1f}%",
            "yellow_pct": f"{color_tex.yellow_pct:.1f}%",
            "brown_dark_pct": f"{color_tex.brown_pct + color_tex.dark_region_pct:.1f}%",
            "lbp_entropy": f"{color_tex.lbp_entropy:.3f}",
        },
        seg.transparent_rgba,
    )

    # Step 6: Visual Attention Heatmap
    s6 = PIPELINE_STAGES[5]
    yield _emit_start(s6, "Mapping localized chromatic & texture anomaly scores inside leaf lamina...")
    t0 = time.perf_counter()
    peak_anom = float(vis.anomaly_score_map[seg.binary_mask > 0].max()) if np.any(seg.binary_mask > 0) else 0.0
    mean_anom = float(vis.anomaly_score_map[seg.binary_mask > 0].mean()) if np.any(seg.binary_mask > 0) else 0.0
    dt6 = time.perf_counter() - t0
    timings["06_attention"] = round(dt6, 3)
    yield _emit_done(
        s6,
        dt6,
        f"Peak anomaly {peak_anom:.2f} · Mean lamina score {mean_anom:.2f}",
        {
            "peak_anomaly": f"{peak_anom:.3f}",
            "mean_anomaly": f"{mean_anom:.3f}",
            "sensitivity": f"{float(cfg['anomaly_thresh']):.2f}",
        },
        vis.attention_heatmap_rgb,
    )

    # Step 7: Damage Estimation
    s7 = PIPELINE_STAGES[6]
    yield _emit_start(s7, "Estimating provisional leaf damage area & spatial quadrant distribution...")
    t0 = time.perf_counter()
    damage = estimate_damage_area(
        binary_mask=seg.binary_mask,
        anomaly_score_map=vis.anomaly_score_map,
        detection_result=det,
        anomaly_threshold=float(cfg["anomaly_thresh"]),
        low_max_pct=float(cfg["low_max"]),
        moderate_max_pct=float(cfg["mod_max"]),
    )
    dt7 = time.perf_counter() - t0
    timings["07_damage"] = round(dt7, 3)
    timings["06_07_vis_damage"] = round(dt6 + dt7, 3)
    yield _emit_done(
        s7,
        dt7,
        f"{damage.severity_category} ({damage.visual_anomaly_area_pct:.1f}% anomaly area)",
        {
            "severity": damage.severity_category,
            "visual_anomaly_pct": f"{damage.visual_anomaly_area_pct:.1f}%",
            "mode": damage.estimation_mode,
        },
        vis.combined_visualization_rgb,
    )

    # Step 8: 2.5D Digital Twin & Diagnostic Report
    s8 = PIPELINE_STAGES[7]
    yield _emit_start(s8, "Synthesizing 2.5D depth relief mesh, volumetric underside & diagnostic report...")
    t0 = time.perf_counter()
    is_healthy_leaf = "healthy" in det.predicted_primary_class.lower()
    twin_fig, twin_res = build_digital_twin(
        image_rgb=prep.resized_rgb,
        binary_mask=seg.binary_mask,
        texture_rgb=prep.resized_rgb,
        anomaly_score_map=vis.anomaly_score_map,
        vein_map=morph.vein_map,
        detections=det.detections,
        surface_mode="texture",
        z_scale=42.0,
        mesh_max_dim=190,
        lesion_relief="depressed",
        show_detection_pins=True,
        camera_preset="isometric",
        show_turntable=True,
        highlight_damage=not is_healthy_leaf,
        damage_threshold=float(cfg["anomaly_thresh"]),
    )
    report = build_diagnostic_report(prep, seg, det, morph, color_tex, damage, twin_res)
    dt8 = time.perf_counter() - t0
    timings["08_twin_report"] = round(dt8, 3)
    yield _emit_done(
        s8,
        dt8,
        f"2.5D mesh {twin_res.grid_shape[1]}×{twin_res.grid_shape[0]} + report ready",
        {
            "mesh_grid": f"{twin_res.grid_shape[1]}×{twin_res.grid_shape[0]}",
            "mean_depth": f"{twin_res.relief_stats.get('mean_normalized_depth', 0.0):.3f}",
            "total_time": f"{time.perf_counter() - total_t0:.2f}s",
        },
        twin_res.depth_preview_rgb,
    )

    yield {
        "event": "pipeline_complete",
        "total_time_s": round(time.perf_counter() - total_t0, 3),
        "timings": timings,
        "artifacts": {
            "prep": prep,
            "seg": seg,
            "det": det,
            "morph": morph,
            "color_tex": color_tex,
            "vis": vis,
            "damage": damage,
            "twin_fig": twin_fig,
            "twin_res": twin_res,
            "report": report,
        },
    }

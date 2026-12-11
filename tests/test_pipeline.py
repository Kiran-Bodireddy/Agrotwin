"""End-to-end verification tests for the Tomato Leaf Health Analysis & 2.5D Digital Twin pipeline."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.color_texture import analyze_color_and_texture
from src.damage_estimator import estimate_damage_area
from src.dataset_manager import create_balanced_subset, inspect_dataset
from src.digital_twin import build_digital_twin
from src.disease_detector import DetectionItem, DetectionResult, DiseaseDetector
from src.morphology import analyze_morphology
from src.pipeline_runner import (
    PIPELINE_STAGES,
    filter_detections_by_leaf_mask,
    format_diagnosis_label,
    run_pipeline_stream,
)
from src.preprocessing import preprocess_image
from src.report_generator import build_diagnostic_report
from src.sample_generator import generate_demo_leaf
from src.segmentation import segment_leaf
from src.visualization import create_disease_visualizations
from studio_server import make_app
from tornado.testing import AsyncHTTPTestCase


class TestLeafPipeline(unittest.TestCase):
    """Verify full image processing, segmentation, morphology, colour/texture, 2.5D twin, and report generation."""

    def test_full_pipeline_on_synthetic_leaves(self) -> None:
        spotted = generate_demo_leaf("spotted")
        healthy = generate_demo_leaf("healthy")

        prep_s = preprocess_image(spotted, source_name="spotted_leaf.png")
        prep_h = preprocess_image(healthy, source_name="healthy_leaf.png")

        self.assertEqual(prep_s.original_rgb.shape, (480, 640, 3))
        self.assertTrue(0.0 <= prep_s.normalized_float.min() <= prep_s.normalized_float.max() <= 1.0)

        seg_s = segment_leaf(prep_s.enhanced_rgb)
        seg_h = segment_leaf(prep_h.enhanced_rgb)
        self.assertGreater(seg_s.leaf_area_ratio, 0.15)
        self.assertLess(seg_s.leaf_area_ratio, 0.70)
        self.assertEqual(seg_s.transparent_rgba.shape[2], 4)

        morph_s = analyze_morphology(prep_s.enhanced_rgb, seg_s.binary_mask)
        self.assertGreater(morph_s.area_px, 10000.0)
        self.assertGreater(morph_s.length_px, morph_s.width_px)
        self.assertGreater(morph_s.symmetry_score, 0.65)
        self.assertIn("pixel", morph_s.measurement_unit_note.lower())

        col_s = analyze_color_and_texture(prep_s.enhanced_rgb, seg_s.binary_mask)
        col_h = analyze_color_and_texture(prep_h.enhanced_rgb, seg_h.binary_mask)
        self.assertGreater(col_h.green_pct, col_s.green_pct)
        self.assertGreater(col_s.brown_pct + col_s.yellow_pct + col_s.dark_region_pct, 5.0)
        self.assertAlmostEqual(
            col_s.green_pct + col_s.yellow_pct + col_s.brown_pct + col_s.dark_region_pct + col_s.other_tone_pct,
            100.0,
            delta=0.2,
        )

        # Simulate a fine-tuned bbox detection vs no pixel masks
        mock_det = DetectionResult(
            detections=[DetectionItem(class_id=0, class_name="Early_Blight", confidence=0.88, bbox_xyxy=[240, 170, 380, 310])],
            predicted_primary_class="Early_Blight",
            primary_confidence=0.88,
            model_status="fine_tuned_yolo",
            task_type="detection",
            has_pixel_masks=False,
            annotated_rgb=prep_s.enhanced_rgb.copy(),
        )
        vis_s = create_disease_visualizations(prep_s.enhanced_rgb, seg_s.binary_mask, mock_det)
        self.assertIsNone(vis_s.pixel_segmentation_rgb)
        self.assertFalse(vis_s.has_pixel_level_disease_masks)

        dmg_s = estimate_damage_area(seg_s.binary_mask, vis_s.anomaly_score_map, mock_det)
        self.assertEqual(dmg_s.estimation_mode, "bbox_coverage_plus_visual")
        self.assertIsNone(dmg_s.pixel_affected_area_pct)
        self.assertIsNotNone(dmg_s.bbox_coverage_pct)
        self.assertIn(dmg_s.severity_category, ("Low visible damage", "Moderate visible damage", "High visible damage"))

        fig, twin_res = build_digital_twin(
            image_rgb=prep_s.resized_rgb,
            binary_mask=seg_s.binary_mask,
            texture_rgb=vis_s.combined_visualization_rgb,
            anomaly_score_map=vis_s.anomaly_score_map,
            vein_map=morph_s.vein_map,
            detections=mock_det.detections,
        )
        self.assertGreaterEqual(len(fig.data), 2)
        self.assertEqual(twin_res.depth_map.shape, seg_s.binary_mask.shape)

        report = build_diagnostic_report(prep_s, seg_s, mock_det, morph_s, col_s, dmg_s, twin_res)
        parsed_json = json.loads(report.json_text)
        self.assertIn("morphology_pixel_units", parsed_json)
        self.assertIn("Tomato Leaf Health", report.markdown_text)
        self.assertIn("<!DOCTYPE html>", report.html_text)

    def test_detector_honest_fallback_without_trained_weights(self) -> None:
        detector = DiseaseDetector(weights_path=Path("nonexistent_weights_12345.pt"))
        img = generate_demo_leaf("healthy")
        res = detector.predict(img)
        self.assertIn(res.model_status, ("pretrained_generic_fallback", "no_model_weights", "fine_tuned_classifier"))

    def test_dataset_audit_and_balanced_subsetting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mock_agro"
            for split, n in [("train", 12), ("valid", 4), ("test", 4)]:
                (root / split / "images").mkdir(parents=True)
                (root / split / "labels").mkdir(parents=True)
                for i in range(n):
                    rng = np.random.default_rng(hash((split, i)) % (2**31))
                    img = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                    cv2.imwrite(str(root / split / "images" / f"leaf_{split}_{i}.png"), img)
                    cid = i % 2
                    (root / split / "labels" / f"leaf_{split}_{i}.txt").write_text(f"{cid} 0.5 0.5 0.4 0.4\n", encoding="utf-8")

            yaml_obj = {
                "train": "train/images",
                "val": "valid/images",
                "test": "test/images",
                "nc": 2,
                "names": ["Healthy", "Early_Blight"],
            }
            (root / "data.yaml").write_text(yaml.safe_dump(yaml_obj), encoding="utf-8")

            audit = inspect_dataset(root)
            self.assertEqual(audit.format_type, "yolo_bbox")
            self.assertEqual(audit.num_classes, 2)
            self.assertEqual(sum(audit.split_image_counts.values()), 20)
            self.assertEqual(len(audit.cross_split_duplicates), 0)

            sub_dir, summary = create_balanced_subset(root, output_dir=Path(tmp) / "subset", target_total_images=10)
            self.assertTrue((sub_dir / "data.yaml").exists())
            self.assertLessEqual(summary["total_images"], 12)

    def test_streaming_pipeline_yields_all_eight_steps(self) -> None:
        spotted = generate_demo_leaf("spotted")
        events = list(
            run_pipeline_stream(
                spotted,
                "spotted_stream.png",
                params={"enforce_tomato_gate": False},
                include_data_uris=True,
            )
        )
        starts = [e for e in events if e["event"] == "step_start"]
        dones = [e for e in events if e["event"] == "step_complete"]
        finals = [e for e in events if e["event"] == "pipeline_complete"]

        self.assertEqual([s["step"] for s in starts], list(range(1, 9)))
        self.assertEqual([d["step"] for d in dones], list(range(1, 9)))
        self.assertEqual(len(finals), 1)
        self.assertEqual(dones[-1]["progress"], 100)
        for d in dones:
            self.assertTrue(d["image_uri"].startswith("data:image/png;base64,"))
            self.assertGreaterEqual(d["elapsed_s"], 0.0)

    def test_tomato_gate_accepts_real_tomato_and_rejects_mango(self) -> None:
        # Smooth elongated lanceolate mango-like leaf should be rejected by empirical tomato gate
        mango = np.full((480, 640, 3), 235, dtype=np.uint8)
        cv2.ellipse(mango, (320, 240), (220, 52), 15, 0, 360, (42, 118, 48), -1)
        cv2.line(mango, (115, 185), (525, 295), (90, 155, 80), 3)
        ok_m, buf_m = cv2.imencode(".png", cv2.cvtColor(mango, cv2.COLOR_RGB2BGR))
        self.assertTrue(ok_m)
        rej_events = list(
            run_pipeline_stream(buf_m.tobytes(), "mango_leaf.png", params={"enforce_tomato_gate": True}, include_data_uris=False)
        )
        self.assertEqual(rej_events[-1]["event"], "domain_rejected")
        self.assertFalse(any(e["event"] == "pipeline_complete" for e in rej_events))

        # Real tomato leaf from test split (if present on disk) must pass tomato domain gate
        test_dir = ROOT / "datasets" / "agrosarthi_raw" / "test" / "images"
        if test_dir.exists():
            real_tomato = next(test_dir.glob("*.jpg"), None)
            if real_tomato is not None:
                ok_events = list(
                    run_pipeline_stream(real_tomato, real_tomato.name, params={"enforce_tomato_gate": True}, include_data_uris=False)
                )
                self.assertEqual(ok_events[-1]["event"], "pipeline_complete")

    def test_diagnosis_naming_and_leaf_mask_filter(self) -> None:
        h_diag = format_diagnosis_label("Tomato healthy", 0.92)
        self.assertEqual(h_diag["title"], "Healthy Tomato Leaf")
        self.assertEqual(h_diag["status"], "Healthy Foliage")

        eb_diag = format_diagnosis_label("Tomato Early blight", 0.85)
        self.assertEqual(eb_diag["title"], "Early Blight")
        self.assertEqual(eb_diag["status"], "Fungal Infection")

        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[30:70, 30:70] = 255
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        det = DetectionResult(
            detections=[
                DetectionItem(class_id=1, class_name="Tomato Early blight", confidence=0.75, bbox_xyxy=[0, 0, 20, 20]),
                DetectionItem(class_id=8, class_name="Tomato healthy", confidence=0.65, bbox_xyxy=[35, 35, 65, 65]),
            ],
            predicted_primary_class="Tomato Early blight",
            primary_confidence=0.75,
            model_status="fine_tuned_yolo",
            task_type="detection",
            has_pixel_masks=False,
            annotated_rgb=img.copy(),
        )
        filtered = filter_detections_by_leaf_mask(det, img, mask, min_overlap=0.25)
        self.assertEqual(len(filtered.detections), 1)
        self.assertEqual(filtered.predicted_primary_class, "Tomato healthy")

    def test_webp_image_preprocessing(self) -> None:
        from io import BytesIO
        from PIL import Image

        spotted = generate_demo_leaf("spotted")
        buf = BytesIO()
        Image.fromarray(spotted, mode="RGB").save(buf, format="WEBP")
        prep = preprocess_image(buf.getvalue(), source_name="leaf_sample.webp")
        self.assertEqual(prep.source_name, "leaf_sample.webp")
        self.assertEqual(prep.original_rgb.shape, (480, 640, 3))

    def test_high_green_threshold_marks_healthy(self) -> None:
        healthy = generate_demo_leaf("healthy")
        events = list(
            run_pipeline_stream(
                healthy,
                "demo_healthy.png",
                params={"enforce_tomato_gate": False},
                include_data_uris=False,
            )
        )
        final_art = events[-1]["artifacts"]
        self.assertGreaterEqual(final_art["color_tex"].green_pct, 97.0)
        self.assertEqual(final_art["det"].predicted_primary_class, "Tomato healthy")


class TestStudioServer(AsyncHTTPTestCase):
    """Verify Tornado web studio routes, bootstrap payload, and SSE job creation."""

    def get_app(self):
        return make_app()

    def test_bootstrap_and_job_creation(self) -> None:
        health = self.fetch("/api/health")
        self.assertEqual(health.code, 200)
        self.assertTrue(json.loads(health.body)["ok"])

        boot = self.fetch("/api/bootstrap")
        self.assertEqual(boot.code, 200)
        boot_json = json.loads(boot.body)
        self.assertEqual(len(boot_json["stages"]), len(PIPELINE_STAGES))
        self.assertIn("spotted", boot_json["samples"])
        self.assertIn("healthy", boot_json["samples"])

        job_resp = self.fetch(
            "/api/jobs",
            method="POST",
            body=json.dumps({"demo": "spotted", "params": {"enforce_tomato_gate": False}}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(job_resp.code, 200)
        job_json = json.loads(job_resp.body)
        self.assertIn("job_id", job_json)

        stream_resp = self.fetch(f"/api/stream/{job_json['job_id']}")
        self.assertEqual(stream_resp.code, 200)
        sse_text = stream_resp.body.decode("utf-8")
        self.assertIn("event: step_start", sse_text)
        self.assertIn("event: step_complete", sse_text)
        self.assertIn("event: pipeline_complete", sse_text)


if __name__ == "__main__":
    unittest.main()

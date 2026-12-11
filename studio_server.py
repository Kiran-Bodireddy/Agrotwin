"""Awwwards-inspired AgroTwin AI Web Studio Server (Tornado + Real-Time SSE)."""

from __future__ import annotations

import math
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import asyncio
import base64
import gc
import io
import json
import queue
import threading
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image
import tornado.ioloop
import tornado.web

import config
from src.digital_twin import build_digital_twin
from src.disease_detector import DiseaseDetector, load_saved_evaluation_metrics
from src.pipeline_runner import (
    PIPELINE_STAGES,
    default_pipeline_params,
    encode_image_data_uri,
    format_diagnosis_label,
    run_pipeline_stream,
)
from src.sample_generator import ensure_sample_images

WEB_DIR = config.BASE_DIR / "web"

_MAX_CACHED_RUNS = max(1, int(os.environ.get("MAX_CACHED_RUNS", "3")))
_DETECTOR_LOCK = threading.Lock()
_DETECTOR_CACHE: Dict[Tuple[float, float, float], DiseaseDetector] = {}
_JOBS: Dict[str, Dict[str, Any]] = {}
_RUNS: Dict[str, Dict[str, Any]] = {}


def get_cached_detector(conf_thresh: float, iou_thresh: float, weights_mtime: float) -> DiseaseDetector:
    """Thread-safe cached detector factory keeping at most one loaded model in RAM."""
    key = (round(float(conf_thresh), 4), round(float(iou_thresh), 4), float(weights_mtime))
    with _DETECTOR_LOCK:
        if key not in _DETECTOR_CACHE:
            if _DETECTOR_CACHE:
                _DETECTOR_CACHE.clear()
                gc.collect()
            _DETECTOR_CACHE[key] = DiseaseDetector(
                conf_threshold=float(conf_thresh),
                iou_threshold=float(iou_thresh),
            )
        return _DETECTOR_CACHE[key]


def _decode_plotly_bdata(obj: Any) -> Any:
    """Recursively decode Plotly 6 binary typed-arrays and sanitize NaN/Inf to None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        if "bdata" in obj and "dtype" in obj and len(obj) <= 3:
            raw = base64.b64decode(obj["bdata"])
            arr = np.frombuffer(raw, dtype=np.dtype(obj["dtype"]))
            if "shape" in obj:
                shape = tuple(int(s.strip()) for s in str(obj["shape"]).split(",") if s.strip())
                arr = arr.reshape(shape)
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                return _decode_plotly_bdata(arr.tolist())
            return arr.tolist()
        return {k: _decode_plotly_bdata(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_plotly_bdata(v) for v in obj]
    return obj


def _fig_to_plain_json(fig: Any) -> Dict[str, Any]:
    """Serialize a Plotly Figure to plain JSON lists compatible with Plotly.js 2.x."""
    return _decode_plotly_bdata(json.loads(fig.to_json()))


def _serialize_final_payload(run_id: str, final_event: Dict[str, Any]) -> Dict[str, Any]:
    """Convert pipeline artifacts into JSON-friendly telemetry, charts, and report data."""
    art = final_event["artifacts"]
    prep = art["prep"]
    seg = art["seg"]
    det = art["det"]
    morph = art["morph"]
    color_tex = art["color_tex"]
    vis = art["vis"]
    damage = art["damage"]
    twin_fig = art["twin_fig"]
    twin_res = art["twin_res"]
    report = art["report"]
    diag = format_diagnosis_label(det.predicted_primary_class, det.primary_confidence)

    return {
        "run_id": run_id,
        "total_time_s": final_event["total_time_s"],
        "timings": final_event["timings"],
        "source_name": prep.source_name,
        "original_uri": encode_image_data_uri(prep.original_rgb),
        "kpis": {
            "primary_class": det.predicted_primary_class,
            "diagnosis_title": diag["title"],
            "diagnosis_status": diag["status"],
            "confidence": round(float(det.primary_confidence), 4),
            "regions": len(det.detections),
            "model_status": det.model_status,
            "limitation_note": det.limitation_note,
            "severity": damage.severity_category,
            "visual_anomaly_pct": round(float(damage.visual_anomaly_area_pct), 2),
            "bbox_coverage_pct": round(float(damage.bbox_coverage_pct), 2) if damage.bbox_coverage_pct is not None else None,
            "pixel_affected_pct": round(float(damage.pixel_affected_area_pct), 2) if damage.pixel_affected_area_pct is not None else None,
            "estimation_mode": damage.estimation_mode,
            "area_px": round(float(morph.area_px), 1),
            "perimeter_px": round(float(morph.perimeter_px), 1),
            "length_px": round(float(morph.length_px), 1),
            "width_px": round(float(morph.width_px), 1),
            "aspect_ratio": round(float(morph.aspect_ratio), 2),
            "compactness": round(float(morph.compactness), 4),
            "solidity": round(float(morph.solidity), 4),
            "symmetry_score": round(float(morph.symmetry_score), 4),
            "vein_density_index": round(float(morph.vein_density_index), 4),
            "green_pct": round(float(color_tex.green_pct), 1),
            "yellow_pct": round(float(color_tex.yellow_pct), 1),
            "brown_pct": round(float(color_tex.brown_pct), 1),
            "dark_pct": round(float(color_tex.dark_region_pct), 1),
            "other_pct": round(float(color_tex.other_tone_pct), 1),
            "brightness": round(float(color_tex.average_brightness), 1),
            "lbp_entropy": round(float(color_tex.lbp_entropy), 3),
            "glcm_contrast": round(float(color_tex.glcm_contrast), 3),
            "glcm_homogeneity": round(float(color_tex.glcm_homogeneity), 3),
            "glcm_energy": round(float(color_tex.glcm_energy), 3),
            "glcm_correlation": round(float(color_tex.glcm_correlation), 3),
            "texture_variation": round(float(color_tex.texture_variation_score), 4),
            "measurement_note": morph.measurement_unit_note,
            "distinction_note": vis.distinction_note,
        },
        "detections": [
            {
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": round(float(d.confidence), 4),
                "bbox_xyxy": d.bbox_xyxy,
            }
            for d in det.detections
        ],
        "quadrant_distribution": damage.quadrant_distribution_pct,
        "rgb_histograms": color_tex.rgb_histograms,
        "depth_stats": twin_res.relief_stats,
        "depth_method_label": twin_res.depth_method_label,
        "depth_preview_uri": encode_image_data_uri(twin_res.depth_preview_rgb),
        "twin_plotly": _fig_to_plain_json(twin_fig),
        "report_markdown": report.markdown_text,
        "evaluation_metrics": det.evaluation_metrics or load_saved_evaluation_metrics(),
    }


class BaseJsonHandler(tornado.web.RequestHandler):
    def write_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        self.set_status(status)
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.set_header("Cache-Control", "no-store")
        self.finish(json.dumps(payload, allow_nan=False))


class HealthHandler(BaseJsonHandler):
    def get(self) -> None:
        self.write_json({"ok": True, "service": "AgroTwin AI Web Studio"})


class BootstrapHandler(BaseJsonHandler):
    def get(self) -> None:
        sample_paths = ensure_sample_images(config.SAMPLES_DIR)
        samples: Dict[str, Dict[str, str]] = {}
        for key in ("spotted", "healthy"):
            p = sample_paths[key]
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            samples[key] = {
                "name": p.name,
                "data_uri": f"data:image/png;base64,{b64}",
            }

        self.write_json(
            {
                "has_finetuned": config.FINETUNED_BEST_WEIGHTS.exists(),
                "model_badge": (
                    "Fine-Tuned AGROSARTHI YOLOv8n Ready"
                    if config.FINETUNED_BEST_WEIGHTS.exists()
                    else "Pretrained Baseline Mode"
                ),
                "defaults": default_pipeline_params(),
                "stages": [asdict(s) for s in PIPELINE_STAGES],
                "samples": samples,
                "evaluation_metrics": load_saved_evaluation_metrics(),
            }
        )


class CreateJobHandler(BaseJsonHandler):
    def post(self) -> None:
        try:
            body = json.loads(self.request.body.decode("utf-8"))
        except Exception:
            self.write_json({"error": "Invalid JSON body"}, status=400)
            return

        params = {**default_pipeline_params(), **(body.get("params") or {})}
        demo_key = body.get("demo")
        sample_paths = ensure_sample_images(config.SAMPLES_DIR)

        if demo_key in ("spotted", "healthy"):
            path = sample_paths[demo_key]
            img_source: Any = path
            img_name = path.name
        else:
            b64_str = body.get("image_base64", "")
            img_name = str(body.get("filename") or "uploaded_leaf.png")
            if not b64_str:
                self.write_json({"error": "Provide either demo=('spotted'|'healthy') or image_base64."}, status=400)
                return
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            try:
                img_source = base64.b64decode(b64_str)
            except Exception:
                self.write_json({"error": "Failed to decode base64 image payload."}, status=400)
                return

        job_id = uuid.uuid4().hex[:12]
        _JOBS[job_id] = {
            "img_source": img_source,
            "img_name": img_name,
            "params": params,
        }
        self.write_json({"job_id": job_id, "img_name": img_name})


class StreamPipelineHandler(tornado.web.RequestHandler):
    """Server-Sent Events handler streaming every processing step in real time."""

    async def get(self, job_id: str) -> None:
        job = _JOBS.pop(job_id, None)
        if job is None:
            self.set_status(404)
            self.finish("Job not found")
            return

        self.set_header("Content-Type", "text/event-stream; charset=utf-8")
        self.set_header("Cache-Control", "no-cache, no-transform")
        self.set_header("Connection", "keep-alive")
        self.set_header("X-Accel-Buffering", "no")

        ev_queue: "queue.Queue[Optional[Tuple[str, Dict[str, Any]]]]" = queue.Queue()
        run_id = uuid.uuid4().hex[:12]

        def _worker() -> None:
            try:
                for item in run_pipeline_stream(
                    job["img_source"],
                    job["img_name"],
                    params=job["params"],
                    detector_factory=get_cached_detector,
                    include_data_uris=True,
                ):
                    ev_name = item["event"]
                    if ev_name in ("step_start", "step_complete", "domain_rejected"):
                        clean = {k: v for k, v in item.items() if k != "image_rgb"}
                        ev_queue.put((ev_name, clean))
                    elif ev_name == "pipeline_complete":
                        _RUNS[run_id] = item["artifacts"]
                        # Bound in-memory runs to protect low-RAM cloud deployments
                        while len(_RUNS) > _MAX_CACHED_RUNS:
                            oldest = next(iter(_RUNS))
                            if oldest == run_id:
                                break
                            _RUNS.pop(oldest, None)
                        gc.collect()
                        summary = _serialize_final_payload(run_id, item)
                        ev_queue.put(("pipeline_complete", summary))
            except Exception as exc:
                ev_queue.put(("pipeline_error", {"error": str(exc)}))
            finally:
                ev_queue.put(None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        try:
            while True:
                try:
                    msg = ev_queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.025)
                    continue

                if msg is None:
                    break

                ev_name, payload = msg
                frame = f"event: {ev_name}\ndata: {json.dumps(payload, allow_nan=False)}\n\n"
                self.write(frame)
                await self.flush()
        except tornado.iostream.StreamClosedError:
            pass
        finally:
            self.finish()


class DigitalTwinUpdateHandler(BaseJsonHandler):
    def post(self) -> None:
        try:
            body = json.loads(self.request.body.decode("utf-8"))
        except Exception:
            self.write_json({"error": "Invalid JSON body"}, status=400)
            return

        run_id = body.get("run_id")
        art = _RUNS.get(run_id)
        if not art:
            self.write_json({"error": "Run not found or expired. Re-run pipeline first."}, status=404)
            return

        surface_layer = body.get("surface_layer", "texture")
        camera_preset = body.get("camera_preset", "isometric")
        z_scale = float(body.get("z_scale", 42.0))
        lesion_relief = body.get("lesion_relief", "depressed")
        show_pins = bool(body.get("show_pins", True))
        show_turntable = bool(body.get("show_turntable", True))
        highlight_damage = bool(body.get("highlight_damage", True))

        prep = art["prep"]
        seg = art["seg"]
        det = art["det"]
        morph = art["morph"]
        vis = art["vis"]

        if surface_layer == "disease_overlay":
            selected_texture = vis.combined_visualization_rgb
        elif surface_layer == "morphology":
            selected_texture = morph.morphology_overlay_rgb
        else:
            selected_texture = prep.resized_rgb

        fig, twin_res = build_digital_twin(
            image_rgb=prep.resized_rgb,
            binary_mask=seg.binary_mask,
            texture_rgb=selected_texture,
            anomaly_score_map=vis.anomaly_score_map,
            vein_map=morph.vein_map,
            detections=det.detections,
            surface_mode="depth" if surface_layer == "depth" else "texture",
            z_scale=z_scale,
            mesh_max_dim=190,
            lesion_relief=lesion_relief,
            show_detection_pins=show_pins,
            camera_preset=camera_preset,
            show_turntable=show_turntable,
            highlight_damage=highlight_damage,
        )
        self.write_json(
            {
                "plotly": _fig_to_plain_json(fig),
                "depth_preview_uri": encode_image_data_uri(twin_res.depth_preview_rgb),
                "relief_stats": twin_res.relief_stats,
            }
        )


class ReportDownloadHandler(tornado.web.RequestHandler):
    def get(self, run_id: str, fmt: str) -> None:
        art = _RUNS.get(run_id)
        if not art:
            self.set_status(404)
            self.finish("Run not found")
            return

        fmt_lower = fmt.lower()
        if fmt_lower == "md":
            self.set_header("Content-Type", "text/markdown; charset=utf-8")
            self.set_header("Content-Disposition", 'attachment; filename="tomato_leaf_report.md"')
            self.finish(art["report"].markdown_text)
        elif fmt_lower == "json":
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.set_header("Content-Disposition", 'attachment; filename="tomato_leaf_report.json"')
            self.finish(art["report"].json_text)
        elif fmt_lower == "html":
            self.set_header("Content-Type", "text/html; charset=utf-8")
            self.set_header("Content-Disposition", 'attachment; filename="tomato_leaf_report.html"')
            self.finish(art["report"].html_text)
        elif fmt_lower == "leaf_png":
            buf = io.BytesIO()
            Image.fromarray(art["seg"].transparent_rgba, mode="RGBA").save(buf, format="PNG")
            self.set_header("Content-Type", "image/png")
            self.set_header("Content-Disposition", 'attachment; filename="extracted_leaf_rgba.png"')
            self.finish(buf.getvalue())
        else:
            self.set_status(400)
            self.finish("Unsupported export format")


class IndexHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        index_path = WEB_DIR / "index.html"
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.finish(index_path.read_text(encoding="utf-8"))


def make_app() -> tornado.web.Application:
    """Build the Tornado application with static assets and streaming API routes."""
    return tornado.web.Application(
        [
            (r"/", IndexHandler),
            (r"/api/health", HealthHandler),
            (r"/api/bootstrap", BootstrapHandler),
            (r"/api/jobs", CreateJobHandler),
            (r"/api/stream/([A-Za-z0-9_-]+)", StreamPipelineHandler),
            (r"/api/twin", DigitalTwinUpdateHandler),
            (r"/api/report/([A-Za-z0-9_-]+)/([A-Za-z0-9_]+)", ReportDownloadHandler),
            (r"/static/(.*)", tornado.web.StaticFileHandler, {"path": str(WEB_DIR)}),
        ],
        compress_response=False,
    )


def main(port: Optional[int] = None) -> None:
    listen_port = int(port or os.environ.get("PORT", "8050"))
    bind_host = os.environ.get("HOST") or ("0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    app = make_app()
    app.listen(listen_port, address=bind_host, max_buffer_size=25 * 1024 * 1024)
    print(f"AgroTwin AI Studio running at http://{bind_host}:{listen_port}")
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()

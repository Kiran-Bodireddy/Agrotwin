"""Module 9 & 10: Aesthetic AgroTwin AI Studio — Upload, Live Step-by-Step Pipeline, & 2.5D Digital Twin."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import html
import io
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import config
from src.dataset_manager import (
    create_balanced_subset,
    download_from_roboflow,
    extract_manual_zip,
    find_dataset_root,
    inspect_dataset,
)
from src.digital_twin import build_digital_twin
from src.disease_detector import DiseaseDetector, load_saved_evaluation_metrics
from src.pipeline_runner import PIPELINE_STAGES, run_pipeline_stream
from src.sample_generator import ensure_sample_images

st.set_page_config(
    page_title="AgroTwin AI — Tomato Leaf 2.5D Digital Twin",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- KAMAL'S FOLIO THEME, TYPOGRAPHY & TRANSITION CSS ----------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter+Tight:wght@500;600;700;800&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg: #f6f1e7;
        --sheet: #ffffff;
        --ink: #111111;
        --muted: #5b5b5b;
        --orange: #ef5533;
        --blue: #2f5bff;
        --green: #1bc47d;
        --yellow: #ffd84d;
        --pink: #ee46d3;
        --navy: #151a33;
    }

    html, body, [data-testid="stAppViewContainer"], .main {
        background-color: var(--bg) !important;
        color: var(--ink) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        scroll-behavior: smooth !important;
    }

    h1, h2, h3, .hero-title {
        font-family: 'Inter Tight', sans-serif !important;
        letter-spacing: -0.03em;
        color: var(--ink) !important;
    }

    .serif-em {
        font-family: 'Instrument Serif', Georgia, serif !important;
        font-style: italic;
        font-weight: 400;
        color: var(--yellow);
    }

    code, .mono { font-family: 'JetBrains Mono', monospace !important; }

    [data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 2px solid var(--ink) !important;
    }

    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(14px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    .studio-banner {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #ef5533 0%, #d94322 100%);
        color: #ffffff !important;
        border: 2px solid var(--ink);
        box-shadow: 6px 6px 0 var(--ink);
        animation: fadeSlideUp 0.45s cubic-bezier(0.2, 0.7, 0.2, 1) both;
    }
    .studio-banner .hero-title { color: #ffffff !important; }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.38rem 0.9rem;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 600;
        background: var(--yellow);
        color: #111111;
        border: 2px solid var(--ink);
        box-shadow: 3px 3px 0 var(--ink);
    }

    .upload-studio {
        padding: 1.25rem 1.4rem;
        border-radius: 18px;
        background: var(--sheet);
        border: 2px solid var(--ink);
        box-shadow: 6px 6px 0 var(--ink);
        margin-bottom: 1.2rem;
        animation: fadeSlideUp 0.5s ease-out both;
    }

    .step-badge {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        color: #111111;
        background: var(--yellow);
        border: 1.5px solid var(--ink);
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.35rem;
    }

    .step-card {
        background: var(--sheet);
        border: 2px solid var(--ink);
        border-radius: 14px;
        padding: 0.75rem 0.85rem;
        box-shadow: 4px 4px 0 var(--ink);
        transition: transform 0.25s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.2s ease;
        animation: fadeSlideUp 0.4s ease-out both;
        margin-bottom: 0.45rem;
    }
    .step-card:hover {
        transform: translate(-2px, -2px);
        box-shadow: 6px 6px 0 var(--ink);
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.95rem;
        margin: 1rem 0 1.2rem 0;
    }
    @media (max-width: 960px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    .kpi-card {
        background: var(--sheet);
        border: 2px solid var(--ink);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 5px 5px 0 var(--ink);
        transition: transform 0.24s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.24s ease;
        animation: fadeSlideUp 0.5s ease-out both;
    }
    .kpi-card:hover {
        transform: translate(-2px, -2px);
        box-shadow: 8px 8px 0 var(--ink);
    }
    .kpi-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--muted);
        margin-bottom: 0.32rem;
    }
    .kpi-value {
        font-family: 'Inter Tight', sans-serif;
        font-size: 1.25rem;
        font-weight: 800;
        color: var(--ink);
        line-height: 1.2;
    }
    .kpi-sub {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #0b7a1c;
        margin-top: 0.32rem;
    }
    .kpi-sub-amber { color: #b45309; }
    .kpi-sub-coral { color: #c83718; }
    .kpi-sub-cyan  { color: #2f5bff; }

    .subtle-note {
        font-size: 0.82rem;
        color: var(--ink);
        border-left: 3px solid var(--blue);
        background: rgba(47, 91, 255, 0.08);
        padding: 0.6rem 0.85rem;
        border-radius: 6px;
        margin: 0.5rem 0;
    }

    div.stButton > button[kind="primary"] {
        background: var(--orange) !important;
        color: #111111 !important;
        font-family: 'Inter Tight', sans-serif !important;
        font-weight: 800 !important;
        border: 2px solid var(--ink) !important;
        border-radius: 999px !important;
        padding: 0.65rem 1.25rem !important;
        box-shadow: 4px 4px 0 var(--ink) !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translate(-2px, -2px) !important;
        box-shadow: 6px 6px 0 var(--ink) !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: #ffffff;
        padding: 0.4rem;
        border-radius: 999px;
        border: 2px solid var(--ink);
        box-shadow: 4px 4px 0 var(--ink);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 999px;
        padding: 0.45rem 1.05rem;
        color: var(--muted);
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: var(--yellow) !important;
        color: var(--ink) !important;
        border: 1.5px solid var(--ink) !important;
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_detector(conf_thresh: float, iou_thresh: float, weights_mtime: float) -> DiseaseDetector:
    _ = weights_mtime
    return DiseaseDetector(conf_threshold=conf_thresh, iou_threshold=iou_thresh)


def _severity_color_class(severity: str) -> str:
    if "High" in severity:
        return "kpi-sub-coral"
    if "Moderate" in severity:
        return "kpi-sub-amber"
    return ""


def _execute_live_pipeline(
    img_source: Any,
    img_name: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Run all 8 pipeline stages sequentially and update live visual cards in real time."""
    progress = st.progress(0, text="Initializing AI Vision Pipeline...")
    live_banner = st.empty()

    # Create 8 live visual stage card slots (2 rows x 4 columns)
    row1 = st.columns(4)
    row2 = st.columns(4)
    all_cols = row1 + row2
    card_slots: Dict[int, Dict[str, Any]] = {}
    for idx, spec in enumerate(PIPELINE_STAGES):
        with all_cols[idx]:
            hdr = st.empty()
            img_slot = st.empty()
            cap_slot = st.empty()
            hdr.markdown(
                f"<div class='step-card'><div class='step-badge'>{html.escape(spec.code)}</div>"
                f"<div style='font-weight:700;font-size:0.88rem;'>{html.escape(spec.title)}</div>"
                f"<div class='mono' style='font-size:0.72rem;color:#5b5b5b;'>QUEUED</div></div>",
                unsafe_allow_html=True,
            )
            card_slots[spec.step] = {"hdr": hdr, "img": img_slot, "cap": cap_slot, "spec": spec}

    final_payload: Dict[str, Any] = {}
    for ev in run_pipeline_stream(
        img_source,
        img_name,
        params=params,
        detector_factory=get_detector,
        include_data_uris=False,
    ):
        ev_type = ev["event"]
        if ev_type == "step_start":
            step = ev["step"]
            slot = card_slots[step]
            live_banner.info(f"**Step {step:02d}/08 · {ev['title']}** — {ev['message']}")
            slot["hdr"].markdown(
                f"<div class='step-card' style='border-color:#ef5533;box-shadow:5px 5px 0 #ef5533;'>"
                f"<div class='step-badge'>{html.escape(ev['code'])}</div>"
                f"<div style='font-weight:700;font-size:0.88rem;'>{html.escape(ev['title'])}</div>"
                f"<div class='mono' style='font-size:0.72rem;color:#ef5533;'>PROCESSING...</div></div>",
                unsafe_allow_html=True,
            )
        elif ev_type == "step_complete":
            step = ev["step"]
            slot = card_slots[step]
            progress.progress(ev["progress"], text=f"Step {step:02d}/08 complete ({ev['elapsed_s']:.2f}s): {ev['summary']}")
            slot["hdr"].markdown(
                f"<div class='step-card' style='border-color:#1bc47d;'>"
                f"<div class='step-badge' style='background:#1bc47d;'>{html.escape(ev['code'])}</div>"
                f"<div style='font-weight:700;font-size:0.88rem;'>{html.escape(ev['title'])}</div>"
                f"<div class='mono' style='font-size:0.72rem;color:#0b7a1c;'>DONE · {ev['elapsed_s']:.2f}s</div></div>",
                unsafe_allow_html=True,
            )
            slot["img"].image(ev["image_rgb"], width="stretch")
            slot["cap"].caption(ev["summary"])
        elif ev_type == "domain_rejected":
            progress.progress(100, text="Stopped: Non-tomato specimen detected.")
            live_banner.error(ev["reason"])
            return {}
        elif ev_type == "pipeline_complete":
            progress.progress(100, text=f"Pipeline Complete — All 8 stages finished in {ev['total_time_s']:.2f}s!")
            live_banner.success(f"All 8 stages streamed & verified in {ev['total_time_s']:.2f}s.")
            final_payload = {**ev["artifacts"], "timings": ev["timings"]}

    return final_payload


def main() -> None:
    sample_paths = ensure_sample_images(config.SAMPLES_DIR)

    # ---------------- CLEAN MINIMAL SIDEBAR ----------------
    with st.sidebar:
        st.markdown("### Pipeline Settings")
        conf_thresh = st.slider("CNN Confidence Threshold", 0.05, 0.90, config.CONFIDENCE_THRESHOLD, 0.05)
        studio_assist = st.toggle(
            "Studio-Background Assist",
            value=False,
            help="Places segmented leaf on a neutral background before YOLO inference for field photos.",
        )
        with st.expander("Advanced Tuning", expanded=False):
            max_dim = st.slider("Max Resolution (px)", 320, 960, config.MAX_IMAGE_DIM, 64)
            enable_denoise = st.checkbox("Bilateral Denoise", value=True)
            enable_clahe = st.checkbox("CLAHE Contrast", value=True)
            use_grabcut = st.checkbox("GrabCut Refinement", value=True)
            iou_thresh = st.slider("NMS IoU Threshold", 0.10, 0.90, config.IOU_THRESHOLD, 0.05)
            anomaly_thresh = st.slider("Visual Anomaly Sensitivity", 0.20, 0.75, 0.42, 0.02)
            low_max = st.number_input("Provisional Low Max (%)", 1.0, 40.0, 10.0, 1.0)
            mod_max = st.number_input("Provisional Moderate Max (%)", low_max + 1.0, 90.0, 30.0, 1.0)

    params = {
        "conf_thresh": conf_thresh,
        "iou_thresh": iou_thresh,
        "studio_assist": studio_assist,
        "max_dim": max_dim,
        "enable_denoise": enable_denoise,
        "enable_clahe": enable_clahe,
        "use_grabcut": use_grabcut,
        "anomaly_thresh": anomaly_thresh,
        "low_max": low_max,
        "mod_max": mod_max,
    }

    # ---------------- HERO BANNER ----------------
    st.markdown(
        """
        <div class="studio-banner">
            <div>
                <div class="hero-title" style="font-size:1.75rem; font-weight:800;">
                    AgroTwin · <span class="serif-em">Tomato Leaf</span> Studio
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- STAGE 1: UPLOAD & PROCESS STUDIO ----------------
    st.markdown("<div class='upload-studio'>", unsafe_allow_html=True)
    up_col, preview_col, action_col = st.columns([2.2, 1.0, 1.3], gap="medium")

    with up_col:
        st.markdown("#### 1. Upload Leaf Specimen")
        uploaded_file = st.file_uploader(
            "Drop a tomato leaf photo (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

    with preview_col:
        if uploaded_file is not None:
            st.image(uploaded_file, caption=f"Staged: {uploaded_file.name}", width="stretch")
        elif "pipeline_run" in st.session_state:
            st.image(
                st.session_state["pipeline_run"]["prep"].original_rgb,
                caption=f"Active: {st.session_state['pipeline_run']['prep'].source_name}",
                width="stretch",
            )
        else:
            st.caption("Upload a leaf photo on the left.")

    with action_col:
        st.markdown("#### 2. Execute Pipeline")
        run_uploaded = st.button(
            "Upload & Process Leaf",
            type="primary",
            width="stretch",
            disabled=(uploaded_file is None),
        )
    st.markdown("</div>", unsafe_allow_html=True)

    # Trigger live step-by-step run when requested
    if run_uploaded and uploaded_file is not None:
        run_res = _execute_live_pipeline(uploaded_file.getvalue(), uploaded_file.name, params)
        if run_res:
            st.session_state["pipeline_run"] = run_res
        else:
            st.session_state.pop("pipeline_run", None)

    # If no run has happened yet, show a clean onboarding overview + Model Hub access
    if "pipeline_run" not in st.session_state:
        st.markdown(
            """
            <div class="kpi-grid">
                <div class="kpi-card"><div class="step-badge">STEP 01–02</div><div class="kpi-value">Preprocess &amp; Segment</div><div class="kpi-sub">CLAHE + LAB Saliency + GrabCut</div></div>
                <div class="kpi-card"><div class="step-badge">STEP 03</div><div class="kpi-value">YOLOv8n Detection</div><div class="kpi-sub kpi-sub-cyan">10 AGROSARTHI Leaf Classes</div></div>
                <div class="kpi-card"><div class="step-badge">STEP 04–07</div><div class="kpi-value">Morphology &amp; Damage</div><div class="kpi-sub kpi-sub-amber">Veins, LBP/GLCM &amp; Attention</div></div>
                <div class="kpi-card"><div class="step-badge">STEP 08</div><div class="kpi-value">2.5D Digital Twin</div><div class="kpi-sub">Volumetric Relief &amp; Report</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Model Test-Set Metrics & Dataset Hub", expanded=False):
            eval_metrics = load_saved_evaluation_metrics()
            if eval_metrics:
                ov = eval_metrics.get("overall", {})
                st.write(
                    f"**Saved Test-Set Evaluation (`YOLOv8n`):** Precision `{ov.get('precision',0):.3f}` · "
                    f"Recall `{ov.get('recall',0):.3f}` · F1 `{ov.get('f1',0):.3f}` · mAP@50 `{ov.get('mAP50',0):.3f}`"
                )
        return

    # ---------------- STAGE 2: VISUAL STEP-BY-STEP SEQUENCE ----------------
    run = st.session_state["pipeline_run"]
    prep = run["prep"]
    seg = run["seg"]
    det = run["det"]
    morph = run["morph"]
    color_tex = run["color_tex"]
    vis = run["vis"]
    damage = run["damage"]
    twin_res = run["twin_res"]
    report = run["report"]
    timings = run["timings"]

    # Top KPI Summary
    sev_cls = _severity_color_class(damage.severity_category)
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">CNN Primary Prediction</div>
                <div class="kpi-value">{html.escape(det.predicted_primary_class)}</div>
                <div class="kpi-sub">Confidence: {det.primary_confidence:.1%} ({len(det.detections)} region{'s' if len(det.detections)!=1 else ''})</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Provisional Damage</div>
                <div class="kpi-value">{html.escape(damage.severity_category)}</div>
                <div class="kpi-sub {sev_cls}">Visual anomaly: {damage.visual_anomaly_area_pct:.1f}% leaf area</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Morphology (Pixel Units)</div>
                <div class="kpi-value">{morph.area_px:,.0f} px&sup2;</div>
                <div class="kpi-sub kpi-sub-cyan">{morph.length_px:.0f} &times; {morph.width_px:.0f} px &bull; Sym {morph.symmetry_score:.2f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Masked Colour Health</div>
                <div class="kpi-value">{color_tex.green_pct:.1f}% Green</div>
                <div class="kpi-sub kpi-sub-amber">Yellow {color_tex.yellow_pct:.1f}% &bull; Brown/Dark {color_tex.brown_pct + color_tex.dark_region_pct:.1f}%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if det.limitation_note:
        st.warning(det.limitation_note)

    # Visual Sequence Tabs
    tab_seq, tab_twin, tab_deep, tab_report, tab_hub = st.tabs(
        [
            "Step-by-Step Pipeline Sequence",
            "Interactive 2.5D Digital Twin",
            "Morphology, Colour & Damage",
            "Diagnostic Report",
            "Model & Dataset Hub",
        ]
    )

    with tab_seq:
        st.subheader("Visual Processing Sequence (Stages 01 → 08)")
        st.caption("Follow how the uploaded leaf image is transformed at each stage of the architecture.")

        r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
        with r1_c1:
            st.markdown("<div class='step-card'><div class='step-badge'>01 · PREPROCESS</div></div>", unsafe_allow_html=True)
            st.image(prep.enhanced_rgb, caption=f"Denoised + CLAHE ({timings['01_preprocess']:.2f}s)", width="stretch")
        with r1_c2:
            st.markdown("<div class='step-card'><div class='step-badge'>02 · SEGMENTATION</div></div>", unsafe_allow_html=True)
            st.image(seg.boundary_overlay, caption=f"Leaf Contour Mask ({timings['02_segment']:.2f}s)", width="stretch")
        with r1_c3:
            st.markdown("<div class='step-card'><div class='step-badge'>03 · CNN DETECTION</div></div>", unsafe_allow_html=True)
            st.image(vis.detection_overlay_rgb, caption=f"{det.predicted_primary_class} ({timings['03_detect']:.2f}s)", width="stretch")
        with r1_c4:
            st.markdown("<div class='step-card'><div class='step-badge'>04 · MORPHOLOGY & VEINS</div></div>", unsafe_allow_html=True)
            st.image(morph.morphology_overlay_rgb, caption=f"Midrib & Veins ({timings['04_morphology']:.2f}s)", width="stretch")

        r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
        with r2_c1:
            st.markdown("<div class='step-card'><div class='step-badge'>05 · MASKED LEAF RGBA</div></div>", unsafe_allow_html=True)
            st.image(seg.transparent_rgba, caption=f"Green {color_tex.green_pct:.1f}% / Yellow {color_tex.yellow_pct:.1f}%", width="stretch")
        with r2_c2:
            st.markdown("<div class='step-card'><div class='step-badge'>06 · ATTENTION HEATMAP</div></div>", unsafe_allow_html=True)
            st.image(vis.attention_heatmap_rgb, caption="Estimated Visual Anomaly Map", width="stretch")
        with r2_c3:
            st.markdown("<div class='step-card'><div class='step-badge'>07 · DAMAGE OVERLAY</div></div>", unsafe_allow_html=True)
            st.image(vis.combined_visualization_rgb, caption=f"{damage.severity_category} ({damage.visual_anomaly_area_pct:.1f}%)", width="stretch")
        with r2_c4:
            st.markdown("<div class='step-card'><div class='step-badge'>08 · 2.5D DEPTH RELIEF</div></div>", unsafe_allow_html=True)
            st.image(twin_res.depth_preview_rgb, caption="Hillshaded Relief → Open 2.5D Tab", width="stretch")

    with tab_twin:
        ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.4, 1.1, 1.0, 1.0, 0.9])
        with ctrl1:
            twin_surface_mode = st.selectbox(
                "Surface Layer",
                [
                    ("texture", "Natural Leaf Texture"),
                    ("disease_overlay", "Disease & Attention"),
                    ("morphology", "Venation & Contour"),
                    ("depth", "Depth Relief Map"),
                ],
                format_func=lambda item: item[1],
            )[0]
        with ctrl2:
            camera_preset = st.selectbox(
                "Camera View",
                [
                    ("isometric", "Isometric 3D"),
                    ("low_angle", "Low-Angle Relief"),
                    ("side", "Side Profile"),
                    ("top", "Top-Down"),
                ],
                format_func=lambda item: item[1],
            )[0]
        with ctrl3:
            z_scale = st.slider("3D Relief", 12.0, 90.0, 42.0, 2.0)
        with ctrl4:
            lesion_relief = st.selectbox("Lesion Relief", ["depressed", "elevated"], format_func=str.title)
        with ctrl5:
            show_damage = st.checkbox("Highlight Damage", value=("healthy" not in det.predicted_primary_class.lower()))
            show_pins = st.checkbox("3D Pins", value=True)
            show_turntable = st.checkbox("Stage Ring", value=True)

        if twin_surface_mode == "disease_overlay":
            selected_texture = vis.combined_visualization_rgb
        elif twin_surface_mode == "morphology":
            selected_texture = morph.morphology_overlay_rgb
        else:
            selected_texture = prep.resized_rgb

        twin_fig, twin_res_live = build_digital_twin(
            image_rgb=prep.resized_rgb,
            binary_mask=seg.binary_mask,
            texture_rgb=selected_texture,
            anomaly_score_map=vis.anomaly_score_map,
            vein_map=morph.vein_map,
            detections=det.detections,
            surface_mode="depth" if twin_surface_mode == "depth" else "texture",
            z_scale=z_scale,
            mesh_max_dim=190,
            lesion_relief=lesion_relief,
            show_detection_pins=show_pins,
            camera_preset=camera_preset,
            show_turntable=show_turntable,
            highlight_damage=show_damage,
            damage_threshold=float(params["anomaly_thresh"]),
        )

        col_3d, col_side = st.columns([2.25, 1.0], gap="medium")
        with col_3d:
            st.plotly_chart(twin_fig, width="stretch", config={"displayModeBar": True, "displaylogo": False})
            st.caption("Drag to orbit · Scroll to zoom · Right-drag to pan · Procedural + image-guided relief (non-metric).")
        with col_side:
            st.image(twin_res_live.depth_preview_rgb, caption="Hillshaded 2D Depth Relief", width="stretch")
            if det.detections:
                det_df = pd.DataFrame([{"Class": d.class_name, "Conf": f"{d.confidence:.1%}"} for d in det.detections])
                st.dataframe(det_df, width="stretch", hide_index=True)
            st.markdown(f"<div class='subtle-note'>{html.escape(vis.distinction_note)}</div>", unsafe_allow_html=True)

    with tab_deep:
        st.subheader("Morphology, Colour Profile & Damage Analytics")
        c_left, c_right = st.columns(2)
        with c_left:
            col_df = pd.DataFrame(
                {
                    "Tone": ["Green", "Yellow", "Brown", "Dark", "Other"],
                    "Share (%)": [
                        color_tex.green_pct,
                        color_tex.yellow_pct,
                        color_tex.brown_pct,
                        color_tex.dark_region_pct,
                        color_tex.other_tone_pct,
                    ],
                }
            )
            fig_bar = px.bar(
                col_df,
                x="Tone",
                y="Share (%)",
                color="Tone",
                color_discrete_map={
                    "Green": "#10b981",
                    "Yellow": "#fbbf24",
                    "Brown": "#a16207",
                    "Dark": "#475569",
                    "Other": "#94a3b8",
                },
                title="Leaf-Masked Colour Composition (%)",
            )
            fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,32,0.65)", font=dict(color="#e2e8f0"), showlegend=False, height=340)
            st.plotly_chart(fig_bar, width="stretch")

        with c_right:
            q_df = pd.DataFrame(
                {
                    "Quadrant": list(damage.quadrant_distribution_pct.keys()),
                    "Affected Share (%)": list(damage.quadrant_distribution_pct.values()),
                }
            )
            fig_q = px.pie(
                q_df,
                names="Quadrant",
                values="Affected Share (%)",
                hole=0.48,
                color_discrete_sequence=["#10b981", "#38bdf8", "#fbbf24", "#f43f5e"],
                title="Damage / Anomaly Quadrant Distribution",
            )
            fig_q.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"), height=340)
            st.plotly_chart(fig_q, width="stretch")

        with st.expander("Pixel-Unit Morphology, RGB Curves & LBP/GLCM Descriptors", expanded=False):
            d_col1, d_col2 = st.columns(2)
            with d_col1:
                st.markdown(f"<div class='subtle-note'>{html.escape(morph.measurement_unit_note)}</div>", unsafe_allow_html=True)
                morph_table = pd.DataFrame(
                    [
                        ("Area / Perimeter", f"{morph.area_px:,.1f} px² / {morph.perimeter_px:,.1f} px"),
                        ("Length × Width (AR)", f"{morph.length_px:.1f} × {morph.width_px:.1f} px ({morph.aspect_ratio:.2f})"),
                        ("Compactness / Solidity", f"{morph.compactness:.4f} / {morph.solidity:.4f}"),
                        ("Bilateral Symmetry", f"{morph.symmetry_score:.4f}"),
                        ("Vein Density Index", f"{morph.vein_density_index:.4f}"),
                        ("Estimation Mode", damage.estimation_mode),
                        ("BBox Coverage inside Leaf", f"{damage.bbox_coverage_pct:.2f}%" if damage.bbox_coverage_pct is not None else "N/A"),
                        ("Pixel Disease Surface", f"{damage.pixel_affected_area_pct:.2f}%" if damage.pixel_affected_area_pct is not None else "Not available"),
                    ],
                    columns=["Feature", "Value"],
                )
                st.dataframe(morph_table, width="stretch", hide_index=True)

            with d_col2:
                fig_rgb = go.Figure()
                bins = list(range(32))
                for ch, clr in [("R", "#f43f5e"), ("G", "#10b981"), ("B", "#38bdf8")]:
                    fig_rgb.add_trace(go.Scatter(x=bins, y=color_tex.rgb_histograms[ch], mode="lines", name=ch, line=dict(color=clr, width=2)))
                fig_rgb.update_layout(title="Masked RGB Distribution", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,32,0.65)", font=dict(color="#e2e8f0"), height=260, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_rgb, width="stretch")

                tex_df = pd.DataFrame(
                    [
                        ("Brightness (HSV V) / LBP Entropy", f"{color_tex.average_brightness:.1f} / {color_tex.lbp_entropy:.3f}"),
                        ("GLCM Contrast / Homogeneity", f"{color_tex.glcm_contrast:.3f} / {color_tex.glcm_homogeneity:.3f}"),
                        ("GLCM Energy / Correlation", f"{color_tex.glcm_energy:.3f} / {color_tex.glcm_correlation:.3f}"),
                        ("Texture Variation Score", f"{color_tex.texture_variation_score:.4f}"),
                    ],
                    columns=["Texture Descriptor", "Value"],
                )
                st.dataframe(tex_df, width="stretch", hide_index=True)

            buf = io.BytesIO()
            Image.fromarray(seg.transparent_rgba, mode="RGBA").save(buf, format="PNG")
            st.download_button("Download Extracted Transparent Leaf (PNG)", data=buf.getvalue(), file_name="extracted_leaf_rgba.png", mime="image/png")

    with tab_report:
        st.subheader("Automated Diagnostic Report & Export")
        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button("Markdown (.md)", data=report.markdown_text, file_name="tomato_leaf_report.md", mime="text/markdown", width="stretch")
        dl2.download_button("JSON (.json)", data=report.json_text, file_name="tomato_leaf_report.json", mime="application/json", width="stretch")
        dl3.download_button("Printable HTML (.html)", data=report.html_text, file_name="tomato_leaf_report.html", mime="text/html", width="stretch")
        st.divider()
        st.markdown(report.markdown_text)

    with tab_hub:
        st.subheader("Test-Set Evaluation & Dataset Hub")
        eval_metrics = det.evaluation_metrics or load_saved_evaluation_metrics()
        if eval_metrics:
            overall = eval_metrics.get("overall", {})
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Precision", f"{overall.get('precision', 0):.3f}")
            mc2.metric("Recall", f"{overall.get('recall', 0):.3f}")
            mc3.metric("F1-Score", f"{overall.get('f1', 0):.3f}")
            mc4.metric("mAP@50", f"{overall.get('mAP50', overall.get('accuracy', 0)):.3f}")

            c_pc, c_cm = st.columns(2)
            with c_pc:
                if eval_metrics.get("per_class"):
                    pc_df = pd.DataFrame(eval_metrics["per_class"]).T.reset_index().rename(columns={"index": "Class"})
                    fig_pc = px.bar(pc_df, x="Class", y="mAP50", color="mAP50", color_continuous_scale="Emrld", title="Per-Class Test mAP@50")
                    fig_pc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,32,0.65)", font=dict(color="#e2e8f0"), height=360)
                    st.plotly_chart(fig_pc, width="stretch")
            with c_cm:
                cm = eval_metrics.get("confusion_matrix")
                if cm:
                    fig_cm = px.imshow(np.array(cm), text_auto=True, color_continuous_scale="Tealgrn", title="Test Confusion Matrix")
                    fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"), height=360)
                    st.plotly_chart(fig_cm, width="stretch")

        with st.expander("Dataset Acquisition, Audit & Training", expanded=False):
            st.caption(f"Source: {config.ROBOFLOW_URL}")
            acq1, acq2 = st.columns(2)
            with acq1:
                rf_key = st.text_input("Roboflow API Key", type="password")
                if st.button("Download via Roboflow"):
                    ok, msg, root = download_from_roboflow(api_key=rf_key)
                    st.success(msg) if ok else st.error(msg)
                    if ok:
                        st.session_state["active_dataset_root"] = str(root)
            with acq2:
                ds_zip = st.file_uploader("Upload Dataset ZIP", type=["zip"], key="dataset_zip_uploader")
                if ds_zip is not None and st.button("Extract ZIP"):
                    config.DATASETS_DIR.mkdir(parents=True, exist_ok=True)
                    tmp_zip = config.DATASETS_DIR / "uploaded_agrosarthi.zip"
                    tmp_zip.write_bytes(ds_zip.getvalue())
                    ok, msg, root = extract_manual_zip(tmp_zip)
                    st.success(msg) if ok else st.error(msg)
                    if ok:
                        st.session_state["active_dataset_root"] = str(root)

            detected_raw = config.DATASETS_DIR / "agrosarthi_raw"
            default_ds_root = st.session_state.get("active_dataset_root") or (
                str(find_dataset_root(detected_raw)) if detected_raw.exists() else None
            )
            if default_ds_root and Path(default_ds_root).exists():
                if st.button("Run Dataset Audit"):
                    st.session_state["last_audit"] = inspect_dataset(Path(default_ds_root))
                if "last_audit" in st.session_state:
                    st.markdown(st.session_state["last_audit"].to_markdown())
                target_n = st.number_input("Balanced Subset Size", 50, 5000, config.TARGET_SUBSET_IMAGES, 100)
                if st.button("Create Balanced Subset"):
                    sub_dir, sub_sum = create_balanced_subset(Path(default_ds_root), target_total_images=int(target_n))
                    st.success(f"Subset created at {sub_dir}")
                    st.json(sub_sum)


if __name__ == "__main__":
    main()

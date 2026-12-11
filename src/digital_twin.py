"""Module 8: Interactive 2.5D/3D Botanical Leaf Digital Twin with Volumetric Rim & Lighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import plotly.graph_objects as go
from PIL import Image

from src.disease_detector import DetectionItem


@dataclass
class DigitalTwinResult:
    """2.5D Digital Twin artifacts and depth-map metadata."""

    depth_map: np.ndarray               # Float32 [0.0, 1.0] depth/elevation inside leaf mask, 0 outside
    depth_preview_rgb: np.ndarray       # Hillshaded + colorized 2D depth relief preview (RGB uint8)
    grid_shape: Tuple[int, int]         # Downsampled mesh dimensions (rows, cols)
    depth_method_label: str
    relief_stats: Dict[str, float]


def generate_leaf_depth_map(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    anomaly_score_map: Optional[np.ndarray] = None,
    vein_map: Optional[np.ndarray] = None,
    lesion_relief: str = "depressed",
) -> np.ndarray:
    """Generate a smooth procedural + image-guided 2.5D depth approximation.

    Combines:
    - Smooth distance-transform laminar arch + gentle organic leaf curl.
    - Midrib & secondary venation micro-ridges.
    - LAB luminance surface micro-texture.
    - Smooth lesion depression/elevation modulation.
    """
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    if np.count_nonzero(mask_u8) < 10:
        return np.zeros(binary_mask.shape[:2], dtype=np.float32)

    # 1. Macro laminar dome from smooth Euclidean distance transform
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    max_d = float(dist.max()) + 1e-6
    norm_dist = np.clip(dist / max_d, 0.0, 1.0)
    laminar_dome = np.power(norm_dist, 0.58)
    laminar_dome = cv2.GaussianBlur(laminar_dome.astype(np.float32), (25, 25), 0)

    # Organic longitudinal arch + subtle lateral wave
    h, w = mask_u8.shape
    y_norm = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    arch = 0.16 * (1.0 - y_norm ** 2) + 0.05 * np.cos(x_norm * np.pi * 1.2)

    # 2. Venation relief (preserve fine secondary veins with max-preserving pass + raised ridge height)
    if vein_map is not None:
        vein_f = vein_map.astype(np.float32) / 255.0
        vein_dil = cv2.dilate(vein_f, np.ones((3, 3), dtype=np.float32))
        vein_crisp = np.maximum(vein_f, vein_dil * 0.72)
        vein_norm = cv2.GaussianBlur(vein_crisp, (3, 3), 0)
    else:
        vein_norm = np.zeros((h, w), dtype=np.float32)

    # 3. Fine surface micro-texture from LAB luminance high-pass
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0] / 255.0
    l_smooth = cv2.GaussianBlur(l_ch, (15, 15), 0)
    micro_tex = np.clip((l_ch - l_smooth) * 1.65, -0.15, 0.15)

    # 4. Disease/anomaly surface relief (cratering or raised pustules)
    if anomaly_score_map is not None:
        anom = cv2.GaussianBlur(anomaly_score_map.astype(np.float32), (9, 9), 0)
        anom_term = (-0.30 * anom) if lesion_relief == "depressed" else (0.30 * anom)
    else:
        anom_term = 0.0

    raw_depth = 0.56 * laminar_dome + arch + 0.36 * vein_norm + micro_tex + anom_term
    raw_depth = np.where(mask_u8 > 0, raw_depth, 0.0)

    leaf_vals = raw_depth[mask_u8 > 0]
    d_min, d_max = float(leaf_vals.min()), float(leaf_vals.max())
    if d_max - d_min > 1e-6:
        norm_depth = np.where(
            mask_u8 > 0,
            0.08 + 0.92 * ((raw_depth - d_min) / (d_max - d_min)),
            0.0,
        )
    else:
        norm_depth = np.where(mask_u8 > 0, 0.5, 0.0)

    return norm_depth.astype(np.float32)


def _render_hillshaded_depth_preview(depth_map: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
    """Create a crisp hillshaded + colorized 2D depth relief preview."""
    gx = cv2.Sobel(depth_map, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth_map, cv2.CV_32F, 0, 1, ksize=3)
    shade = np.clip(0.78 + 2.5 * (-gx * 0.6 - gy * 0.8), 0.32, 1.32)

    depth_u8 = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
    turbo_rgb = cv2.cvtColor(cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB).astype(np.float32)
    shaded = np.clip(turbo_rgb * shade[:, :, None], 0, 255).astype(np.uint8)
    shaded[binary_mask == 0] = (11, 16, 22)
    return shaded


def _build_masked_grid_mesh(
    mask_ds: np.ndarray,
    z_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate valid leaf grid pixels into compact Mesh3d vertices and triangle indices."""
    gh, gw = mask_ds.shape
    rows, cols = np.where(mask_ds)
    if len(rows) < 3:
        empty_f = np.zeros(0, dtype=np.float32)
        empty_i = np.zeros(0, dtype=np.int32)
        return empty_i, empty_i, empty_f, empty_f, empty_f, empty_i, empty_i, empty_i

    vid = np.full((gh, gw), -1, dtype=np.int32)
    vid[rows, cols] = np.arange(len(rows), dtype=np.int32)

    v00 = vid[:-1, :-1]
    v01 = vid[:-1, 1:]
    v10 = vid[1:, :-1]
    v11 = vid[1:, 1:]

    full = (v00 >= 0) & (v01 >= 0) & (v10 >= 0) & (v11 >= 0)
    tri_i = np.concatenate([v00[full], v00[full]])
    tri_j = np.concatenate([v01[full], v11[full]])
    tri_k = np.concatenate([v11[full], v10[full]])

    # Add single triangles on 3-of-4 boundary corners for smooth organic leaf perimeter
    c1 = (v00 >= 0) & (v01 >= 0) & (v10 >= 0) & (v11 < 0)
    c2 = (v00 >= 0) & (v01 >= 0) & (v11 >= 0) & (v10 < 0)
    c3 = (v00 >= 0) & (v10 >= 0) & (v11 >= 0) & (v01 < 0)
    c4 = (v01 >= 0) & (v10 >= 0) & (v11 >= 0) & (v00 < 0)
    tri_i = np.concatenate([tri_i, v00[c1], v00[c2], v00[c3], v01[c4]])
    tri_j = np.concatenate([tri_j, v01[c1], v01[c2], v11[c3], v11[c4]])
    tri_k = np.concatenate([tri_k, v10[c1], v11[c2], v10[c3], v10[c4]])

    vx = cols.astype(np.float32)
    vy = rows.astype(np.float32)
    vz = z_grid[rows, cols].astype(np.float32)
    return rows, cols, vx, vy, vz, tri_i.astype(np.int32), tri_j.astype(np.int32), tri_k.astype(np.int32)


def _camera_eye_for_preset(preset: str) -> Dict[str, float]:
    presets = {
        "isometric": dict(x=1.22, y=-1.38, z=1.08),
        "top": dict(x=0.01, y=-0.08, z=2.05),
        "side": dict(x=1.85, y=-0.35, z=0.42),
        "low_angle": dict(x=1.05, y=-1.65, z=0.52),
    }
    return presets.get(preset, presets["isometric"])


def build_digital_twin(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    texture_rgb: np.ndarray,
    anomaly_score_map: Optional[np.ndarray] = None,
    vein_map: Optional[np.ndarray] = None,
    detections: Optional[List[DetectionItem]] = None,
    surface_mode: str = "texture",
    z_scale: float = 42.0,
    mesh_max_dim: int = 190,
    lesion_relief: str = "depressed",
    show_detection_pins: bool = True,
    camera_preset: str = "isometric",
    show_turntable: bool = True,
    highlight_damage: bool = True,
    damage_threshold: float = 0.42,
) -> Tuple[go.Figure, DigitalTwinResult]:
    """Construct a sculptural interactive Plotly 2.5D/3D Leaf Digital Twin."""
    depth_map = generate_leaf_depth_map(
        image_rgb=image_rgb,
        binary_mask=binary_mask,
        anomaly_score_map=anomaly_score_map,
        vein_map=vein_map,
        lesion_relief=lesion_relief,
    )

    depth_preview_rgb = _render_hillshaded_depth_preview(depth_map, binary_mask)

    h, w = depth_map.shape
    scale = min(1.0, mesh_max_dim / float(max(h, w)))
    gh = max(32, int(round(h * scale)))
    gw = max(32, int(round(w * scale)))

    mask_ds = cv2.resize((binary_mask > 0).astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
    depth_ds = cv2.resize(depth_map, (gw, gh), interpolation=cv2.INTER_LINEAR)
    tex_ds = cv2.resize(texture_rgb, (gw, gh), interpolation=cv2.INTER_AREA)

    # Flip vertically so leaf orientation matches 2D image upright in 3D view
    mask_ds = np.flipud(mask_ds)
    depth_ds = np.flipud(depth_ds)
    tex_ds = np.flipud(tex_ds)

    # Compute downsampled contiguous damaged-region mask for 3D surface highlighting
    dmg_mask_ds = np.zeros((gh, gw), dtype=np.uint8)
    anom_ds = None
    if highlight_damage and anomaly_score_map is not None:
        anom_ds = cv2.resize(anomaly_score_map.astype(np.float32), (gw, gh), interpolation=cv2.INTER_LINEAR)
        anom_ds = np.flipud(anom_ds)
        raw_dmg = (mask_ds & (anom_ds >= damage_threshold)).astype(np.uint8)
        dmg_mask_ds = cv2.morphologyEx(raw_dmg, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

    # Float leaf slightly above turntable pedestal for clean studio depth
    lift = max(3.0, z_scale * 0.14)
    z_top_grid = depth_ds * z_scale + lift
    rows, cols, vx, vy, vz, tri_i, tri_j, tri_k = _build_masked_grid_mesh(mask_ds, z_top_grid)

    if surface_mode == "depth":
        top_trace = go.Mesh3d(
            x=vx,
            y=vy,
            z=vz,
            i=tri_i,
            j=tri_j,
            k=tri_k,
            intensity=vz,
            colorscale="Turbo",
            showscale=True,
            colorbar=dict(
                title=dict(text="Relief", font=dict(color="#cbd5e1", size=11)),
                tickfont=dict(color="#94a3b8", size=10),
                thickness=10,
                len=0.55,
                x=0.96,
            ),
            lighting=dict(ambient=0.72, diffuse=0.75, specular=0.38, roughness=0.40, fresnel=0.20),
            lightposition=dict(x=120, y=140, z=280),
            hovertemplate="X: %{x:.0f}<br>Y: %{y:.0f}<br>Relief Z: %{z:.2f}<extra></extra>",
            name="Adaxial Leaf Surface",
        )
    else:
        # Exact 24-bit per-vertex RGB colors directly from the image pixels, with optional 3D damage region tint
        tex_render = tex_ds.astype(np.float32)
        if highlight_damage and surface_mode == "texture" and np.any(dmg_mask_ds > 0) and anom_ds is not None:
            blend_w = np.where(
                dmg_mask_ds > 0,
                np.clip(0.42 + 0.35 * ((anom_ds - damage_threshold) / max(0.15, 1.0 - damage_threshold)), 0.42, 0.72),
                0.0,
            )[:, :, None]
            highlight_rgb = np.array([244.0, 63.0, 94.0], dtype=np.float32)  # Vivid coral-crimson lesion highlight
            tex_render = tex_render * (1.0 - blend_w) + highlight_rgb * blend_w
        tex_u8 = np.clip(tex_render, 0, 255).astype(np.uint8)
        rgb_pts = tex_u8[rows, cols]
        vertex_colors = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb_pts.tolist()]
        top_trace = go.Mesh3d(
            x=vx,
            y=vy,
            z=vz,
            i=tri_i,
            j=tri_j,
            k=tri_k,
            vertexcolor=vertex_colors,
            lighting=dict(ambient=0.78, diffuse=0.68, specular=0.40, roughness=0.38, fresnel=0.18),
            lightposition=dict(x=120, y=140, z=280),
            hovertemplate="X: %{x:.0f}<br>Y: %{y:.0f}<br>Relief Z: %{z:.2f}<extra></extra>",
            name="Adaxial Leaf Surface",
        )

    traces: List = [top_trace]

    # Volumetric underside surface giving physical 3D leaf lamina thickness when orbited
    thickness = max(1.6, z_scale * 0.065)
    traces.append(
        go.Mesh3d(
            x=vx,
            y=vy,
            z=vz - thickness,
            i=tri_i,
            j=tri_k,
            k=tri_j,
            color="#1c3124",
            lighting=dict(ambient=0.55, diffuse=0.6, specular=0.1, roughness=0.7),
            hoverinfo="skip",
            name="Abaxial Underside",
        )
    )

    # Subtle 3D vein ridge overlay so primary & secondary veins read crisply across the 3D surface
    if vein_map is not None and surface_mode != "depth":
        vein_ds = cv2.resize(
            cv2.dilate(vein_map, np.ones((2, 2), dtype=np.uint8)),
            (gw, gh),
            interpolation=cv2.INTER_AREA,
        )
        vein_ds = np.flipud(vein_ds)
        vr, vc = np.where(mask_ds & (vein_ds > 95))
        if len(vr) > 0:
            step_v = max(1, len(vr) // 2200)
            vr_s, vc_s = vr[::step_v], vc[::step_v]
            vz_s = z_top_grid[vr_s, vc_s] + 0.22
            traces.append(
                go.Scatter3d(
                    x=vc_s.astype(np.float32),
                    y=vr_s.astype(np.float32),
                    z=vz_s.astype(np.float32),
                    mode="markers",
                    marker=dict(size=1.8, color="rgba(215, 255, 220, 0.42)"),
                    hoverinfo="skip",
                    showlegend=False,
                    name="Venation Ridges",
                )
            )

    # Sculpted outer contour rim connecting upper & lower surfaces + faint shadow projection
    contours, _ = cv2.findContours(mask_ds.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        main_cnt = max(contours, key=cv2.contourArea).reshape(-1, 2)
        step = max(1, len(main_cnt) // 220)
        cnt_pts = main_cnt[::step]
        cx_pts = np.append(cnt_pts[:, 0], cnt_pts[0, 0]).astype(np.float32)
        cy_pts = np.append(cnt_pts[:, 1], cnt_pts[0, 1]).astype(np.float32)
        cz_top = np.array(
            [float(depth_ds[int(np.clip(y, 0, gh - 1)), int(np.clip(x, 0, gw - 1))] * z_scale + lift) for x, y in zip(cx_pts, cy_pts)],
            dtype=np.float32,
        )
        traces.append(
            go.Scatter3d(
                x=cx_pts,
                y=cy_pts,
                z=cz_top + 0.35,
                mode="lines",
                line=dict(color="#10b981", width=3),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        # Ground-plane silhouette shadow
        traces.append(
            go.Scatter3d(
                x=cx_pts,
                y=cy_pts,
                z=np.full_like(cx_pts, 0.2),
                mode="lines",
                line=dict(color="rgba(16, 185, 129, 0.28)", width=2),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # 3D contour borders wrapping each highlighted damaged lesion region
    if highlight_damage and np.any(dmg_mask_ds > 0):
        dmg_cnts, _ = cv2.findContours(dmg_mask_ds, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dx_all, dy_all, dz_all = [], [], []
        for cnt in dmg_cnts:
            if cv2.contourArea(cnt) < 8.0 or len(cnt) < 3:
                continue
            pts = cnt.reshape(-1, 2)
            step_d = max(1, len(pts) // 90)
            pts_s = pts[::step_d]
            px = np.append(pts_s[:, 0], pts_s[0, 0]).astype(np.float32)
            py = np.append(pts_s[:, 1], pts_s[0, 1]).astype(np.float32)
            pz = np.array(
                [float(z_top_grid[int(np.clip(y, 0, gh - 1)), int(np.clip(x, 0, gw - 1))]) + 0.45 for x, y in zip(px, py)],
                dtype=np.float32,
            )
            dx_all.extend(px.tolist() + [None])
            dy_all.extend(py.tolist() + [None])
            dz_all.extend(pz.tolist() + [None])
        if dx_all:
            traces.append(
                go.Scatter3d(
                    x=dx_all,
                    y=dy_all,
                    z=dz_all,
                    mode="lines",
                    line=dict(color="#ff4d6d", width=4),
                    hoverinfo="skip",
                    name="Damaged Region",
                )
            )

    # Minimal circular botanical turntable rings (replaces cluttered box grids)
    if show_turntable:
        cx_mid, cy_mid = (gw - 1) * 0.5, (gh - 1) * 0.5
        rad = max(gw, gh) * 0.56
        theta = np.linspace(0, 2 * np.pi, 96)
        for factor, clr, w_px in [(1.0, "rgba(56, 189, 248, 0.28)", 2), (0.72, "rgba(148, 163, 184, 0.14)", 1)]:
            traces.append(
                go.Scatter3d(
                    x=cx_mid + rad * factor * np.cos(theta),
                    y=cy_mid + rad * factor * np.sin(theta),
                    z=np.zeros_like(theta),
                    mode="lines",
                    line=dict(color=clr, width=w_px),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    # Optional 3D detection callout pins
    if show_detection_pins and detections:
        pin_x, pin_y, pin_z, pin_txt = [], [], [], []
        stem_x, stem_y, stem_z = [], [], []
        for det in detections:
            if det.bbox_xyxy is None:
                continue
            bx1, by1, bx2, by2 = det.bbox_xyxy
            cx = ((bx1 + bx2) * 0.5) * (gw / float(w))
            cy_img = ((by1 + by2) * 0.5) * (gh / float(h))
            cy = (gh - 1) - cy_img
            ix = int(np.clip(round(cx), 0, gw - 1))
            iy = int(np.clip(round(cy), 0, gh - 1))
            local_z = float(depth_ds[iy, ix] * z_scale + lift) if mask_ds[iy, ix] else float(z_scale * 0.5 + lift)
            top_z = local_z + max(6.0, z_scale * 0.24)
            pin_x.append(cx)
            pin_y.append(cy)
            pin_z.append(top_z)
            pin_txt.append(f"{det.class_name} ({det.confidence:.0%})")
            stem_x.extend([cx, cx, None])
            stem_y.extend([cy, cy, None])
            stem_z.extend([local_z, top_z, None])

        if pin_x:
            traces.append(
                go.Scatter3d(
                    x=stem_x,
                    y=stem_y,
                    z=stem_z,
                    mode="lines",
                    line=dict(color="rgba(244, 63, 94, 0.75)", width=3),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            traces.append(
                go.Scatter3d(
                    x=pin_x,
                    y=pin_y,
                    z=pin_z,
                    mode="markers+text",
                    text=pin_txt,
                    textposition="top center",
                    marker=dict(size=6, color="#f43f5e", symbol="diamond", line=dict(color="#ffffff", width=1)),
                    textfont=dict(color="#f8fafc", size=11),
                    name="Detected Region",
                )
            )

    axis_hidden = dict(
        visible=False,
        showgrid=False,
        showbackground=False,
        zeroline=False,
    )

    fig = go.Figure(data=traces)
    fig.update_layout(
        margin=dict(l=0, r=0, t=8, b=0),
        height=560,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0", family="Plus Jakarta Sans, Inter, sans-serif"),
        showlegend=False,
        scene=dict(
            bgcolor="#070b0f",
            xaxis=axis_hidden,
            yaxis=axis_hidden,
            zaxis=dict(**axis_hidden, range=[0, max(18.0, z_scale * 1.48 + lift)]),
            aspectmode="data",
            dragmode="orbit",
            camera=dict(eye=_camera_eye_for_preset(camera_preset)),
        ),
    )

    leaf_depths = depth_map[binary_mask > 0]
    relief_stats = {
        "mean_normalized_depth": round(float(leaf_depths.mean()), 4) if leaf_depths.size else 0.0,
        "std_normalized_depth": round(float(leaf_depths.std()), 4) if leaf_depths.size else 0.0,
        "z_exaggeration": float(z_scale),
    }

    twin_result = DigitalTwinResult(
        depth_map=depth_map,
        depth_preview_rgb=depth_preview_rgb,
        grid_shape=(gh, gw),
        depth_method_label=(
            "Procedural + image-guided 2.5D relief (distance-transform laminar dome + "
            "venation ridges + luminance micro-texture + lesion relief + volumetric underside; non-metric)"
        ),
        relief_stats=relief_stats,
    )
    return fig, twin_result

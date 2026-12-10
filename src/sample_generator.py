"""Generate clean synthetic demo tomato leaf images for pipeline demonstration and automated testing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import cv2
import numpy as np


def _make_tomato_leaflet_mask(h: int = 480, w: int = 640) -> np.ndarray:
    """Create a realistic serrated tomato-like leaf silhouette."""
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    pts = []
    for a in angles:
        # Elongated ovate leaf shape + subtle serration
        rx = 115.0 * (1.0 + 0.05 * np.sin(14 * a))
        ry = 185.0 * (1.0 + 0.04 * np.sin(14 * a))
        taper = 1.0 - 0.28 * np.sin(a)  # Narrower tip at top
        x = cx + rx * np.cos(a) * max(0.55, taper)
        y = cy + ry * np.sin(a)
        pts.append([int(round(x)), int(round(y))])
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    # Petiole stem at bottom
    cv2.line(mask, (cx, cy + 160), (cx + 8, cy + 215), 255, thickness=10)
    return mask


def generate_demo_leaf(condition: str = "spotted") -> np.ndarray:
    """Generate a synthetic RGB leaf image ('healthy' or 'spotted') on a neutral studio background."""
    h, w = 480, 640
    rng = np.random.default_rng(42 if condition == "spotted" else 7)

    # Neutral light-grey studio surface with slight vignette
    bg = np.full((h, w, 3), 226, dtype=np.float32)
    noise = rng.normal(0, 3.0, (h, w, 3))
    canvas = np.clip(bg + noise, 0, 255).astype(np.uint8)

    mask = _make_tomato_leaflet_mask(h, w)
    leaf = np.zeros_like(canvas, dtype=np.float32)
    leaf[:, :, 0] = 58
    leaf[:, :, 1] = 138
    leaf[:, :, 2] = 52

    # Natural lamina texture
    tex = rng.normal(0, 7.0, (h, w, 1))
    leaf = np.clip(leaf + tex, 0, 255)

    # Central midrib + secondary veins (lighter green)
    cx, cy = w // 2, h // 2
    cv2.line(leaf, (cx, cy - 170), (cx, cy + 185), (112, 178, 86), 3)
    for dy in range(-120, 140, 42):
        cv2.line(leaf, (cx, cy + dy), (cx - 72, cy + dy - 26), (98, 166, 78), 2)
        cv2.line(leaf, (cx, cy + dy), (cx + 72, cy + dy - 26), (98, 166, 78), 2)

    if condition == "spotted":
        # Add chlorotic yellow halos + necrotic brown target spots
        spots = [
            (cx - 38, cy - 45, 24, 18),
            (cx + 42, cy + 15, 28, 22),
            (cx - 22, cy + 70, 20, 16),
            (cx + 25, cy - 88, 17, 14),
        ]
        for sx, sy, rx, ry in spots:
            cv2.ellipse(leaf, (sx, sy), (rx + 8, ry + 8), 15, 0, 360, (192, 178, 52), -1)
            cv2.ellipse(leaf, (sx, sy), (rx, ry), 15, 0, 360, (96, 62, 34), -1)
            cv2.ellipse(leaf, (sx, sy), (max(4, rx // 2), max(4, ry // 2)), 15, 0, 360, (48, 34, 24), -1)

    leaf_u8 = np.clip(leaf, 0, 255).astype(np.uint8)
    leaf_u8 = cv2.GaussianBlur(leaf_u8, (3, 3), 0)
    out = np.where(mask[:, :, None] > 0, leaf_u8, canvas)
    return out


def ensure_sample_images(samples_dir: Path) -> Dict[str, Path]:
    """Write demo leaf images into samples/ if not already present."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for cond, fname in [("spotted", "demo_spotted_leaf.png"), ("healthy", "demo_healthy_leaf.png")]:
        p = samples_dir / fname
        if not p.exists():
            rgb = generate_demo_leaf(cond)
            cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        paths[cond] = p
    return paths

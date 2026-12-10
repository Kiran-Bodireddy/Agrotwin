"""Fit the empirical Tomato Leaf Domain & Chromatic Health Profile from AGROSARTHI."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.color_texture import analyze_color_and_texture
from src.preprocessing import preprocess_image
from src.segmentation import segment_leaf
from src.tomato_validator import extract_leaf_embedding, extract_shape_vector


def fit_profile(
    dataset_dir: Path = config.DATASETS_DIR / "agrosarthi_raw",
    samples_per_class: int = 120,
    n_clusters: int = 24,
    seed: int = 42,
) -> Path:
    """Calibrate MobileNetV3 centroids, shape OOD bounds, and Chromatic Health model."""
    rng = random.Random(seed)
    train_img_dir = dataset_dir / "train" / "images"
    train_lbl_dir = dataset_dir / "train" / "labels"

    by_cls = defaultdict(list)
    for lp in sorted(train_lbl_dir.glob("*.txt")):
        txt = lp.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            continue
        cid = int(float(txt.splitlines()[0].split()[0]))
        for ext in (".jpg", ".jpeg", ".png"):
            ip = train_img_dir / f"{lp.stem}{ext}"
            if ip.exists():
                by_cls[cid].append(ip)
                break

    train_paths = []
    val_paths = []
    for cid in sorted(by_cls):
        items = list(by_cls[cid])
        rng.shuffle(items)
        split_idx = min(len(items), samples_per_class)
        val_take = min(len(items) - split_idx, max(5, samples_per_class // 4))
        train_paths.extend(items[:split_idx])
        val_paths.extend(items[split_idx : split_idx + val_take])

    print(f"Fitting tomato domain profile on {len(train_paths)} train + {len(val_paths)} holdout leaves...")

    train_embs = []
    train_shapes = []
    for ip in train_paths:
        prep = preprocess_image(ip, ip.name, max_dim=480, enable_denoise=False, enable_clahe=True)
        seg = segment_leaf(prep.enhanced_rgb, use_grabcut_refinement=False)
        if seg.leaf_area_ratio < 0.04:
            continue
        train_embs.append(extract_leaf_embedding(prep.resized_rgb, seg.binary_mask))
        train_shapes.append(extract_shape_vector(seg.binary_mask))

    emb_mat = np.vstack(train_embs).astype(np.float32)
    shape_mat = np.vstack(train_shapes).astype(np.float32)

    km = KMeans(n_clusters=min(n_clusters, len(emb_mat)), random_state=seed, n_init=10)
    km.fit(emb_mat)
    centroids = km.cluster_centers_.astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8

    shape_mean = shape_mat.mean(axis=0).astype(np.float32)
    cov = np.cov(shape_mat, rowvar=False) + np.eye(shape_mat.shape[1], dtype=np.float32) * 1e-3
    shape_inv_cov = np.linalg.inv(cov).astype(np.float32)

    # Calibrate empirical thresholds on holdout real tomato leaves
    val_sims = []
    val_shapes = []
    for ip in val_paths:
        prep = preprocess_image(ip, ip.name, max_dim=480, enable_denoise=False, enable_clahe=True)
        seg = segment_leaf(prep.enhanced_rgb, use_grabcut_refinement=False)
        if seg.leaf_area_ratio < 0.04:
            continue
        emb = extract_leaf_embedding(prep.resized_rgb, seg.binary_mask)
        val_sims.append(float(np.max(centroids @ emb)))
        val_shapes.append(extract_shape_vector(seg.binary_mask))

    val_shape_mat = np.vstack(val_shapes).astype(np.float32)
    # Empirical lower bound tolerating compound leaves & outdoor crops while rejecting out-of-domain leaves
    sim_p01 = float(np.percentile(val_sims, 1.0))
    sim_z = float(np.mean(val_sims) - 3.5 * np.std(val_sims))
    sim_threshold = float(min(sim_p01 - 0.11, sim_z))

    # One-sided botanical margin bounds (tomato leaves are lobed/serrated, never ultra-smooth lanceolate)
    sol_upper = float(np.percentile(shape_mat[:, 0], 98.0))
    hull_lower = float(np.percentile(shape_mat[:, 2], 5.0))
    ar_upper = float(np.percentile(shape_mat[:, 3], 98.0))
    shape_threshold = float(max(3.5, np.percentile(
        [float(np.sqrt(max(0.0, float((sv - shape_mean) @ shape_inv_cov @ (sv - shape_mean))))) for sv in val_shape_mat],
        99.0,
    )))

    # Fit resolution-invariant Chromatic Health (Healthy=0 vs Diseased=1) classifier
    healthy_cls_id = 8  # "Tomato healthy" in AGROSARTHI
    h_items = list(by_cls.get(healthy_cls_id, []))
    rng.shuffle(h_items)
    d_items = []
    for cid in sorted(by_cls):
        if cid != healthy_cls_id:
            lst = list(by_cls[cid])
            rng.shuffle(lst)
            d_items.extend(lst[:30])
    rng.shuffle(d_items)

    def _cfeat(img_path: Path) -> list[float]:
        prep = preprocess_image(img_path, img_path.name, max_dim=320, enable_denoise=True, enable_clahe=False)
        seg = segment_leaf(prep.enhanced_rgb, use_grabcut_refinement=False)
        c = analyze_color_and_texture(prep.resized_rgb, seg.binary_mask)
        return [c.green_pct, c.yellow_pct, c.brown_pct, c.dark_region_pct, c.other_tone_pct]

    X_health, y_health = [], []
    for ip in h_items[:150]:
        X_health.append(_cfeat(ip))
        y_health.append(0)
    for ip in d_items[:150]:
        X_health.append(_cfeat(ip))
        y_health.append(1)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(np.array(X_health, dtype=np.float32))
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_scaled, np.array(y_health, dtype=np.int32))

    # Calibrate empirical healthy probability threshold on holdout healthy leaves
    holdout_h = h_items[150:200]
    h_probs = []
    for ip in holdout_h:
        fv = scaler.transform(np.array([_cfeat(ip)], dtype=np.float32))
        h_probs.append(float(lr.predict_proba(fv)[0][0]))
    health_threshold = float(np.percentile(h_probs, 40.0)) if h_probs else 0.60

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.TOMATO_DOMAIN_PROFILE
    np.savez(
        str(out_path),
        centroids=centroids,
        sim_threshold=np.array(sim_threshold, dtype=np.float32),
        shape_mean=shape_mean,
        shape_inv_cov=shape_inv_cov,
        shape_threshold=np.array(shape_threshold, dtype=np.float32),
        sol_upper=np.array(sol_upper, dtype=np.float32),
        hull_lower=np.array(hull_lower, dtype=np.float32),
        ar_upper=np.array(ar_upper, dtype=np.float32),
        health_mean=scaler.mean_.astype(np.float32),
        health_scale=scaler.scale_.astype(np.float32),
        health_coef=lr.coef_[0].astype(np.float32),
        health_intercept=lr.intercept_.astype(np.float32),
        health_threshold=np.array(health_threshold, dtype=np.float32),
    )
    print(f"Saved tomato domain + chromatic health profile -> {out_path}")
    print(f"Holdout tomato similarity: min={min(val_sims):.3f}, threshold={sim_threshold:.3f}, median={np.median(val_sims):.3f}")
    print(f"Botanical bounds: sol_p98={sol_upper:.3f}, hull_p05={hull_lower:.3f}, ar_p98={ar_upper:.2f}")
    print(f"Holdout chromatic P(healthy): p15={health_threshold:.3f}, median={np.median(h_probs):.3f}")
    return out_path


if __name__ == "__main__":
    fit_profile()

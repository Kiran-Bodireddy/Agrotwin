"""Central configuration for the Tomato Leaf Health Analysis and 2.5D Digital Twin project."""

import os
from pathlib import Path

# Prevent Anaconda MKL / PyTorch duplicate OpenMP runtime abort on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
SAMPLES_DIR = BASE_DIR / "samples"

# Dataset acquisition settings (AGROSARTHI on Roboflow Universe)
ROBOFLOW_WORKSPACE = "samikshas-space"
ROBOFLOW_PROJECT = "agrosarthi-pap6r"
ROBOFLOW_VERSION = 1
ROBOFLOW_URL = "https://universe.roboflow.com/samikshas-space/agrosarthi-pap6r/dataset/1"
TARGET_SUBSET_IMAGES = 2000

# Image preprocessing defaults
MAX_IMAGE_DIM = 640
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
DENOISE_D = 5
DENOISE_SIGMA_COLOR = 35
DENOISE_SIGMA_SPACE = 35

# Provisional damage severity thresholds (% of leaf area; configurable, NOT clinically validated)
PROVISIONAL_SEVERITY_THRESHOLDS = {
    "low_max_pct": 10.0,       # < 10%: Low visible damage
    "moderate_max_pct": 30.0,  # 10% - 30%: Moderate visible damage; >= 30%: High visible damage
}
HEALTHY_GREEN_PCT_THRESHOLD = 97.0

# Inference defaults
DEFAULT_YOLO_MODEL = "yolov8n.pt"
FINETUNED_BEST_WEIGHTS = MODELS_DIR / "agrosarthi_best.pt"
TOMATO_DOMAIN_PROFILE = MODELS_DIR / "tomato_domain_profile.npz"
CONFIDENCE_THRESHOLD = 0.28
IOU_THRESHOLD = 0.45
MIN_LEAF_BOX_OVERLAP = 0.25

# Allowed upload formats
ALLOWED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

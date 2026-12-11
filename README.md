# AgroTwin — Tomato Leaf Health Analysis & 2.5D Digital Twin

**Live Web Studio:** https://agrotwin-studio.onrender.com

A research-oriented computer vision and deep learning project that analyses tomato leaf images, validates tomato-leaf domain membership, segments the leaf, detects diseases with CNN/YOLO, extracts pixel-unit morphological & venation features, analyses masked colour/texture descriptors, estimates visible damage, renders an interactive 2.5D Digital Twin, and generates an automated diagnostic report.

> **Disclaimer:** This is a research-oriented mini-project prototype, not a production-certified agricultural diagnostic system.

---

## Project Structure

```
CNN Project -SIC/
├── app.py                      # Interactive Streamlit Dashboard (Modules 9 & 10)
├── config.py                   # Central configurable settings & provisional thresholds
├── requirements.txt            # Python dependencies
├── src/
│   ├── dataset_manager.py      # Roboflow download / ZIP extract, data.yaml & annotation audit, balanced subsetting
│   ├── preprocessing.py        # Module 1: Validation, resize, bilateral denoise, CLAHE, normalization
│   ├── segmentation.py         # Module 2: LAB saliency + HSV cues + Otsu + morphology + GrabCut fallback
│   ├── disease_detector.py     # Module 3: Ultralytics YOLO / ResNet18 CNN trainer, evaluator & inference
│   ├── morphology.py           # Module 4: Pixel-unit area, perimeter, length/width, symmetry, compactness, veins
│   ├── color_texture.py        # Module 5: Masked RGB/HSV distribution, LBP, and GLCM texture descriptors
│   ├── visualization.py        # Module 6: Distinct overlays for boxes, visual attention heatmap, & pixel masks
│   ├── damage_estimator.py     # Module 7: Separate pixel mask / bbox coverage / visual estimate + provisional severity
│   ├── digital_twin.py         # Module 8: Interactive Plotly 2.5D leaf digital twin with procedural relief
│   ├── report_generator.py     # Module 10: Exportable JSON, Markdown, and printable HTML diagnostic reports
│   └── sample_generator.py     # Built-in synthetic leaf samples for immediate demonstration
├── scripts/
│   ├── prepare_dataset.py      # CLI dataset download/extract + audit + balanced subsetting
│   └── train_evaluate.py       # CLI model fine-tuning and test-set evaluation
└── tests/
    └── test_pipeline.py        # End-to-end automated verification tests
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Acquire & Inspect the AGROSARTHI Dataset
Dataset page: https://universe.roboflow.com/samikshas-space/agrosarthi-pap6r/dataset/1

- **Option A — Using your Roboflow API key (via environment variable, never hardcoded):**
  ```powershell
  $env:ROBOFLOW_API_KEY="YOUR_KEY"
  python scripts/prepare_dataset.py
  ```
- **Option B — Using a manually downloaded YOLOv8 ZIP:**
  ```bash
  python scripts/prepare_dataset.py --zip-path path/to/agrosarthi.zip
  ```
- **Option C — Directly inside the Streamlit UI:** open the **Dataset & Model Hub** tab.

This creates an audit report in `reports/dataset_audit_report.md` and a class-balanced, leakage-free subset (~1,000 images) in `datasets/agrosarthi_subset/`.

### 3. Fine-Tune & Evaluate the Model
- **Option A — Train on Google Colab T4 GPU (Recommended):**
  Upload [notebooks/train_agrosarthi_colab.ipynb](notebooks/train_agrosarthi_colab.ipynb) to Google Colab (Runtime -> T4 GPU), run all cells to train on the balanced 2,000-image subset, and copy the downloaded `agrosarthi_best.pt` and `evaluation_metrics.json` into `models/`.
- **Option B — Train locally:**
  ```bash
  python scripts/train_evaluate.py --dataset-dir datasets/agrosarthi_subset --epochs 20 --imgsz 416
  ```
Best weights are saved to `models/agrosarthi_best.pt` and real test-set metrics (Precision, Recall, F1, mAP@50, Confusion Matrix) are saved to `models/evaluation_metrics.json`.

### 4. Run the Interactive 2.5D Digital Twin Dashboard

**Option A — Awwwards / Kamal's Folio Edition (7-Act Scroll Studio + Real-Time SSE Streaming):**
```bash
python studio_server.py
```
Then open `http://127.0.0.1:8050`.

**Option B — Streamlit Dashboard (Live Stage Cards):**
```bash
streamlit run app.py
```

### 5. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

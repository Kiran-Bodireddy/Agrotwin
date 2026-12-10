"""Module 3: CNN-Based Multi-Class Disease Detection (Ultralytics YOLO & PyTorch CNN fallback)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from src.dataset_manager import DatasetAuditReport, inspect_dataset


@dataclass
class DetectionItem:
    """Single disease/object detection prediction."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Optional[List[float]] = None     # [x1, y1, x2, y2] in processed image pixel coords
    polygon_xy: Optional[List[List[float]]] = None  # Only populated if trained on polygon masks


@dataclass
class DetectionResult:
    """Outputs of Module 3 inference."""

    detections: List[DetectionItem]
    predicted_primary_class: str
    primary_confidence: float
    model_status: str           # "fine_tuned_yolo", "fine_tuned_classifier", "pretrained_generic_fallback", "no_model_weights"
    task_type: str              # "detection", "segmentation", "classification"
    has_pixel_masks: bool
    annotated_rgb: np.ndarray
    evaluation_metrics: Optional[Dict[str, Any]] = None
    limitation_note: str = ""


def _color_for_class(class_id: int) -> Tuple[int, int, int]:
    palette = [
        (239, 83, 80),    # Red
        (255, 167, 38),   # Orange
        (255, 238, 88),   # Yellow
        (102, 187, 106),  # Green
        (38, 198, 218),   # Cyan
        (171, 71, 188),   # Purple
        (236, 64, 122),   # Pink
        (66, 165, 245),   # Blue
    ]
    return palette[class_id % len(palette)]


def draw_detections_on_image(image_rgb: np.ndarray, detections: List[DetectionItem]) -> np.ndarray:
    """Render bounding boxes (and polygons if present) with confidence labels on RGB image."""
    canvas = image_rgb.copy()
    # Draw lower-confidence items first so the primary (highest-confidence) label stays on top
    ordered = sorted(detections, key=lambda d: d.confidence)
    for det in ordered:
        color = _color_for_class(det.class_id)
        if det.polygon_xy and len(det.polygon_xy) >= 3:
            pts = np.array(det.polygon_xy, dtype=np.int32).reshape((-1, 1, 2))
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [pts], color)
            canvas = cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0)
            cv2.polylines(canvas, [pts], True, color, 2)

        if det.bbox_xyxy is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{det.class_name} ({det.confidence:.2f})"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            ty = max(th + 6, y1)
            cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty + baseline - 2), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 3, ty - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )
    return canvas


def load_saved_evaluation_metrics() -> Optional[Dict[str, Any]]:
    """Load real evaluation metrics saved after training/testing, if available."""
    metrics_path = config.MODELS_DIR / "evaluation_metrics.json"
    if metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


class DiseaseDetector:
    """Wrapper supporting fine-tuned AGROSARTHI YOLO / CNN models and honest pretrained fallback."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        conf_threshold: float = config.CONFIDENCE_THRESHOLD,
        iou_threshold: float = config.IOU_THRESHOLD,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.weights_path = Path(weights_path) if weights_path else config.FINETUNED_BEST_WEIGHTS
        self.classifier_path = config.MODELS_DIR / "agrosarthi_classifier_best.pt"
        self._model = None
        self._model_mode = "unloaded"
        self._class_names: Dict[int, str] = {}
        self._load_model()

    def _load_model(self) -> None:
        # 1. Fine-tuned YOLO checkpoint
        if self.weights_path.exists():
            from ultralytics import YOLO

            self._model = YOLO(str(self.weights_path))
            self._model_mode = "fine_tuned_yolo"
            return

        # 2. Fine-tuned PyTorch classifier fallback (if dataset was classification-only)
        if self.classifier_path.exists():
            import torch
            import torchvision.models as models

            ckpt = torch.load(str(self.classifier_path), map_location="cpu", weights_only=False)
            self._class_names = ckpt["class_names"]
            num_classes = len(self._class_names)
            net = models.resnet18(weights=None)
            net.fc = torch.nn.Linear(net.fc.in_features, num_classes)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self._model = net
            self._model_mode = "fine_tuned_classifier"
            return

        # 3. Pretrained YOLO baseline fallback (not fine-tuned on AGROSARTHI)
        try:
            from ultralytics import YOLO

            local_base = config.MODELS_DIR / config.DEFAULT_YOLO_MODEL
            model_ref = str(local_base) if local_base.exists() else config.DEFAULT_YOLO_MODEL
            self._model = YOLO(model_ref)
            self._model_mode = "pretrained_generic_fallback"
        except Exception:
            self._model = None
            self._model_mode = "no_model_weights"

    def predict(self, image_rgb: np.ndarray) -> DetectionResult:
        """Run inference on an RGB image without fabricating metrics or labels."""
        eval_metrics = load_saved_evaluation_metrics()

        if self._model is None:
            return DetectionResult(
                detections=[],
                predicted_primary_class="Model weights unavailable",
                primary_confidence=0.0,
                model_status="no_model_weights",
                task_type="detection",
                has_pixel_masks=False,
                annotated_rgb=image_rgb.copy(),
                evaluation_metrics=eval_metrics,
                limitation_note=(
                    "No fine-tuned AGROSARTHI weights or downloadable pretrained weights are available. "
                    "Acquire the AGROSARTHI dataset and run training to enable disease detection."
                ),
            )

        if self._model_mode == "fine_tuned_classifier":
            import torch
            from torchvision import transforms

            tfm = transforms.Compose(
                [
                    transforms.ToPILImage(),
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            tensor = tfm(image_rgb).unsqueeze(0)
            with torch.no_grad():
                logits = self._model(tensor)
                probs = torch.softmax(logits, dim=1)[0].numpy()
            best_id = int(np.argmax(probs))
            best_conf = float(probs[best_id])
            best_name = self._class_names.get(best_id, f"class_{best_id}")
            det = DetectionItem(class_id=best_id, class_name=best_name, confidence=best_conf)
            return DetectionResult(
                detections=[det],
                predicted_primary_class=best_name,
                primary_confidence=best_conf,
                model_status="fine_tuned_classifier",
                task_type="classification",
                has_pixel_masks=False,
                annotated_rgb=image_rgb.copy(),
                evaluation_metrics=eval_metrics,
                limitation_note="Classification-only CNN model; spatial bounding boxes are not predicted.",
            )

        # YOLO inference expects OpenCV BGR when given a numpy ndarray;
        # agnostic_nms prevents duplicate overlapping whole-leaf boxes across classes.
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        results = self._model.predict(
            source=image_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            agnostic_nms=True,
            verbose=False,
        )
        res = results[0]
        names_map = res.names or {}
        detections: List[DetectionItem] = []
        has_masks = getattr(res, "masks", None) is not None and len(res.masks) > 0

        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            polys = res.masks.xy if has_masks else [None] * len(boxes_xyxy)

            for box, conf, cid, poly in zip(boxes_xyxy, confs, clss, polys):
                cname = str(names_map.get(int(cid), f"class_{cid}"))
                poly_list = poly.tolist() if poly is not None else None
                detections.append(
                    DetectionItem(
                        class_id=int(cid),
                        class_name=cname,
                        confidence=float(conf),
                        bbox_xyxy=[float(v) for v in box],
                        polygon_xy=poly_list,
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)

        if self._model_mode == "pretrained_generic_fallback":
            limitation = (
                "Running generic COCO-pretrained YOLOv8n fallback because AGROSARTHI fine-tuned "
                "weights (`models/agrosarthi_best.pt`) do not exist yet. Generic COCO weights do NOT "
                "predict tomato leaf disease classes; download AGROSARTHI and run `scripts/train_evaluate.py` "
                "to obtain disease-specific predictions."
            )
            primary_cls = (
                f"[Generic Pretrained] {detections[0].class_name}"
                if detections
                else "Pending AGROSARTHI Fine-Tuning"
            )
            primary_conf = detections[0].confidence if detections else 0.0
        else:
            limitation = ""
            primary_cls = detections[0].class_name if detections else "No disease region detected"
            primary_conf = detections[0].confidence if detections else 0.0

        annotated = draw_detections_on_image(image_rgb, detections)
        return DetectionResult(
            detections=detections,
            predicted_primary_class=primary_cls,
            primary_confidence=round(primary_conf, 4),
            model_status=self._model_mode,
            task_type="segmentation" if has_masks else "detection",
            has_pixel_masks=bool(has_masks and self._model_mode == "fine_tuned_yolo"),
            annotated_rgb=annotated,
            evaluation_metrics=eval_metrics,
            limitation_note=limitation,
        )


def train_and_evaluate(
    dataset_root: Path,
    epochs: int = 20,
    imgsz: int = 416,
    batch: int = 8,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Inspect dataset format and train + evaluate the appropriate lightweight model."""
    audit: DatasetAuditReport = inspect_dataset(dataset_root)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if audit.format_type in ("yolo_bbox", "yolo_polygon", "yolo_mixed"):
        return _train_evaluate_yolo(Path(audit.dataset_root), audit, epochs=epochs, imgsz=imgsz, batch=batch, device=device)
    elif audit.format_type == "classification_folders":
        return _train_evaluate_classifier(Path(audit.dataset_root), audit, epochs=epochs, batch=batch, device=device)
    else:
        raise ValueError(
            f"Cannot train model: unsupported or empty dataset format '{audit.format_type}'. "
            "Verify data.yaml and label files first."
        )


def _train_evaluate_yolo(
    dataset_root: Path,
    audit: DatasetAuditReport,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
) -> Dict[str, Any]:
    from ultralytics import YOLO

    is_seg = audit.format_type == "yolo_polygon"
    base_weights = "yolov8n-seg.pt" if is_seg else "yolov8n.pt"
    model = YOLO(base_weights)

    data_yaml = dataset_root / "data.yaml"
    train_res = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(config.MODELS_DIR / "runs"),
        name="agrosarthi_yolo",
        exist_ok=True,
        patience=8,
        workers=0,
    )

    best_pt = Path(model.trainer.best)
    import shutil

    shutil.copy2(best_pt, config.FINETUNED_BEST_WEIGHTS)

    # Evaluate on untouched test split (or valid if test unavailable)
    eval_split = "test" if "test" in audit.splits_found else "valid"
    best_model = YOLO(str(config.FINETUNED_BEST_WEIGHTS))
    val_metrics = best_model.val(data=str(data_yaml), split=eval_split, imgsz=imgsz, device=device)

    box_metrics = val_metrics.box
    precision = float(box_metrics.mp)
    recall = float(box_metrics.mr)
    f1 = float((2 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    map50 = float(box_metrics.map50)
    map50_95 = float(box_metrics.map)

    per_class = {}
    for idx, cid in enumerate(box_metrics.ap_class_index):
        cname = audit.class_names.get(int(cid), f"class_{cid}")
        p_c, r_c, ap50_c, ap_c = box_metrics.class_result(idx)
        f1_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        per_class[cname] = {
            "precision": round(float(p_c), 4),
            "recall": round(float(r_c), 4),
            "f1": round(float(f1_c), 4),
            "mAP50": round(float(ap50_c), 4),
            "mAP50_95": round(float(ap_c), 4),
        }

    cm_matrix = (
        val_metrics.confusion_matrix.matrix.tolist()
        if getattr(val_metrics, "confusion_matrix", None) is not None
        else []
    )

    report = {
        "model_type": "YOLOv8n-seg" if is_seg else "YOLOv8n",
        "evaluated_split": eval_split,
        "epochs_requested": epochs,
        "imgsz": imgsz,
        "overall": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
        },
        "per_class": per_class,
        "confusion_matrix": cm_matrix,
        "class_names": audit.class_names,
        "weights_path": str(config.FINETUNED_BEST_WEIGHTS),
    }
    with open(config.MODELS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def _train_evaluate_classifier(
    dataset_root: Path,
    audit: DatasetAuditReport,
    epochs: int,
    batch: int,
    device: str,
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    from sklearn.metrics import classification_report, confusion_matrix
    from torch.utils.data import DataLoader
    from torchvision import datasets, models, transforms

    tfm_train = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tfm_eval = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(dataset_root / "train", transform=tfm_train)
    val_dir = dataset_root / ("valid" if (dataset_root / "valid").exists() else "val")
    test_dir = dataset_root / ("test" if (dataset_root / "test").exists() else val_dir.name)
    val_ds = datasets.ImageFolder(val_dir, transform=tfm_eval)
    test_ds = datasets.ImageFolder(test_dir, transform=tfm_eval)

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch, shuffle=False)

    num_classes = len(train_ds.classes)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    ckpt_path = config.MODELS_DIR / "agrosarthi_classifier_best.pt"
    idx_to_class = {i: c for i, c in enumerate(train_ds.classes)}

    for _ in range(epochs):
        model.train()
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                preds = model(imgs.to(device)).argmax(dim=1).cpu()
                correct += int((preds == lbls).sum())
                total += len(lbls)
        acc = correct / max(1, total)
        if acc >= best_val_acc:
            best_val_acc = acc
            torch.save({"state_dict": model.state_dict(), "class_names": idx_to_class}, ckpt_path)

    # Test evaluation
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, lbls in test_loader:
            preds = model(imgs.to(device)).argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(lbls.tolist())

    cls_rep = classification_report(y_true, y_pred, target_names=train_ds.classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    report = {
        "model_type": "ResNet18-Classifier",
        "evaluated_split": test_dir.name,
        "overall": {
            "precision": round(float(cls_rep["macro avg"]["precision"]), 4),
            "recall": round(float(cls_rep["macro avg"]["recall"]), 4),
            "f1": round(float(cls_rep["macro avg"]["f1-score"]), 4),
            "accuracy": round(float(cls_rep["accuracy"]), 4),
        },
        "per_class": {
            cname: {
                "precision": round(float(cls_rep[cname]["precision"]), 4),
                "recall": round(float(cls_rep[cname]["recall"]), 4),
                "f1": round(float(cls_rep[cname]["f1-score"]), 4),
            }
            for cname in train_ds.classes
        },
        "confusion_matrix": cm,
        "class_names": idx_to_class,
        "weights_path": str(ckpt_path),
    }
    with open(config.MODELS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report

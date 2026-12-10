"""CLI script to train and evaluate the lightweight CNN/YOLO model on AGROSARTHI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.disease_detector import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate lightweight detector/classifier on AGROSARTHI.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=config.DATASETS_DIR / "agrosarthi_subset",
        help="Path to inspected dataset or balanced subset containing data.yaml.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=416, help="Input image resolution for YOLO.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--device", type=str, default="cpu", help="Device ('cpu' or '0' for GPU).")
    args = parser.parse_args()

    if not args.dataset_dir.exists():
        print(f"Dataset directory not found: {args.dataset_dir}")
        print("Run scripts/prepare_dataset.py first with --api-key or --zip-path.")
        sys.exit(1)

    report = train_and_evaluate(
        dataset_root=args.dataset_dir,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )
    print("Training and evaluation complete:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

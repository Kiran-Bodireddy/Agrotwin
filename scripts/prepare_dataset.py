"""CLI utility to download or extract AGROSARTHI, audit it, and build a balanced subset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.dataset_manager import (
    create_balanced_subset,
    download_from_roboflow,
    extract_manual_zip,
    inspect_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire, inspect, and subset AGROSARTHI dataset.")
    parser.add_argument("--api-key", type=str, default=None, help="Roboflow API key (or set ROBOFLOW_API_KEY env var).")
    parser.add_argument("--zip-path", type=Path, default=None, help="Path to manually downloaded Roboflow ZIP.")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Already-extracted dataset directory to inspect.")
    parser.add_argument("--target-images", type=int, default=config.TARGET_SUBSET_IMAGES, help="Target subset image count.")
    parser.add_argument("--skip-subset", action="store_true", help="Only inspect dataset without creating subset.")
    args = parser.parse_args()

    dataset_root: Path | None = args.dataset_dir

    if args.zip_path is not None:
        ok, msg, root = extract_manual_zip(args.zip_path)
        print(msg)
        if not ok or root is None:
            sys.exit(1)
        dataset_root = root
    elif dataset_root is None:
        ok, msg, root = download_from_roboflow(api_key=args.api_key)
        print(msg)
        if not ok or root is None:
            sys.exit(1)
        dataset_root = root

    audit = inspect_dataset(dataset_root)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = config.REPORTS_DIR / "dataset_audit_report.md"
    json_path = config.REPORTS_DIR / "dataset_audit_report.json"
    md_path.write_text(audit.to_markdown(), encoding="utf-8")
    json_path.write_text(json.dumps(audit.to_dict(), indent=2), encoding="utf-8")

    print("\n" + audit.to_markdown())
    print(f"\nSaved audit report to {md_path} and {json_path}")

    if not args.skip_subset:
        subset_dir, summary = create_balanced_subset(
            dataset_root=Path(audit.dataset_root),
            target_total_images=args.target_images,
        )
        print(f"\nCreated balanced, leakage-free subset at {subset_dir}")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

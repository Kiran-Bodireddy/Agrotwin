"""Dataset acquisition, inspection, auditing, and class-balanced subsetting for AGROSARTHI."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from PIL import Image, UnidentifiedImageError

import config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
AUGMENTATION_FILENAME_HINTS = (
    "_aug",
    ".rf.",
    "_flip",
    "_rot",
    "_blur",
    "_noise",
    "_crop",
    "_bright",
)


@dataclass
class DatasetAuditReport:
    """Comprehensive audit summary generated directly from dataset files."""

    dataset_root: str
    data_yaml_path: Optional[str]
    format_type: str  # "yolo_bbox", "yolo_polygon", "yolo_mixed", "classification_folders", "unknown"
    class_names: Dict[int, str]
    num_classes: int
    splits_found: List[str]
    split_image_counts: Dict[str, int]
    split_instance_counts: Dict[str, Dict[str, int]]
    overall_class_distribution: Dict[str, int]
    missing_annotations: Dict[str, List[str]]
    orphan_annotations: Dict[str, List[str]]
    empty_annotations: Dict[str, List[str]]
    corrupted_images: Dict[str, List[str]]
    duplicate_groups: List[List[str]]
    cross_split_duplicates: List[List[str]]
    invalid_annotation_lines: List[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "# AGROSARTHI Dataset Audit Report",
            f"- **Dataset Root:** `{self.dataset_root}`",
            f"- **data.yaml:** `{self.data_yaml_path or 'Not found'}`",
            f"- **Detected Format:** `{self.format_type}`",
            f"- **Number of Classes:** {self.num_classes}",
            f"- **Splits Found:** {', '.join(self.splits_found) if self.splits_found else 'None'}",
            "",
            "## Class Mapping",
        ]
        for cid, cname in sorted(self.class_names.items()):
            lines.append(f"- `{cid}`: {cname}")

        lines.append("\n## Split Image Counts")
        for split, cnt in self.split_image_counts.items():
            lines.append(f"- **{split}:** {cnt} images")

        lines.append("\n## Overall Class Instance Distribution")
        total_inst = sum(self.overall_class_distribution.values()) or 1
        for cname, cnt in sorted(self.overall_class_distribution.items(), key=lambda x: -x[1]):
            pct = (cnt / total_inst) * 100.0
            lines.append(f"- **{cname}:** {cnt} ({pct:.2f}%)")

        lines.append("\n## Integrity Checks")
        lines.append(f"- Missing annotations: {sum(len(v) for v in self.missing_annotations.values())}")
        lines.append(f"- Orphan annotations: {sum(len(v) for v in self.orphan_annotations.values())}")
        lines.append(f"- Empty label files (background/unannotated): {sum(len(v) for v in self.empty_annotations.values())}")
        lines.append(f"- Corrupted images: {sum(len(v) for v in self.corrupted_images.values())}")
        lines.append(f"- Exact duplicate image groups: {len(self.duplicate_groups)}")
        lines.append(f"- Cross-split duplicate groups (potential leakage): {len(self.cross_split_duplicates)}")
        lines.append(f"- Malformed annotation lines: {len(self.invalid_annotation_lines)}")

        if self.warnings:
            lines.append("\n## Warnings")
            for w in self.warnings:
                lines.append(f"- {w}")

        return "\n".join(lines)


def download_from_roboflow(
    api_key: Optional[str] = None,
    dest_dir: Optional[Path] = None,
    export_format: str = "yolov8",
    workspace: str = config.ROBOFLOW_WORKSPACE,
    project: str = config.ROBOFLOW_PROJECT,
    version: int = config.ROBOFLOW_VERSION,
) -> Tuple[bool, str, Optional[Path]]:
    """Download AGROSARTHI dataset from Roboflow using an API key supplied at runtime/env."""
    resolved_key = (api_key or os.environ.get("ROBOFLOW_API_KEY", "")).strip()
    if not resolved_key:
        return (
            False,
            (
                "Roboflow authentication required: no API key provided. "
                "Please set the ROBOFLOW_API_KEY environment variable or enter your key, "
                "or manually download the YOLOv8 ZIP from "
                f"{config.ROBOFLOW_URL}/download and place/upload it into `{config.DATASETS_DIR}`."
            ),
            None,
        )

    target_dir = Path(dest_dir or (config.DATASETS_DIR / "agrosarthi_raw"))
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        from roboflow import Roboflow

        rf = Roboflow(api_key=resolved_key)
        proj = rf.workspace(workspace).project(project)
        ver = proj.version(version)
        dataset = ver.download(export_format, location=str(target_dir))
        dataset_path = Path(getattr(dataset, "location", target_dir))
        return True, f"Dataset downloaded successfully to {dataset_path}", dataset_path
    except Exception as exc:
        return (
            False,
            (
                f"Roboflow download failed ({type(exc).__name__}: {exc}). "
                "Check your API key, internet connectivity, or manually download the dataset ZIP "
                f"from {config.ROBOFLOW_URL}/download and import it using the manual ZIP option."
            ),
            None,
        )


def extract_manual_zip(zip_path: Path, dest_dir: Optional[Path] = None) -> Tuple[bool, str, Optional[Path]]:
    """Safely extract a manually downloaded dataset ZIP into datasets/."""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        return False, f"ZIP file not found: {zip_path}", None

    target_dir = Path(dest_dir or (config.DATASETS_DIR / "agrosarthi_raw"))
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Guard against ZipSlip path traversal
            target_resolved = target_dir.resolve()
            for member in zf.infolist():
                member_path = (target_dir / member.filename).resolve()
                if not str(member_path).startswith(str(target_resolved)):
                    return False, f"Unsafe path detected inside ZIP: {member.filename}", None
            zf.extractall(target_dir)

        root = find_dataset_root(target_dir)
        return True, f"Extracted ZIP successfully. Dataset root: {root}", root
    except zipfile.BadZipFile:
        return False, f"Invalid or corrupted ZIP archive: {zip_path.name}", None
    except Exception as exc:
        return False, f"Failed to extract ZIP: {exc}", None


def find_dataset_root(search_dir: Path) -> Path:
    """Locate the actual dataset root containing data.yaml or split folders."""
    search_dir = Path(search_dir)
    if (search_dir / "data.yaml").exists():
        return search_dir
    for candidate in search_dir.rglob("data.yaml"):
        return candidate.parent
    # Fallback: check for train/valid/test folders
    for sub in [search_dir] + [p for p in search_dir.iterdir() if p.is_dir()]:
        if any((sub / sp).exists() for sp in ("train", "valid", "val", "test")):
            return sub
    return search_dir


def parse_data_yaml(data_yaml_path: Path) -> Tuple[Dict[int, str], Dict[str, Any]]:
    """Parse data.yaml without assuming class count or class order."""
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    names_field = raw.get("names", {})
    class_names: Dict[int, str] = {}
    if isinstance(names_field, list):
        class_names = {idx: str(name) for idx, name in enumerate(names_field)}
    elif isinstance(names_field, dict):
        class_names = {int(k): str(v) for k, v in names_field.items()}
    return class_names, raw


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def _inspect_yolo_label_file(
    label_path: Path, num_classes: int
) -> Tuple[str, List[int], List[Dict[str, Any]]]:
    """Inspect a single YOLO .txt file: determine bbox vs polygon and validate values."""
    with open(label_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    if not lines:
        return "empty", [], []

    formats_seen = set()
    class_ids: List[int] = []
    invalid_lines: List[Dict[str, Any]] = []

    for line_no, ln in enumerate(lines, start=1):
        parts = ln.split()
        if len(parts) < 5:
            invalid_lines.append({"file": str(label_path), "line": line_no, "reason": "fewer than 5 tokens"})
            continue
        try:
            cid = int(float(parts[0]))
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            invalid_lines.append({"file": str(label_path), "line": line_no, "reason": "non-numeric token"})
            continue

        if num_classes > 0 and (cid < 0 or cid >= num_classes):
            invalid_lines.append({"file": str(label_path), "line": line_no, "reason": f"class id {cid} out of range"})

        if any(c < 0.0 or c > 1.0 for c in coords):
            invalid_lines.append({"file": str(label_path), "line": line_no, "reason": "normalized coord outside [0,1]"})

        class_ids.append(cid)
        if len(coords) == 4:
            formats_seen.add("bbox")
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            formats_seen.add("polygon")
        else:
            formats_seen.add("unknown")
            invalid_lines.append(
                {"file": str(label_path), "line": line_no, "reason": f"unexpected coord count {len(coords)}"}
            )

    if not formats_seen:
        return "empty", class_ids, invalid_lines
    if formats_seen == {"bbox"}:
        return "bbox", class_ids, invalid_lines
    if formats_seen == {"polygon"}:
        return "polygon", class_ids, invalid_lines
    return "mixed", class_ids, invalid_lines


def _resolve_split_dirs(dataset_root: Path, yaml_data: Dict[str, Any]) -> Dict[str, Tuple[Path, Optional[Path]]]:
    """Map canonical split names to (images_dir, labels_dir) by inspecting actual folders."""
    splits: Dict[str, Tuple[Path, Optional[Path]]] = {}
    for split_key in ("train", "valid", "val", "test"):
        canonical = "valid" if split_key == "val" else split_key
        # Check standard Roboflow YOLO layout: <root>/<split>/images and <root>/<split>/labels
        split_dir = dataset_root / split_key
        if split_dir.exists() and split_dir.is_dir():
            img_dir = split_dir / "images" if (split_dir / "images").exists() else split_dir
            lbl_dir = split_dir / "labels" if (split_dir / "labels").exists() else None
            splits[canonical] = (img_dir, lbl_dir)
            continue

        # Check alternate layout: <root>/images/<split> and <root>/labels/<split>
        alt_img = dataset_root / "images" / split_key
        alt_lbl = dataset_root / "labels" / split_key
        if alt_img.exists() and alt_img.is_dir():
            splits[canonical] = (alt_img, alt_lbl if alt_lbl.exists() else None)
            continue

        # Check path specified in data.yaml
        yaml_entry = yaml_data.get(split_key)
        if isinstance(yaml_entry, str):
            resolved = (dataset_root / yaml_entry).resolve()
            if resolved.exists():
                lbl_guess = resolved.parent / "labels" if resolved.name == "images" else None
                splits[canonical] = (resolved, lbl_guess if (lbl_guess and lbl_guess.exists()) else None)
    return splits


def inspect_dataset(dataset_root: Path) -> DatasetAuditReport:
    """Inspect dataset directory, parse data.yaml, verify images & labels, and build audit report."""
    dataset_root = find_dataset_root(Path(dataset_root))
    data_yaml_path = dataset_root / "data.yaml"
    warnings: List[str] = []

    if data_yaml_path.exists():
        class_names, yaml_data = parse_data_yaml(data_yaml_path)
    else:
        class_names, yaml_data = {}, {}
        warnings.append("No data.yaml found; attempting folder-based inspection.")

    splits = _resolve_split_dirs(dataset_root, yaml_data)
    if not splits:
        warnings.append("No standard train/valid/test split directories were found.")

    split_image_counts: Dict[str, int] = {}
    split_instance_counts: Dict[str, Dict[str, int]] = {}
    overall_dist: Counter = Counter()
    missing_annotations: Dict[str, List[str]] = defaultdict(list)
    orphan_annotations: Dict[str, List[str]] = defaultdict(list)
    empty_annotations: Dict[str, List[str]] = defaultdict(list)
    corrupted_images: Dict[str, List[str]] = defaultdict(list)
    invalid_lines: List[Dict[str, Any]] = []
    hash_to_files: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    observed_formats = set()

    for split_name, (img_dir, lbl_dir) in splits.items():
        # Check if classification folder structure (subdirs inside split without labels dir)
        subdirs = [d for d in img_dir.iterdir() if d.is_dir()] if img_dir.exists() else []
        if lbl_dir is None and subdirs and not any(
            p.suffix.lower() in IMAGE_EXTENSIONS for p in img_dir.iterdir() if p.is_file()
        ):
            observed_formats.add("classification_folders")
            split_inst: Counter = Counter()
            img_total = 0
            for idx, cls_dir in enumerate(sorted(subdirs)):
                if idx not in class_names and cls_dir.name not in class_names.values():
                    class_names[len(class_names)] = cls_dir.name
                cls_images = [p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
                img_total += len(cls_images)
                split_inst[cls_dir.name] += len(cls_images)
                overall_dist[cls_dir.name] += len(cls_images)
                for img_p in cls_images:
                    if not _verify_image(img_p):
                        corrupted_images[split_name].append(str(img_p))
                    else:
                        hash_to_files[_hash_file(img_p)].append((split_name, str(img_p)))
            split_image_counts[split_name] = img_total
            split_instance_counts[split_name] = dict(split_inst)
            continue

        img_files = sorted(
            [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        ) if img_dir.exists() else []
        split_image_counts[split_name] = len(img_files)
        split_inst = Counter()

        img_stems = {p.stem: p for p in img_files}
        for img_p in img_files:
            if not _verify_image(img_p):
                corrupted_images[split_name].append(str(img_p))
            else:
                hash_to_files[_hash_file(img_p)].append((split_name, str(img_p)))

            if lbl_dir is not None:
                lbl_p = lbl_dir / f"{img_p.stem}.txt"
                if not lbl_p.exists():
                    missing_annotations[split_name].append(img_p.name)
                else:
                    fmt, cids, bad = _inspect_yolo_label_file(lbl_p, len(class_names))
                    if fmt == "empty":
                        empty_annotations[split_name].append(lbl_p.name)
                    else:
                        observed_formats.add(fmt)
                    invalid_lines.extend(bad)
                    for cid in cids:
                        cname = class_names.get(cid, f"class_{cid}")
                        split_inst[cname] += 1
                        overall_dist[cname] += 1

        if lbl_dir is not None and lbl_dir.exists():
            for lbl_p in lbl_dir.glob("*.txt"):
                if lbl_p.stem not in img_stems:
                    orphan_annotations[split_name].append(lbl_p.name)

        split_instance_counts[split_name] = dict(split_inst)

    if observed_formats == {"bbox"}:
        format_type = "yolo_bbox"
    elif observed_formats == {"polygon"}:
        format_type = "yolo_polygon"
    elif observed_formats == {"classification_folders"}:
        format_type = "classification_folders"
    elif "bbox" in observed_formats or "polygon" in observed_formats:
        format_type = "yolo_mixed"
    else:
        format_type = "unknown"

    duplicate_groups = []
    cross_split_duplicates = []
    for entries in hash_to_files.values():
        if len(entries) > 1:
            duplicate_groups.append([f"{sp}:{Path(p).name}" for sp, p in entries])
            distinct_splits = {sp for sp, _ in entries}
            if len(distinct_splits) > 1:
                cross_split_duplicates.append([f"{sp}:{Path(p).name}" for sp, p in entries])

    if cross_split_duplicates:
        warnings.append(
            f"Detected {len(cross_split_duplicates)} exact duplicate image groups across different splits."
        )

    return DatasetAuditReport(
        dataset_root=str(dataset_root),
        data_yaml_path=str(data_yaml_path) if data_yaml_path.exists() else None,
        format_type=format_type,
        class_names=class_names,
        num_classes=len(class_names),
        splits_found=list(splits.keys()),
        split_image_counts=split_image_counts,
        split_instance_counts=split_instance_counts,
        overall_class_distribution=dict(overall_dist),
        missing_annotations=dict(missing_annotations),
        orphan_annotations=dict(orphan_annotations),
        empty_annotations=dict(empty_annotations),
        corrupted_images=dict(corrupted_images),
        duplicate_groups=duplicate_groups,
        cross_split_duplicates=cross_split_duplicates,
        invalid_annotation_lines=invalid_lines[:200],
        warnings=warnings,
    )


def _is_likely_augmented(filename: str) -> bool:
    """Heuristically identify augmented copies created by Roboflow pipelines.

    Note: Roboflow exports typically append `.rf.<hash>` to ALL images, even originals,
    while multiple `.rf.<hash>` sharing the same base stem indicate augmented versions
    of the same source image.
    """
    lower = filename.lower()
    return any(hint in lower for hint in ("_aug", "_flip", "_rot", "_blur", "_noise", "_crop", "_bright"))


def _base_stem(filename: str) -> str:
    """Strip Roboflow `.rf.<hash>` suffix to group augmented variants of the same original."""
    stem = Path(filename).stem
    return re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)


def create_balanced_subset(
    dataset_root: Path,
    output_dir: Optional[Path] = None,
    target_total_images: int = config.TARGET_SUBSET_IMAGES,
    seed: int = 42,
) -> Tuple[Path, Dict[str, Any]]:
    """Create a class-balanced, leakage-free subset (~target_total_images) preserving original splits.

    - Never moves or alters original annotations.
    - Deduplicates by exact SHA-256 hash and source base stem across splits.
    - Never includes multi-copy augmented variants in the test split.
    """
    import random

    rng = random.Random(seed)
    dataset_root = find_dataset_root(Path(dataset_root))
    data_yaml_path = dataset_root / "data.yaml"
    class_names, yaml_data = parse_data_yaml(data_yaml_path) if data_yaml_path.exists() else ({}, {})
    splits = _resolve_split_dirs(dataset_root, yaml_data)

    out_dir = Path(output_dir or (config.DATASETS_DIR / "agrosarthi_subset"))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # First collect original counts and allocate per-split budgets proportional to existing splits (default 70/20/10)
    total_available = sum(
        len([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
        for img_dir, _ in splits.values()
        if img_dir.exists()
    )

    # Group Roboflow stems to identify augmented siblings
    stem_counts_global: Counter = Counter()
    for img_dir, _ in splits.values():
        if img_dir.exists():
            for p in img_dir.iterdir():
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    stem_counts_global[_base_stem(p.name)] += 1

    seen_hashes = set()
    seen_stems = set()
    subset_summary: Dict[str, Any] = {"splits": {}, "total_images": 0}

    # Process test first, then valid, then train so test gets clean unique originals with zero leakage
    split_order = [s for s in ("test", "valid", "train") if s in splits]
    default_ratios = {"train": 0.7, "valid": 0.2, "test": 0.1}

    for split_name in split_order:
        img_dir, lbl_dir = splits[split_name]
        if total_available <= target_total_images:
            split_budget = 10**9
        else:
            ratio = default_ratios.get(split_name, 1.0 / max(1, len(splits)))
            split_budget = max(1, int(round(target_total_images * ratio)))

        candidates_by_class: Dict[int, List[Tuple[Path, Optional[Path]]]] = defaultdict(list)
        all_img_files = sorted(
            [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )

        for img_p in all_img_files:
            if not _verify_image(img_p):
                continue
            fhash = _hash_file(img_p)
            bstem = _base_stem(img_p.name)

            # Prevent cross-split leakage
            if fhash in seen_hashes or bstem in seen_stems:
                continue

            # Strictly exclude obvious augmented copies from test set
            if split_name == "test" and (_is_likely_augmented(img_p.name) or stem_counts_global[bstem] > 1):
                # Allow only first encounter if stem appears multiple times? Better: skip any multi-copy stem in test
                if stem_counts_global[bstem] > 1 or _is_likely_augmented(img_p.name):
                    continue

            lbl_p = (lbl_dir / f"{img_p.stem}.txt") if lbl_dir else None
            primary_class = -1
            if lbl_p and lbl_p.exists():
                _, cids, _ = _inspect_yolo_label_file(lbl_p, len(class_names))
                if cids:
                    primary_class = Counter(cids).most_common(1)[0][0]

            candidates_by_class[primary_class].append((img_p, lbl_p))

        # Round-robin balanced sampling across classes
        for cls_list in candidates_by_class.values():
            rng.shuffle(cls_list)

        selected: List[Tuple[Path, Optional[Path]]] = []
        class_keys = sorted(candidates_by_class.keys())
        idx_map = {k: 0 for k in class_keys}
        while len(selected) < split_budget:
            added_this_round = False
            for k in class_keys:
                if len(selected) >= split_budget:
                    break
                lst = candidates_by_class[k]
                while idx_map[k] < len(lst):
                    img_p, lbl_p = lst[idx_map[k]]
                    idx_map[k] += 1
                    fhash = _hash_file(img_p)
                    bstem = _base_stem(img_p.name)
                    if fhash in seen_hashes or bstem in seen_stems:
                        continue
                    seen_hashes.add(fhash)
                    seen_stems.add(bstem)
                    selected.append((img_p, lbl_p))
                    added_this_round = True
                    break
            if not added_this_round:
                break

        out_img_dir = out_dir / split_name / "images"
        out_lbl_dir = out_dir / split_name / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_p, lbl_p in selected:
            shutil.copy2(img_p, out_img_dir / img_p.name)
            if lbl_p and lbl_p.exists():
                shutil.copy2(lbl_p, out_lbl_dir / lbl_p.name)

        subset_summary["splits"][split_name] = len(selected)
        subset_summary["total_images"] += len(selected)

    # Write clean data.yaml for subset
    new_yaml = {
        "path": str(out_dir.resolve()),
        "train": "train/images" if "train" in splits else "",
        "val": "valid/images" if "valid" in splits else "",
        "test": "test/images" if "test" in splits else "",
        "nc": len(class_names),
        "names": [class_names[i] for i in sorted(class_names.keys())],
    }
    with open(out_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(new_yaml, f, sort_keys=False)

    with open(out_dir / "subset_summary.json", "w", encoding="utf-8") as f:
        json.dump(subset_summary, f, indent=2)

    return out_dir, subset_summary

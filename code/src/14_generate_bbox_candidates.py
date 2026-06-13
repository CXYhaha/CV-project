"""Generate target bounding-box candidates from existing ROI crops.

The box coordinates are in the ROI crop coordinate system. Existing crops are
the source of truth; metadata is used only to attach source frame and original
ROI coordinates for later video rendering.

Usage:
    python src/14_generate_bbox_candidates.py --config configs/video_A.yaml
    python src/14_generate_bbox_candidates.py --configs configs/video_A.yaml configs/video_B.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import imread_unicode, load_config, project_root


def norm_rel(path: Path, root: Path) -> str:
    return str(path.relative_to(root)).replace("/", "\\")


def load_metadata(root: Path, name: str) -> dict[str, dict[str, str]]:
    path = root / "outputs" / "rois" / name / "metadata.csv"
    if not path.exists():
        raise FileNotFoundError(f"metadata not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_crop: dict[str, dict[str, str]] = {}
    by_name: dict[str, dict[str, str]] = {}
    for row in rows:
        crop = row["crop"].replace("/", "\\")
        by_crop[crop] = row
        by_name[Path(crop).name] = row
    by_crop.update(by_name)
    return by_crop


def clean_mask(mask: np.ndarray) -> np.ndarray:
    kernel3 = np.ones((3, 3), np.uint8)
    kernel7 = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel3, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel7, iterations=2)
    return mask


def candidate_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    bright = (v >= 65).astype(np.uint8) * 255
    saturated = ((s >= 25) & (v >= 45)).astype(np.uint8) * 255
    yellow = ((h >= 8) & (h <= 45) & (s >= 35) & (v >= 45)).astype(np.uint8) * 255
    blue = ((h >= 85) & (h <= 140) & (s >= 35) & (v >= 35)).astype(np.uint8) * 255
    purple = ((h >= 125) & (h <= 175) & (s >= 25) & (v >= 35)).astype(np.uint8) * 255

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 140)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)

    mask = cv2.bitwise_or(bright, saturated)
    mask = cv2.bitwise_or(mask, yellow)
    mask = cv2.bitwise_or(mask, blue)
    mask = cv2.bitwise_or(mask, purple)
    mask = cv2.bitwise_or(mask, edges)
    return clean_mask(mask)


def clamp_box(x: int, y: int, w: int, h: int, width: int, height: int) -> tuple[int, int, int, int]:
    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))
    w = max(1, min(width - x, w))
    h = max(1, min(height - y, h))
    return x, y, w, h


def fallback_box(width: int, height: int) -> tuple[int, int, int, int, float, str]:
    size_w = int(width * 0.62)
    size_h = int(height * 0.62)
    x = (width - size_w) // 2
    y = (height - size_h) // 2
    return x, y, size_w, size_h, 0.0, "fallback_center"


def choose_bbox(img: np.ndarray) -> tuple[int, int, int, int, float, str]:
    height, width = img.shape[:2]
    mask = candidate_mask(img)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fallback_box(width, height)

    center_x, center_y = width / 2.0, height / 2.0
    image_area = width * height
    best: tuple[float, tuple[int, int, int, int], str] | None = None
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < image_area * 0.015 or area > image_area * 0.92:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(1, h)
        if aspect < 0.25 or aspect > 4.0:
            continue
        extent = area / max(1, w * h)
        if extent < 0.08:
            continue
        box_cx, box_cy = x + w / 2.0, y + h / 2.0
        center_dist = ((box_cx - center_x) ** 2 + (box_cy - center_y) ** 2) ** 0.5
        center_score = 1.0 - min(1.0, center_dist / ((width**2 + height**2) ** 0.5 / 2.0))
        area_score = min(1.0, area / (image_area * 0.35))
        score = 0.55 * area_score + 0.35 * center_score + 0.10 * extent
        if best is None or score > best[0]:
            best = (score, (x, y, w, h), "contour")

    if best is None:
        return fallback_box(width, height)

    score, box, method = best
    x, y, w, h = clamp_box(*box, width=width, height=height)
    pad_x = int(w * 0.08)
    pad_y = int(h * 0.08)
    x, y, w, h = clamp_box(x - pad_x, y - pad_y, w + 2 * pad_x, h + 2 * pad_y, width, height)
    return x, y, w, h, float(score), method


def iter_existing_crops(root: Path, name: str, split: str, label_dir: str) -> list[Path]:
    preferred = root / "outputs" / "rois" / name / "filtered" / split / label_dir
    fallback = root / "outputs" / "rois" / name / split / label_dir
    crop_dir = preferred if preferred.exists() else fallback
    if not crop_dir.exists():
        raise FileNotFoundError(f"ROI crop directory not found: {crop_dir}")
    return sorted(crop_dir.glob("*.jpg"))


def generate_for_config(cfg_path: str | Path, split: str, label_dir: str, limit: int | None) -> dict[str, int | str]:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()
    metadata = load_metadata(root, name)
    crop_paths = iter_existing_crops(root, name, split, label_dir)
    if limit is not None:
        crop_paths = crop_paths[:limit]

    out_dir = root / "outputs" / "bboxes"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}_bbox_candidates.csv"
    fieldnames = [
        "video",
        "frame",
        "slot",
        "crop",
        "source",
        "roi_x",
        "roi_y",
        "roi_w",
        "roi_h",
        "box_x",
        "box_y",
        "box_w",
        "box_h",
        "box_confidence",
        "box_method",
        "verified",
        "note",
    ]

    written = 0
    missing_meta = 0
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for crop_path in tqdm(crop_paths, desc=f"bbox {name}", unit="crop"):
            rel_crop = norm_rel(crop_path, root)
            meta = metadata.get(rel_crop) or metadata.get(crop_path.name)
            if meta is None:
                missing_meta += 1
                continue
            img = imread_unicode(crop_path)
            if img is None:
                continue
            x, y, w, h, conf, method = choose_bbox(img)
            writer.writerow(
                {
                    "video": name,
                    "frame": meta["frame"],
                    "slot": meta["slot"],
                    "crop": rel_crop,
                    "source": meta["source"],
                    "roi_x": meta["x"],
                    "roi_y": meta["y"],
                    "roi_w": meta["w"],
                    "roi_h": meta["h"],
                    "box_x": x,
                    "box_y": y,
                    "box_w": w,
                    "box_h": h,
                    "box_confidence": f"{conf:.6f}",
                    "box_method": method,
                    "verified": "0",
                    "note": "",
                }
            )
            written += 1

    return {"video": name, "crops": len(crop_paths), "written": written, "missing_meta": missing_meta, "output": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--configs", nargs="+")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--label-dir", default="unknown", help="subdirectory under split, e.g. unknown or OK")
    ap.add_argument("--limit", type=int, default=None, help="optional smoke-test limit")
    args = ap.parse_args()

    cfg_paths = [args.config] if args.config else args.configs
    for cfg_path in cfg_paths:
        result = generate_for_config(cfg_path, split=args.split, label_dir=args.label_dir, limit=args.limit)
        print("\n[bbox candidates]")
        for key, value in result.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()

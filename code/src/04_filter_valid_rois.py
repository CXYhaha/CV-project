"""Stage 1.4: Compute ROI quality metrics and conservatively mark invalid crops.

This stage does NOT decide OK vs NG. It only marks clearly unusable crops as
SKIP, such as very blurry, nearly empty, or extremely dark windows. This is
intentionally conservative so real NG samples are not filtered out just because
their color differs from OK.

Input:
    outputs/rois/<name>/metadata.csv

Output:
    outputs/rois/<name>/valid_rois.csv

Usage:
    python src/04_filter_valid_rois.py --config configs/video_A.yaml
    python src/04_filter_valid_rois.py --config configs/video_B.yaml

Optional:
    python src/04_filter_valid_rois.py --config configs/video_A.yaml --copy-valid
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import imread_unicode, load_config, project_root


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def edge_density(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 60, 160)
    return float(np.count_nonzero(edges) / edges.size)


def ratio(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask) / mask.size)


def color_metrics(img: np.ndarray) -> dict[str, float]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    yellow = ((h >= 10) & (h <= 42) & (s >= 45) & (v >= 70))
    blue = ((h >= 90) & (h <= 135) & (s >= 45) & (v >= 45))
    purple = ((h >= 130) & (h <= 170) & (s >= 35) & (v >= 45))
    bright = v >= 80

    return {
        "yellow_ratio": ratio(yellow),
        "blue_ratio": ratio(blue),
        "purple_ratio": ratio(purple),
        "bright_ratio": ratio(bright),
        "mean_v": float(v.mean()),
        "mean_s": float(s.mean()),
    }


def decide_valid(
    sharpness: float,
    edges: float,
    bright_ratio: float,
    blur_th: float,
    edge_th: float,
    bright_th: float,
) -> tuple[int, str]:
    reasons: list[str] = []
    if sharpness < blur_th:
        reasons.append("blur")
    if edges < edge_th:
        reasons.append("low_edge")
    if bright_ratio < bright_th:
        reasons.append("dark_or_empty")

    if reasons:
        return 0, "|".join(reasons)
    return 1, "valid"


def output_label(split: str, valid: int) -> str:
    if not valid:
        return "SKIP"
    if split == "train":
        return "OK"
    return "unknown"


def copy_valid_crop(root: Path, row: dict[str, str], out_base: Path, label: str) -> None:
    src = root / row["crop"]
    split = row["split"]
    dst = out_base / split / label / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def filter_rois(
    cfg: dict,
    blur_th: float,
    edge_th: float,
    bright_th: float,
    copy_valid: bool = False,
) -> dict[str, int | str]:
    root = project_root()
    name = cfg["name"]
    roi_dir = root / "outputs" / "rois" / name
    metadata_path = roi_dir / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata not found: {metadata_path}; run 03_crop_roi.py first")

    output_path = roi_dir / "valid_rois.csv"
    filtered_dir = roi_dir / "filtered"
    if copy_valid and filtered_dir.exists():
        shutil.rmtree(filtered_dir)

    counts = {
        "total": 0,
        "valid": 0,
        "skip": 0,
        "train_valid": 0,
        "test_valid": 0,
    }

    with metadata_path.open("r", newline="", encoding="utf-8") as f_in:
        reader = csv.DictReader(f_in)
        if reader.fieldnames is None:
            raise RuntimeError(f"empty metadata file: {metadata_path}")

        fieldnames = list(reader.fieldnames) + [
            "sharpness",
            "edge_density",
            "yellow_ratio",
            "blue_ratio",
            "purple_ratio",
            "bright_ratio",
            "mean_v",
            "mean_s",
            "valid",
            "final_label",
            "reason",
        ]

        with output_path.open("w", newline="", encoding="utf-8") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fieldnames)
            writer.writeheader()

            for row in tqdm(reader, desc=f"filter {name}", unit="crop"):
                counts["total"] += 1
                crop_path = root / row["crop"]
                img = imread_unicode(crop_path)
                if img is None:
                    metrics = {
                        "sharpness": 0.0,
                        "edge_density": 0.0,
                        "yellow_ratio": 0.0,
                        "blue_ratio": 0.0,
                        "purple_ratio": 0.0,
                        "bright_ratio": 0.0,
                        "mean_v": 0.0,
                        "mean_s": 0.0,
                    }
                    valid, reason = 0, "read_failed"
                else:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    metrics = color_metrics(img)
                    metrics["sharpness"] = laplacian_variance(gray)
                    metrics["edge_density"] = edge_density(gray)
                    valid, reason = decide_valid(
                        metrics["sharpness"],
                        metrics["edge_density"],
                        metrics["bright_ratio"],
                        blur_th,
                        edge_th,
                        bright_th,
                    )

                label = output_label(row["split"], valid)
                if valid:
                    counts["valid"] += 1
                    if row["split"] == "train":
                        counts["train_valid"] += 1
                    elif row["split"] == "test":
                        counts["test_valid"] += 1
                    if copy_valid:
                        copy_valid_crop(root, row, filtered_dir, label)
                else:
                    counts["skip"] += 1

                out_row = dict(row)
                out_row.update(
                    {
                        "sharpness": f"{metrics['sharpness']:.6f}",
                        "edge_density": f"{metrics['edge_density']:.6f}",
                        "yellow_ratio": f"{metrics['yellow_ratio']:.6f}",
                        "blue_ratio": f"{metrics['blue_ratio']:.6f}",
                        "purple_ratio": f"{metrics['purple_ratio']:.6f}",
                        "bright_ratio": f"{metrics['bright_ratio']:.6f}",
                        "mean_v": f"{metrics['mean_v']:.6f}",
                        "mean_s": f"{metrics['mean_s']:.6f}",
                        "valid": valid,
                        "final_label": label,
                        "reason": reason,
                    }
                )
                writer.writerow(out_row)

    counts["output"] = str(output_path)
    if copy_valid:
        counts["filtered_dir"] = str(filtered_dir)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to video yaml config")
    ap.add_argument(
        "--blur-th",
        type=float,
        default=20.0,
        help="skip crops with Laplacian variance below this value",
    )
    ap.add_argument(
        "--edge-th",
        type=float,
        default=0.005,
        help="skip crops with Canny edge density below this value",
    )
    ap.add_argument(
        "--bright-th",
        type=float,
        default=0.02,
        help="skip crops with bright pixel ratio below this value",
    )
    ap.add_argument(
        "--copy-valid",
        action="store_true",
        help="also copy valid crops into outputs/rois/<name>/filtered/",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    counts = filter_rois(
        cfg,
        blur_th=args.blur_th,
        edge_th=args.edge_th,
        bright_th=args.bright_th,
        copy_valid=args.copy_valid,
    )

    print("\n[valid roi stats]")
    for key, value in counts.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

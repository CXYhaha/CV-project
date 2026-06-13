"""Stage 1.3: Crop configured ROI windows into train/test samples.

Reads `rois` from a per-video YAML config and crops each extracted frame into one
sample per slot. The output keeps frame id and slot in the filename:

    outputs/rois/A/train/OK/0000000_left.jpg
    outputs/rois/A/test/unknown/0011365_middle.jpg

Training samples are labeled OK by construction because the train range should
contain only normal products. Test samples remain unknown until manual or
semi-automatic labeling.

Usage:
    python src/03_crop_roi.py --config configs/video_A.yaml
    python src/03_crop_roi.py --config configs/video_B.yaml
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
from utils.io import frames_dir, imread_unicode, imwrite_unicode, load_config, project_root


def parse_frame_idx(path: Path) -> int | None:
    try:
        return int(path.stem)
    except ValueError:
        return None


def in_range(idx: int, frame_range: list[int]) -> bool:
    return int(frame_range[0]) <= idx < int(frame_range[1])


def split_for_frame(idx: int, cfg: dict) -> str | None:
    if in_range(idx, cfg["train_frame_range"]):
        return "train"
    if in_range(idx, cfg["test_frame_range"]):
        return "test"
    return None


def crop_roi(img: np.ndarray, roi: list[int]) -> np.ndarray:
    h_img, w_img = img.shape[:2]
    x, y, w, h = [int(v) for v in roi]
    x1 = max(0, min(w_img, x))
    y1 = max(0, min(h_img, y))
    x2 = max(0, min(w_img, x + w))
    y2 = max(0, min(h_img, y + h))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid roi after clipping: {roi}")
    return img[y1:y2, x1:x2]


def prepare_output_dir(out_dir: Path, clean: bool) -> None:
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "train" / "OK").mkdir(parents=True, exist_ok=True)
    (out_dir / "test" / "unknown").mkdir(parents=True, exist_ok=True)


def crop_all(cfg: dict, clean: bool = False, max_frames: int | None = None) -> dict:
    name = cfg["name"]
    rois = cfg.get("rois")
    if not rois:
        raise ValueError("config must contain 'rois'; run 02_select_roi.py first")

    src_dir = frames_dir(name)
    if not src_dir.exists():
        raise FileNotFoundError(f"frames dir not found: {src_dir}")

    root = project_root()
    out_dir = root / "outputs" / "rois" / name
    prepare_output_dir(out_dir, clean)

    crop_size = int(cfg.get("crop_size", 256))
    frame_paths = sorted(src_dir.glob("*.jpg"))
    if max_frames is not None:
        frame_paths = frame_paths[:max_frames]

    metadata_path = out_dir / "metadata.csv"
    counts = {
        "frames_seen": 0,
        "frames_used": 0,
        "train_samples": 0,
        "test_samples": 0,
        "skipped_frames": 0,
    }

    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video",
                "split",
                "frame",
                "slot",
                "label",
                "source",
                "crop",
                "x",
                "y",
                "w",
                "h",
            ],
        )
        writer.writeheader()

        for frame_path in tqdm(frame_paths, desc=f"crop {name}", unit="frame"):
            counts["frames_seen"] += 1
            frame_idx = parse_frame_idx(frame_path)
            if frame_idx is None:
                counts["skipped_frames"] += 1
                continue

            split = split_for_frame(frame_idx, cfg)
            if split is None:
                counts["skipped_frames"] += 1
                continue

            img = imread_unicode(frame_path)
            if img is None:
                counts["skipped_frames"] += 1
                continue

            counts["frames_used"] += 1
            for slot, roi in rois.items():
                crop = crop_roi(img, roi)
                crop = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA)

                label = "OK" if split == "train" else "unknown"
                rel_dir = Path(split) / label
                out_path = out_dir / rel_dir / f"{frame_idx:07d}_{slot}.jpg"
                if not imwrite_unicode(out_path, crop):
                    raise RuntimeError(f"failed to write crop: {out_path}")

                if split == "train":
                    counts["train_samples"] += 1
                else:
                    counts["test_samples"] += 1

                x, y, w, h = [int(v) for v in roi]
                writer.writerow(
                    {
                        "video": name,
                        "split": split,
                        "frame": frame_idx,
                        "slot": slot,
                        "label": label,
                        "source": str(frame_path.relative_to(root)),
                        "crop": str(out_path.relative_to(root)),
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h,
                    }
                )

    counts["metadata"] = str(metadata_path)
    counts["output_dir"] = str(out_dir)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to video yaml config")
    ap.add_argument("--clean", action="store_true", help="remove old ROI crops first")
    ap.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="optional limit for quick smoke tests",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    counts = crop_all(cfg, clean=args.clean, max_frames=args.max_frames)

    print("\n[crop stats]")
    for key, value in counts.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

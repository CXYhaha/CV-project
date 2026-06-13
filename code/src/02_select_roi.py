"""Stage 1.2: Select per-video ROI windows for multi-object inspection.

The script opens one representative extracted frame, lets the user draw one ROI
per slot, and writes the original-image coordinates back into the YAML config:

    rois:
      left: [x, y, w, h]
      middle: [x, y, w, h]
      right: [x, y, w, h]

Usage:
    python src/02_select_roi.py --config configs/video_A.yaml
    python src/02_select_roi.py --config configs/video_A.yaml --image outputs/frames/A/0005500.jpg
    python src/02_select_roi.py --config configs/video_B.yaml --slots left middle right --padding 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import frames_dir, imread_unicode, load_config, project_root, save_config


DEFAULT_SLOTS = ["left", "middle", "right"]


def parse_frame_idx(path: Path) -> int | None:
    try:
        return int(path.stem)
    except ValueError:
        return None


def choose_default_image(cfg: dict) -> Path:
    name = cfg["name"]
    root = project_root()
    normal_dir = frames_dir(name)
    preview_dir = normal_dir.parent / f"{name}_preview"

    candidates: list[Path] = []
    if normal_dir.exists():
        candidates = sorted(normal_dir.glob("*.jpg"))
    if not candidates and preview_dir.exists():
        candidates = sorted(preview_dir.glob("*.jpg"))
    if not candidates:
        raise FileNotFoundError(
            f"no extracted frames found for video {name}; run 01_extract_frames.py first"
        )

    # Prefer a normal training frame. ROI selection only needs product position,
    # and using an OK frame avoids tuning the window around a defective example.
    train_range = cfg.get("train_frame_range")
    if train_range:
        target = (int(train_range[0]) + int(train_range[1])) // 2
        indexed = [(parse_frame_idx(p), p) for p in candidates]
        indexed = [(idx, p) for idx, p in indexed if idx is not None]
        if indexed:
            return min(indexed, key=lambda item: abs(item[0] - target))[1]

    return candidates[len(candidates) // 2]


def resolve_image_path(path_text: str | None, cfg: dict) -> Path:
    if path_text is None:
        return choose_default_image(cfg)

    path = Path(path_text)
    if not path.is_absolute():
        path = project_root() / path
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    return path


def scale_for_display(img: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    if max_width <= 0 or img.shape[1] <= max_width:
        return img.copy(), 1.0
    scale = max_width / float(img.shape[1])
    height = max(1, int(round(img.shape[0] * scale)))
    resized = cv2.resize(img, (max_width, height), interpolation=cv2.INTER_AREA)
    return resized, scale


def draw_existing_rois(
    img: np.ndarray,
    rois: dict[str, list[int]],
    scale: float,
) -> np.ndarray:
    canvas = img.copy()
    for slot, roi in rois.items():
        x, y, w, h = [int(round(v * scale)) for v in roi]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(
            canvas,
            slot,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def clamp_roi(roi: Iterable[int], width: int, height: int, padding: int) -> list[int]:
    x, y, w, h = [int(v) for v in roi]
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)
    return [x1, y1, max(0, x2 - x1), max(0, y2 - y1)]


def select_slot_roi(
    img: np.ndarray,
    slot: str,
    selected: dict[str, list[int]],
    max_width: int,
    padding: int,
) -> list[int]:
    display_img, scale = scale_for_display(img, max_width)
    display_img = draw_existing_rois(display_img, selected, scale)

    title = f"Select ROI: {slot}  (ENTER/SPACE confirm, C cancel)"
    disp_roi = cv2.selectROI(title, display_img, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)

    dx, dy, dw, dh = [int(round(v)) for v in disp_roi]
    if dw <= 0 or dh <= 0:
        raise RuntimeError(f"empty ROI selected for slot '{slot}'")

    inv_scale = 1.0 / scale
    original_roi = [
        int(round(dx * inv_scale)),
        int(round(dy * inv_scale)),
        int(round(dw * inv_scale)),
        int(round(dh * inv_scale)),
    ]
    return clamp_roi(original_roi, img.shape[1], img.shape[0], padding)


def print_rois(rois: dict[str, list[int]]) -> None:
    print("\n[selected rois]")
    for slot, roi in rois.items():
        print(f"  {slot}: {roi}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to video yaml config")
    ap.add_argument(
        "--image",
        default=None,
        help="optional representative frame path; defaults to a frame near train-range midpoint",
    )
    ap.add_argument(
        "--slots",
        nargs="+",
        default=DEFAULT_SLOTS,
        help="ROI slot names to select, default: left middle right",
    )
    ap.add_argument(
        "--padding",
        type=int,
        default=20,
        help="pixels to expand each selected ROI on all sides, default: 20",
    )
    ap.add_argument(
        "--display-width",
        type=int,
        default=1280,
        help="max window image width for selection; saved coordinates stay original-scale",
    )
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    image_path = resolve_image_path(args.image, cfg)

    img = imread_unicode(image_path)
    if img is None:
        raise RuntimeError(f"failed to read image: {image_path}")

    existing = cfg.get("rois")
    if existing:
        print("[existing rois]")
        for slot, roi in existing.items():
            print(f"  {slot}: {roi}")
        print("Existing rois will be replaced after this selection.\n")

    print(f"[image] {image_path}")
    print(f"[size ] {img.shape[1]}x{img.shape[0]}")
    print(f"[slots] {', '.join(args.slots)}")
    print(f"[hint ] draw a loose window around each expected product position")
    print(f"[hint ] padding={args.padding}px will be added to tolerate video jitter\n")

    rois: dict[str, list[int]] = {}
    for slot in args.slots:
        roi = select_slot_roi(img, slot, rois, args.display_width, args.padding)
        rois[slot] = roi
        print(f"[{slot}] {roi}")

    print_rois(rois)
    cfg["rois"] = rois
    cfg["roi"] = None
    save_config(cfg, cfg_path)
    print(f"\n[written] {cfg_path}")


if __name__ == "__main__":
    main()

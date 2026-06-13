"""Render a short side-by-side demo video with target boxes and predictions.

The left half shows the original frame. The right half shows the same frame with
target bounding boxes mapped from ROI crop coordinates back to original video
coordinates.

Usage:
    python src/15_make_demo_video.py --config configs/video_A.yaml --start-frame 11365 --seconds 15
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import imwrite_unicode, load_config, project_root


COLORS = {
    "OK": (50, 210, 80),
    "NG": (40, 40, 230),
    "SKIP": (150, 150, 150),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row: dict[str, str]) -> tuple[int, str]:
    return int(row["frame"]), row["slot"]


def find_prediction_path(root: Path, name: str, preferred: str | None) -> Path:
    if preferred:
        path = Path(preferred)
        return path if path.is_absolute() else root / path
    candidates = [
        root / "outputs" / "scores" / f"{name}_demo_visual_predictions.csv",
        root / "outputs" / "scores" / f"{name}_best_predictions.csv",
        root / "outputs" / "scores" / f"{name}_final_fusion_predictions.csv",
        root / "outputs" / "scores" / f"{name}_patchcore_slot_threshold_predictions.csv",
        root / "outputs" / "scores" / f"{name}_patchcore_predictions.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"no prediction CSV found for {name}")


def load_predictions(path: Path) -> dict[tuple[int, str], dict[str, str]]:
    rows = read_csv(path)
    return {key(row): row for row in rows if row.get("frame") and row.get("slot")}


def load_bboxes(root: Path, name: str, path_arg: str | None) -> dict[tuple[int, str], dict[str, str]]:
    path = Path(path_arg) if path_arg else root / "outputs" / "bboxes" / f"{name}_bbox_candidates.csv"
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        raise FileNotFoundError(f"bbox CSV not found: {path}; run 14_generate_bbox_candidates.py first")
    rows = read_csv(path)
    return {key(row): row for row in rows if row.get("frame") and row.get("slot")}


def smooth_bboxes(
    bboxes: dict[tuple[int, str], dict[str, str]],
    window: int,
) -> dict[tuple[int, str], dict[str, str]]:
    if window <= 1:
        return bboxes
    radius = window // 2
    grouped: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for (frame_idx, slot), row in bboxes.items():
        grouped.setdefault(slot, []).append((frame_idx, row))
    out: dict[tuple[int, str], dict[str, str]] = {}
    for slot, rows in grouped.items():
        rows.sort(key=lambda item: item[0])
        for i, (frame_idx, row) in enumerate(rows):
            lo = max(0, i - radius)
            hi = min(len(rows), i + radius + 1)
            neighbors = [item[1] for item in rows[lo:hi]]
            new_row = dict(row)
            for field in ["box_x", "box_y", "box_w", "box_h"]:
                values = sorted(float(item[field]) for item in neighbors)
                new_row[field] = f"{values[len(values) // 2]:.3f}"
            out[(frame_idx, slot)] = new_row
    return out


def map_box(row: dict[str, str]) -> tuple[int, int, int, int]:
    roi_x, roi_y = float(row["roi_x"]), float(row["roi_y"])
    roi_w, roi_h = float(row["roi_w"]), float(row["roi_h"])
    box_x, box_y = float(row["box_x"]), float(row["box_y"])
    box_w, box_h = float(row["box_w"]), float(row["box_h"])
    crop_size = 256.0
    x = int(round(roi_x + box_x / crop_size * roi_w))
    y = int(round(roi_y + box_y / crop_size * roi_h))
    w = int(round(box_w / crop_size * roi_w))
    h = int(round(box_h / crop_size * roi_h))
    return x, y, w, h


def draw_label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.75
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    y0 = max(0, y - th - baseline - 8)
    x0 = max(0, min(img.shape[1] - tw - 8, x))
    cv2.rectangle(img, (x0, y0), (x0 + tw + 8, y0 + th + baseline + 8), (20, 20, 20), -1)
    cv2.putText(img, text, (x0 + 4, y0 + th + 3), font, scale, color, thickness, cv2.LINE_AA)


def score_from_prediction(row: dict[str, str]) -> str:
    for field in ["fusion_score", "score"]:
        if field in row and row[field] != "":
            try:
                return f"{float(row[field]):.3f}"
            except ValueError:
                return row[field]
    return ""


def pred_from_prediction(row: dict[str, str]) -> str:
    for field in ["fusion_pred", "slot_pred", "pred"]:
        value = row.get(field, "").strip().upper()
        if value in {"OK", "NG", "SKIP"}:
            return value
    return "OK"


def nearest_row(
    rows_by_slot: dict[str, list[tuple[int, dict[str, str]]]],
    frame_idx: int,
    slot: str,
    tolerance: int,
) -> tuple[int, dict[str, str]] | None:
    rows = rows_by_slot.get(slot, [])
    if not rows:
        return None
    best = min(rows, key=lambda item: abs(item[0] - frame_idx))
    if abs(best[0] - frame_idx) > tolerance:
        return None
    return best


def group_by_slot(rows: dict[tuple[int, str], dict[str, str]]) -> dict[str, list[tuple[int, dict[str, str]]]]:
    grouped: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for (frame_idx, slot), row in rows.items():
        grouped.setdefault(slot, []).append((frame_idx, row))
    for slot_rows in grouped.values():
        slot_rows.sort(key=lambda item: item[0])
    return grouped


def draw_boxes(
    frame: np.ndarray,
    frame_idx: int,
    bbox_by_slot: dict[str, list[tuple[int, dict[str, str]]]],
    pred_by_slot: dict[str, list[tuple[int, dict[str, str]]]],
    tolerance: int,
    hide_skip: bool,
) -> np.ndarray:
    canvas = frame.copy()
    for slot in sorted(bbox_by_slot):
        nearest_bbox = nearest_row(bbox_by_slot, frame_idx, slot, tolerance)
        if nearest_bbox is None:
            continue
        matched_frame, bbox_row = nearest_bbox
        nearest_pred = nearest_row(pred_by_slot, matched_frame, slot, tolerance)
        pred_row = nearest_pred[1] if nearest_pred is not None else {}
        pred = pred_from_prediction(pred_row) if pred_row else "OK"
        if hide_skip and pred == "SKIP":
            continue
        color = COLORS.get(pred, COLORS["OK"])
        x, y, w, h = map_box(bbox_row)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3)
        score = score_from_prediction(pred_row) if pred_row else ""
        label = f"{slot} {pred}" + (f" {score}" if score else "")
        draw_label(canvas, label, x, y, color)
    return canvas


def render_demo(
    cfg_path: str | Path,
    start_frame: int | None,
    seconds: float,
    prediction_csv: str | None,
    bbox_csv: str | None,
    out_path_arg: str | None,
    smooth_window: int,
    hide_skip: bool,
) -> Path:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()
    video_path = root / cfg["video_path"]
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")

    pred_path = find_prediction_path(root, name, prediction_csv)
    preds = load_predictions(pred_path)
    bboxes = smooth_bboxes(load_bboxes(root, name, bbox_csv), smooth_window)
    if not bboxes:
        raise RuntimeError("bbox CSV has no usable rows")

    if start_frame is None:
        ng_frames = sorted(int(row["frame"]) for row in preds.values() if pred_from_prediction(row) == "NG")
        start_frame = ng_frames[0] if ng_frames else min(frame for frame, _slot in bboxes)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(round(seconds * fps))
    tolerance = max(1, int(cfg.get("sample_stride", 5)))
    bbox_by_slot = group_by_slot(bboxes)
    pred_by_slot = group_by_slot(preds)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"failed to read start frame {start_frame}")
    height, width = frame.shape[:2]
    out_dir = root / "outputs" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(out_path_arg) if out_path_arg else out_dir / f"{name}_demo_bboxes.mp4"
    if not out_path.is_absolute():
        out_path = root / out_path
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width * 2, height))
    if not writer.isOpened():
        raise RuntimeError(f"failed to create video writer: {out_path}")

    current_idx = int(start_frame)
    written = 0
    while ok and written < frame_count:
        annotated = draw_boxes(frame, current_idx, bbox_by_slot, pred_by_slot, tolerance, hide_skip)
        cv2.putText(frame, "Original", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(annotated, "Detection", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
        combined = np.hstack([frame, annotated])
        writer.write(combined)
        written += 1
        current_idx += 1
        ok, frame = cap.read()

    writer.release()
    cap.release()
    if written == 0:
        raise RuntimeError("no frames were written")

    # Save a preview still next to the video for quick inspection.
    preview_path = out_path.with_suffix(".jpg")
    cap = cv2.VideoCapture(str(out_path))
    ok, preview = cap.read()
    cap.release()
    if ok:
        imwrite_unicode(preview_path, preview)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--start-frame", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--predictions", default=None)
    ap.add_argument("--bboxes", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--smooth-window", type=int, default=5, help="median smoothing window over sampled ROI boxes")
    ap.add_argument("--show-skip", action="store_true", help="draw SKIP boxes instead of hiding them")
    args = ap.parse_args()

    out_path = render_demo(
        args.config,
        start_frame=args.start_frame,
        seconds=args.seconds,
        prediction_csv=args.predictions,
        bbox_csv=args.bboxes,
        out_path_arg=args.output,
        smooth_window=args.smooth_window,
        hide_skip=not args.show_skip,
    )
    print(f"[demo video] {out_path}")


if __name__ == "__main__":
    main()

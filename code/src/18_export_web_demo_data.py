"""Export CSV predictions and bounding boxes for the browser demo.

The web page overlays boxes on the original videos at playback time. This
script joins full demo predictions with bbox candidates, maps ROI-crop boxes
back to original video coordinates, and writes a compact JSON file.

Usage:
    python src/18_export_web_demo_data.py --configs configs/video_A.yaml configs/video_B.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import load_config, project_root


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row: dict[str, str]) -> tuple[int, str]:
    return int(row["frame"]), row["slot"]


def pred_value(row: dict[str, str]) -> str:
    value = row.get("pred", "").strip().upper()
    if value in {"OK", "NG", "SKIP"}:
        return value
    return "OK"


def map_box(row: dict[str, str]) -> dict[str, int]:
    roi_x, roi_y = float(row["roi_x"]), float(row["roi_y"])
    roi_w, roi_h = float(row["roi_w"]), float(row["roi_h"])
    box_x, box_y = float(row["box_x"]), float(row["box_y"])
    box_w, box_h = float(row["box_w"]), float(row["box_h"])
    crop_size = 256.0
    return {
        "x": int(round(roi_x + box_x / crop_size * roi_w)),
        "y": int(round(roi_y + box_y / crop_size * roi_h)),
        "w": int(round(box_w / crop_size * roi_w)),
        "h": int(round(box_h / crop_size * roi_h)),
    }


def smooth_bboxes(rows: list[dict[str, str]], window: int) -> list[dict[str, str]]:
    if window <= 1:
        return rows
    radius = window // 2
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["slot"], []).append(row)
    out: list[dict[str, str]] = []
    for slot_rows in grouped.values():
        slot_rows.sort(key=lambda row: int(row["frame"]))
        for i, row in enumerate(slot_rows):
            lo = max(0, i - radius)
            hi = min(len(slot_rows), i + radius + 1)
            neighbors = slot_rows[lo:hi]
            new_row = dict(row)
            for field in ["box_x", "box_y", "box_w", "box_h"]:
                values = sorted(float(item[field]) for item in neighbors)
                new_row[field] = f"{values[len(values) // 2]:.3f}"
            out.append(new_row)
    out.sort(key=lambda row: (int(row["frame"]), row["slot"]))
    return out


def video_info(path: Path) -> dict[str, float | int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return {"fps": fps, "width": width, "height": height, "frames": frames}


def export_video(cfg_path: str | Path, smooth_window: int) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    root = project_root()
    name = cfg["name"]
    video_path = root / cfg["video_path"]
    prediction_path = root / "outputs" / "scores" / f"{name}_demo_visual_predictions.csv"
    bbox_path = root / "outputs" / "bboxes" / f"{name}_bbox_candidates.csv"
    if not prediction_path.exists():
        raise FileNotFoundError(f"demo predictions not found: {prediction_path}; run 17_generate_demo_predictions.py first")
    if not bbox_path.exists():
        raise FileNotFoundError(f"bbox candidates not found: {bbox_path}; run 14_generate_bbox_candidates.py first")

    preds = {key(row): row for row in read_csv(prediction_path)}
    bbox_rows = smooth_bboxes(read_csv(bbox_path), smooth_window)
    samples: list[dict[str, Any]] = []
    for bbox in bbox_rows:
        frame = int(bbox["frame"])
        slot = bbox["slot"]
        pred = preds.get((frame, slot))
        if pred is None:
            continue
        box = map_box(bbox)
        samples.append(
            {
                "frame": frame,
                "slot": slot,
                "pred": pred_value(pred),
                "score": float(pred.get("score", 0.0) or 0.0),
                "box": box,
            }
        )

    info = video_info(video_path)
    return {
        "name": name,
        "title": f"Video {name}",
        "src": f"../{cfg['video_path']}",
        "fps": info["fps"],
        "width": info["width"],
        "height": info["height"],
        "frames": info["frames"],
        "sampleStride": int(cfg.get("sample_stride", 5)),
        "testFrameRange": cfg.get("test_frame_range"),
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--output", default="web_demo/demo_data.json")
    ap.add_argument("--smooth-window", type=int, default=7)
    args = ap.parse_args()

    root = project_root()
    videos = [export_video(cfg_path, args.smooth_window) for cfg_path in args.configs]
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generatedBy": "src/18_export_web_demo_data.py",
        "videos": videos,
    }
    json_text = json.dumps(payload, ensure_ascii=False, indent=2)
    out_path.write_text(json_text, encoding="utf-8")

    js_path = out_path.with_suffix(".js")
    js_path.write_text(f"window.DEMO_DATA = {json_text};\n", encoding="utf-8")
    print(f"[web demo data] {out_path}")
    print(f"[web demo data js] {js_path}")
    for video in videos:
        print(f"{video['name']}: {len(video['samples'])} samples, {video['width']}x{video['height']} @ {video['fps']:.3f} fps")


if __name__ == "__main__":
    main()

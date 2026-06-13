"""Stage 1.1: Extract frames from the source video with blur & motion filtering.

Reads a per-video YAML config (see configs/video_A.yaml) and writes kept frames to
outputs/frames/<name>/<original_frame_idx>.jpg. The original frame index is encoded
in the filename so that train/test range filters in later stages work correctly.

Two modes:

  1. Preview mode (`--preview`): ignore train/test ranges, sample the WHOLE video at a
     large stride (default: 1 frame per ~10s) into outputs/frames/<name>_preview/.
     Use this once per video to eyeball where the OK->NG boundary is, then fill
     `train_frame_range` and `test_frame_range` in the yaml.

  2. Normal mode (default): only extract frames inside `train_frame_range` and
     `test_frame_range`. Frames outside both ranges are skipped without decoding
     (cap.grab only), which is much faster than decoding the whole video.

Usage:
    python src/01_extract_frames.py --config configs/video_A.yaml --preview
    python src/01_extract_frames.py --config configs/video_A.yaml
    python src/01_extract_frames.py --config configs/video_A.yaml --max-frames 500
    python src/01_extract_frames.py --config configs/video_A.yaml --scan-only

Filtering logic (applies in both modes):
  - Drop frames whose Laplacian variance < `laplacian_thresh` (motion blur).
  - Drop frames whose mean |gray - prev_candidate_gray| > `motion_thresh` — i.e.
    the item is currently moving compared to the immediately preceding sample.
    This keeps stationary frames, per the assignment's "only process static items".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import frame_filename, frames_dir, imwrite_unicode, load_config, project_root


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def mean_abs_diff(gray: np.ndarray, prev: np.ndarray | None) -> float:
    if prev is None:
        return 0.0
    return float(np.abs(gray.astype(np.int16) - prev.astype(np.int16)).mean())


def in_any_range(idx: int, ranges: list[tuple[int, int]]) -> bool:
    return any(lo <= idx < hi for lo, hi in ranges)


def extract(
    cfg: dict,
    preview: bool = False,
    preview_stride: int | None = None,
    max_frames: int | None = None,
    scan_only: bool = False,
) -> dict:
    root = project_root()
    video_path = root / cfg["video_path"]
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")

    name = cfg["name"]
    blur_th = float(cfg["laplacian_thresh"])
    motion_th = float(cfg["motion_thresh"])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if preview:
        stride = preview_stride or max(1, int(round(fps * 10)))
        ranges = [(0, total)]
        out_dir = frames_dir(name).parent / f"{name}_preview"
        stats_suffix = "preview"
    else:
        stride = int(cfg["sample_stride"])
        tr = cfg.get("train_frame_range")
        te = cfg.get("test_frame_range")
        if not tr or not te:
            raise ValueError(
                "normal mode requires train_frame_range and test_frame_range in config; "
                "run with --preview first to decide them"
            )
        ranges = [(int(tr[0]), int(tr[1])), (int(te[0]), int(te[1]))]
        out_dir = frames_dir(name)
        stats_suffix = "extract"

    if not scan_only:
        out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[video] {video_path.name}  frames={total}  fps={fps:.2f}  size={w}x{h}")
    print(f"[mode ] {'preview' if preview else 'normal'}  stride={stride}  ranges={ranges}")
    print(f"[params] blur_th={blur_th}  motion_th={motion_th}")
    print(f"[output] {out_dir}  scan_only={scan_only}")

    laplacian_vals: list[float] = []
    motion_vals: list[float] = []
    kept = 0
    dropped_blur = 0
    dropped_motion = 0
    prev_candidate_gray: np.ndarray | None = None

    t0 = time.time()
    pbar = tqdm(total=total, desc="scan", unit="f")

    end_frame = min(total, max(hi for _, hi in ranges))

    frame_idx = -1
    while True:
        frame_idx += 1
        if frame_idx >= end_frame:
            break

        is_candidate = in_any_range(frame_idx, ranges) and (frame_idx % stride == 0)
        if not is_candidate:
            ok = cap.grab()
            if not ok:
                break
            pbar.update(1)
            continue

        ok, frame = cap.read()
        if not ok:
            break
        pbar.update(1)

        if max_frames is not None and kept >= max_frames:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lv = laplacian_variance(gray)
        laplacian_vals.append(lv)

        mv = mean_abs_diff(gray, prev_candidate_gray)
        motion_vals.append(mv)
        prev_candidate_gray = gray

        if lv < blur_th:
            dropped_blur += 1
            continue

        # Motion filter only makes sense when consecutive candidates are close in
        # time (normal mode, stride ~5). In preview mode candidates are seconds
        # apart, so mv reflects scene changes rather than item movement.
        if not preview and mv > motion_th:
            dropped_motion += 1
            continue

        if not scan_only:
            out_path = out_dir / frame_filename(frame_idx)
            if not imwrite_unicode(out_path, frame):
                raise RuntimeError(f"failed to write {out_path}")
        kept += 1

    pbar.close()
    cap.release()
    elapsed = time.time() - t0

    stats = {
        "video": video_path.name,
        "mode": "preview" if preview else "normal",
        "total_frames": total,
        "ranges": ranges,
        "stride": stride,
        "blur_th": blur_th,
        "motion_th": motion_th,
        "candidates": len(laplacian_vals),
        "kept": kept,
        "dropped_blur": dropped_blur,
        "dropped_motion": dropped_motion,
        "elapsed_sec": round(elapsed, 1),
        "laplacian": _summary(laplacian_vals),
        "motion": _summary(motion_vals),
    }
    print("\n[stats]")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    if not scan_only:
        stats_path = out_dir.parent / f"{name}_{stats_suffix}_stats.json"
        with stats_path.open("w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(f"[saved] stats -> {stats_path}")
    return stats


def _summary(xs: list[float]) -> dict:
    if not xs:
        return {}
    arr = np.asarray(xs)
    return {
        "n": int(arr.size),
        "min": float(arr.min()),
        "p05": float(np.percentile(arr, 5)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="path to configs/video_X.yaml")
    ap.add_argument("--preview", action="store_true",
                    help="scan whole video at large stride; outputs to <name>_preview/")
    ap.add_argument("--preview-stride", type=int, default=None,
                    help="override preview stride (default: ~fps*10, i.e. 1 frame per 10s)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="stop after keeping N frames (for quick smoke tests)")
    ap.add_argument("--scan-only", action="store_true",
                    help="compute stats without writing any image file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    extract(
        cfg,
        preview=args.preview,
        preview_stride=args.preview_stride,
        max_frames=args.max_frames,
        scan_only=args.scan_only,
    )


if __name__ == "__main__":
    main()

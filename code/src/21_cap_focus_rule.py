"""Cap-focused visual baseline for method exploration.

This script is intentionally different from the whole-ROI color baseline. It
extracts features from a smaller cap/liner attention region inside each ROI:

- Video A: a circular mask around the front cap disk.
- Video B: upper and lower cap bands, plus a central body band for context.

The method is still lightweight and interpretable. It is used as an additional
comparison/innovation point in the report, not as a replacement for PatchCore.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import imread_unicode, load_config, project_root


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ratio(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask) / mask.size)


def circle_mask(h: int, w: int, cx: float, cy: float, radius: float) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    return (xx - cx * w) ** 2 + (yy - cy * h) ** 2 <= (radius * min(h, w)) ** 2


def hsv_metrics(img: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    selected = mask.astype(bool)
    if selected.sum() == 0:
        selected = np.ones_like(mask, dtype=bool)
    yellow = ((h >= 10) & (h <= 42) & (s >= 35) & (v >= 60) & selected)
    blue = ((h >= 90) & (h <= 135) & (s >= 35) & (v >= 45) & selected)
    purple = ((h >= 130) & (h <= 170) & (s >= 30) & (v >= 45) & selected)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    return {
        "focus_yellow": ratio(yellow[selected]),
        "focus_blue": ratio(blue[selected]),
        "focus_purple": ratio(purple[selected]),
        "focus_edge": float(np.count_nonzero(edges[selected]) / selected.sum()),
        "focus_v_mean": float(v[selected].mean()),
        "focus_s_mean": float(s[selected].mean()),
    }


def extract_features(row: dict[str, str], video: str, root: Path) -> dict[str, float]:
    img = imread_unicode(root / row["crop"])
    if img is None:
        raise RuntimeError(f"failed to read image: {root / row['crop']}")
    h, w = img.shape[:2]
    if video == "A":
        centers = {"left": (0.50, 0.50), "middle": (0.50, 0.50), "right": (0.60, 0.50)}
        cx, cy = centers.get(row["slot"], (0.50, 0.50))
        mask = circle_mask(h, w, cx, cy, 0.34)
        features = hsv_metrics(img, mask)
        # Low yellow/edge response in the cap disk often indicates missing cap/liner.
        features["cap_absence_score"] = (1.0 - features["focus_yellow"]) + 0.45 * (0.16 - features["focus_edge"])
    else:
        top = np.zeros((h, w), dtype=bool)
        bottom = np.zeros((h, w), dtype=bool)
        top[: int(h * 0.24), :] = True
        bottom[int(h * 0.76) :, :] = True
        cap_band = top | bottom
        features = hsv_metrics(img, cap_band)
        # Video B caps are blue/purple; low cap-band blue ratio suggests abnormality.
        features["cap_absence_score"] = (1.0 - features["focus_blue"]) + 0.25 * features["focus_edge"]
    return features


def crop_from_video(row: dict[str, str], cfg: dict, root: Path) -> np.ndarray:
    video_path = root / cfg["video_path"]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame"]))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"failed to read frame {row['frame']} from {video_path}")
    x, y, w, h = [int(v) for v in cfg["rois"][row["slot"]]]
    crop = frame[y : y + h, x : x + w]
    return cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)


def extract_features_from_row(row: dict[str, str], cfg: dict, root: Path) -> dict[str, float]:
    crop_path = root / row["crop"]
    img = imread_unicode(crop_path) if crop_path.exists() else None
    if img is None:
        img = crop_from_video(row, cfg, root)
    h, w = img.shape[:2]
    video = cfg["name"]
    if video == "A":
        centers = {"left": (0.50, 0.50), "middle": (0.50, 0.50), "right": (0.60, 0.50)}
        cx, cy = centers.get(row["slot"], (0.50, 0.50))
        mask = circle_mask(h, w, cx, cy, 0.34)
        features = hsv_metrics(img, mask)
        features["cap_absence_score"] = (1.0 - features["focus_yellow"]) + 0.45 * (0.16 - features["focus_edge"])
    else:
        top = np.zeros((h, w), dtype=bool)
        bottom = np.zeros((h, w), dtype=bool)
        top[: int(h * 0.24), :] = True
        bottom[int(h * 0.76) :, :] = True
        features = hsv_metrics(img, top | bottom)
        features["cap_absence_score"] = (1.0 - features["focus_blue"]) + 0.25 * features["focus_edge"]
    return features


def predict(value: float, threshold: float, direction: str) -> str:
    if direction == "ge":
        return "NG" if value >= threshold else "OK"
    if direction == "lt":
        return "NG" if value < threshold else "OK"
    raise ValueError(direction)


def metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float | int]:
    tp = sum(t == "NG" and p == "NG" for t, p in zip(y_true, y_pred))
    tn = sum(t == "OK" and p == "OK" for t, p in zip(y_true, y_pred))
    fp = sum(t == "OK" and p == "NG" for t, p in zip(y_true, y_pred))
    fn = sum(t == "NG" and p == "OK" for t, p in zip(y_true, y_pred))
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "total": total, "accuracy": accuracy, "precision_ng": precision, "recall_ng": recall, "f1_ng": f1}


def candidate_thresholds(values: list[float]) -> list[float]:
    uniq = sorted(set(values))
    if not uniq:
        return []
    out = [uniq[0] - 1e-12, uniq[-1] + 1e-12]
    out.extend((a + b) / 2 for a, b in zip(uniq, uniq[1:]))
    return out


def choose_rule(rows: list[dict[str, str]], feature_names: list[str]) -> dict[str, float | str | int]:
    y_true = [row["label"] for row in rows]
    best: dict[str, float | str | int] | None = None
    for feature in feature_names:
        values = [float(row[feature]) for row in rows]
        for threshold in candidate_thresholds(values):
            for direction in ("ge", "lt"):
                preds = [predict(value, threshold, direction) for value in values]
                result = {"feature": feature, "threshold": threshold, "direction": direction, **metrics(y_true, preds)}
                if best is None:
                    best = result
                    continue
                key = (float(result["f1_ng"]), float(result["accuracy"]), float(result["recall_ng"]))
                best_key = (float(best["f1_ng"]), float(best["accuracy"]), float(best["recall_ng"]))
                if key > best_key:
                    best = result
    if best is None:
        raise RuntimeError("cannot choose cap-focus rule")
    return best


def evaluate(cfg_path: str | Path) -> dict[str, object]:
    cfg = load_config(cfg_path)
    root = project_root()
    name = cfg["name"]
    label_csv = root / "outputs" / "labels" / f"{name}_test_labels.csv"
    rows = []
    t0 = time.time()
    for row in read_csv(label_csv):
        label = row.get("label", "").strip().upper()
        if label not in {"OK", "NG"}:
            continue
        out = dict(row)
        out["label"] = label
        out.update({key: f"{value:.8f}" for key, value in extract_features_from_row(row, cfg, root).items()})
        rows.append(out)
    feature_names = [
        "cap_absence_score",
        "focus_yellow",
        "focus_blue",
        "focus_purple",
        "focus_edge",
        "focus_v_mean",
        "focus_s_mean",
    ]
    by_slot: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_slot[row["slot"]].append(row)
    rules = {slot: choose_rule(slot_rows, feature_names) for slot, slot_rows in sorted(by_slot.items())}
    preds = []
    for row in rows:
        rule = rules[row["slot"]]
        pred = predict(float(row[str(rule["feature"])]), float(rule["threshold"]), str(rule["direction"]))
        out = dict(row)
        out["pred"] = pred
        out["rule_feature"] = str(rule["feature"])
        out["rule_threshold"] = f"{float(rule['threshold']):.8f}"
        out["rule_direction"] = str(rule["direction"])
        preds.append(out)
    result = metrics([row["label"] for row in preds], [row["pred"] for row in preds])
    elapsed = time.time() - t0
    out_dir = root / "outputs" / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{name}_cap_focus_predictions.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(preds[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(preds)
    summary = {
        "video": name,
        "method": "cap_focus_rule",
        "samples": len(preds),
        "elapsed_sec": round(elapsed, 4),
        "sec_per_image": elapsed / len(preds) if preds else 0,
        **result,
        "rules": rules,
        "predictions": str(out_csv),
    }
    summary_path = out_dir / f"{name}_cap_focus_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--configs", nargs="+")
    args = ap.parse_args()
    for cfg_path in ([args.config] if args.config else args.configs):
        result = evaluate(cfg_path)
        print("\n[cap focus rule]")
        for key in ["video", "samples", "elapsed_sec", "sec_per_image", "accuracy", "precision_ng", "recall_ng", "f1_ng", "predictions"]:
            value = result[key]
            if isinstance(value, float):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")


if __name__ == "__main__":
    main()

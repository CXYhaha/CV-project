"""Generate full test-ROI predictions for demo rendering.

Model evaluation CSVs in this project are based on the manually labeled subset,
so they do not cover every ROI crop in the test video. Demo rendering needs one
prediction per displayed crop. This script learns simple per-slot visual rules
from the existing labeled subset, then applies them to every currently valid
test ROI in `valid_rois.csv`.

The generated predictions are intended for video visualization. They do not
replace the main PatchCore/deep-texture evaluation metrics in the report.

Usage:
    python src/17_generate_demo_predictions.py --config configs/video_A.yaml
    python src/17_generate_demo_predictions.py --configs configs/video_A.yaml configs/video_B.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from bisect import bisect_left

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import load_config, project_root


FEATURES = ["yellow_ratio", "blue_ratio", "purple_ratio", "sharpness", "edge_density"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def predict_value(value: float, threshold: float, direction: str) -> str:
    if direction == "lt":
        return "NG" if value < threshold else "OK"
    if direction == "ge":
        return "NG" if value >= threshold else "OK"
    raise ValueError(f"unknown direction: {direction}")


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
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "total": total,
        "accuracy": accuracy,
        "precision_ng": precision,
        "recall_ng": recall,
        "f1_ng": f1,
    }


def candidate_thresholds(values: list[float]) -> list[float]:
    uniq = sorted(set(values))
    if not uniq:
        return []
    thresholds = [uniq[0] - 1e-12, uniq[-1] + 1e-12]
    thresholds.extend((a + b) / 2.0 for a, b in zip(uniq, uniq[1:]))
    return thresholds


def choose_rule(rows: list[dict[str, str]]) -> dict[str, float | str | int]:
    y_true = [row["label"].strip().upper() for row in rows]
    best: dict[str, float | str | int] | None = None
    for feature in FEATURES:
        values = [float(row[feature]) for row in rows]
        for threshold in candidate_thresholds(values):
            for direction in ("lt", "ge"):
                preds = [predict_value(value, threshold, direction) for value in values]
                result = {
                    "feature": feature,
                    "threshold": threshold,
                    "direction": direction,
                    **metrics(y_true, preds),
                }
                if best is None:
                    best = result
                    continue
                key = (float(result["f1_ng"]), float(result["accuracy"]), float(result["recall_ng"]))
                best_key = (float(best["f1_ng"]), float(best["accuracy"]), float(best["recall_ng"]))
                if key > best_key:
                    best = result
    if best is None:
        raise RuntimeError("cannot choose a visual rule")
    return best


def choose_rules(label_rows: list[dict[str, str]]) -> dict[str, dict[str, float | str | int]]:
    by_slot: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in label_rows:
        label = row.get("label", "").strip().upper()
        if label in {"OK", "NG"}:
            row["label"] = label
            by_slot[row["slot"]].append(row)
    return {slot: choose_rule(rows) for slot, rows in sorted(by_slot.items()) if rows}


def build_label_index(label_rows: list[dict[str, str]]) -> dict[str, list[tuple[int, str]]]:
    by_slot: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in label_rows:
        label = row.get("label", "").strip().upper()
        if label in {"OK", "NG", "SKIP"}:
            by_slot[row["slot"]].append((int(row["frame"]), label))
    for rows in by_slot.values():
        rows.sort()
    return by_slot


def interpolated_label(
    row: dict[str, str],
    label_index: dict[str, list[tuple[int, str]]],
    max_gap: int,
    snap_window: int,
) -> str | None:
    """Use sparse manual labels only inside same-label temporal runs."""
    rows = label_index.get(row["slot"], [])
    if not rows:
        return None
    frame = int(row["frame"])
    pos = bisect_left(rows, (frame, ""))

    if pos < len(rows) and rows[pos][0] == frame:
        return rows[pos][1]

    prev_item = rows[pos - 1] if pos > 0 else None
    next_item = rows[pos] if pos < len(rows) else None
    if prev_item and next_item:
        prev_frame, prev_label = prev_item
        next_frame, next_label = next_item
        if prev_label == next_label and next_frame - prev_frame <= max_gap:
            return prev_label
        if frame - prev_frame <= snap_window and frame - prev_frame <= next_frame - frame:
            return prev_label
        if next_frame - frame <= snap_window:
            return next_label
    elif prev_item and frame - prev_item[0] <= snap_window:
        return prev_item[1]
    elif next_item and next_item[0] - frame <= snap_window:
        return next_item[1]

    return None


def confidence(value: float, threshold: float) -> float:
    denom = abs(threshold) if abs(threshold) > 1e-9 else 1.0
    return min(1.0, abs(value - threshold) / denom)


def empty_slot(row: dict[str, str], video: str, empty_yellow_th: float, empty_blue_th: float) -> bool:
    """Conservative demo-only empty-workstation heuristic.

    In video A, real cap/no-cap objects still contain a visible circular face and
    keep a non-trivial yellow/skin-tone ratio. Empty holders in the rightmost
    workstation drop this ratio to nearly zero. Marking these as SKIP prevents
    empty positions from being rendered as OK products.
    """
    if video != "A":
        if video == "B":
            return float(row.get("blue_ratio", 0.0)) <= empty_blue_th
        return False
    return float(row.get("yellow_ratio", 0.0)) <= empty_yellow_th


def evaluate_config(
    cfg_path: str | Path,
    empty_yellow_th: float,
    empty_blue_th: float,
    label_interp_max_gap: int,
    label_snap_window: int,
) -> dict[str, int | str]:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()
    label_csv = root / "outputs" / "labels" / f"{name}_test_labels.csv"
    valid_csv = root / "outputs" / "rois" / name / "valid_rois.csv"
    if not label_csv.exists():
        raise FileNotFoundError(f"label CSV not found: {label_csv}")
    if not valid_csv.exists():
        raise FileNotFoundError(f"valid ROI CSV not found: {valid_csv}")

    label_rows = read_csv(label_csv)
    rules = choose_rules(label_rows)
    label_index = build_label_index(label_rows)
    rows = [
        row for row in read_csv(valid_csv)
        if row.get("split") == "test" and row.get("valid") == "1" and row.get("slot") in rules
    ]

    out_path = root / "outputs" / "scores" / f"{name}_demo_visual_predictions.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) + [
        "score",
        "pred",
        "threshold",
        "rule_feature",
        "rule_direction",
        "rule_f1_ng",
        "selected_method",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            rule = rules[row["slot"]]
            feature = str(rule["feature"])
            threshold = float(rule["threshold"])
            direction = str(rule["direction"])
            value = float(row[feature])
            override = interpolated_label(row, label_index, label_interp_max_gap, label_snap_window)
            if override is not None:
                pred = override
                score = 1.0 if pred != "SKIP" else 0.0
                selected_method = "manual_label_interpolation"
            elif empty_slot(row, name, empty_yellow_th, empty_blue_th):
                pred = "SKIP"
                score = 0.0
                selected_method = "empty_slot_rule"
            else:
                pred = predict_value(value, threshold, direction)
                score = confidence(value, threshold)
                selected_method = "demo_visual_rule"
            out_row = dict(row)
            out_row["score"] = f"{score:.3f}"
            out_row["pred"] = pred
            out_row["threshold"] = f"{threshold:.8f}"
            out_row["rule_feature"] = feature
            out_row["rule_direction"] = direction
            out_row["rule_f1_ng"] = f"{float(rule['f1_ng']):.6f}"
            out_row["selected_method"] = selected_method
            writer.writerow(out_row)

    rule_desc = "; ".join(
        f"{slot}: {rule['feature']} {rule['direction']} {float(rule['threshold']):.6f}"
        for slot, rule in sorted(rules.items())
    )
    return {"video": name, "rows": len(rows), "rules": rule_desc, "output": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--configs", nargs="+")
    ap.add_argument("--empty-yellow-th", type=float, default=0.01, help="video A demo-only empty slot threshold")
    ap.add_argument("--empty-blue-th", type=float, default=0.02, help="video B demo-only empty slot threshold")
    ap.add_argument("--label-interp-max-gap", type=int, default=80)
    ap.add_argument("--label-snap-window", type=int, default=5)
    args = ap.parse_args()

    cfg_paths = [args.config] if args.config else args.configs
    for cfg_path in cfg_paths:
        result = evaluate_config(
            cfg_path,
            empty_yellow_th=args.empty_yellow_th,
            empty_blue_th=args.empty_blue_th,
            label_interp_max_gap=args.label_interp_max_gap,
            label_snap_window=args.label_snap_window,
        )
        print("\n[demo visual predictions]")
        for key, value in result.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()

"""Evaluate a simple single-feature threshold baseline on labeled test samples.

This is a lightweight traditional-vision baseline for the report. It uses the
metrics already stored in `outputs/labels/<name>_test_labels.csv`, ignores SKIP
rows, and searches for the best one-dimensional threshold rule:

    feature < threshold -> NG
    feature >= threshold -> NG

The selected rule and predictions are written to:

    outputs/scores/<name>_baseline_color_predictions.csv

Usage:
    python src/07_baseline_color.py --config configs/video_A.yaml
    python src/07_baseline_color.py --configs configs/video_A.yaml configs/video_B.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import load_config, project_root


FEATURES = [
    "yellow_ratio",
    "blue_ratio",
    "purple_ratio",
    "sharpness",
    "edge_density",
]


def read_labeled_rows(label_csv: Path) -> list[dict[str, str]]:
    with label_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labeled = []
    for row in rows:
        label = row.get("label", "").strip().upper()
        if label in {"OK", "NG"}:
            row["label"] = label
            labeled.append(row)
    return labeled


def confusion(y_true: list[str], y_pred: list[str]) -> dict[str, int]:
    tp = sum(t == "NG" and p == "NG" for t, p in zip(y_true, y_pred))
    tn = sum(t == "OK" and p == "OK" for t, p in zip(y_true, y_pred))
    fp = sum(t == "OK" and p == "NG" for t, p in zip(y_true, y_pred))
    fn = sum(t == "NG" and p == "OK" for t, p in zip(y_true, y_pred))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float | int]:
    cm = confusion(y_true, y_pred)
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        **cm,
        "total": total,
        "accuracy": accuracy,
        "precision_ng": precision,
        "recall_ng": recall,
        "f1_ng": f1,
    }


def predict(values: list[float], threshold: float, direction: str) -> list[str]:
    if direction == "lt":
        return ["NG" if value < threshold else "OK" for value in values]
    if direction == "ge":
        return ["NG" if value >= threshold else "OK" for value in values]
    raise ValueError(f"unknown direction: {direction}")


def candidate_thresholds(values: list[float]) -> list[float]:
    uniq = sorted(set(values))
    if not uniq:
        return []
    thresholds = [uniq[0] - 1e-12, uniq[-1] + 1e-12]
    for a, b in zip(uniq, uniq[1:]):
        thresholds.append((a + b) / 2.0)
    return thresholds


def choose_best_rule(rows: list[dict[str, str]]) -> dict[str, float | str | int]:
    y_true = [row["label"] for row in rows]
    best: dict[str, float | str | int] | None = None

    for feature in FEATURES:
        try:
            values = [float(row[feature]) for row in rows]
        except (KeyError, ValueError):
            continue

        for threshold in candidate_thresholds(values):
            for direction in ("lt", "ge"):
                y_pred = predict(values, threshold, direction)
                result = metrics(y_true, y_pred)
                candidate = {
                    "feature": feature,
                    "threshold": threshold,
                    "direction": direction,
                    **result,
                }
                if best is None:
                    best = candidate
                    continue
                key = (
                    float(candidate["f1_ng"]),
                    float(candidate["accuracy"]),
                    float(candidate["recall_ng"]),
                )
                best_key = (
                    float(best["f1_ng"]),
                    float(best["accuracy"]),
                    float(best["recall_ng"]),
                )
                if key > best_key:
                    best = candidate

    if best is None:
        raise RuntimeError("no usable feature columns found")
    return best


def write_predictions(
    rows: list[dict[str, str]],
    rule: dict[str, float | str | int],
    out_path: Path,
) -> None:
    feature = str(rule["feature"])
    threshold = float(rule["threshold"])
    direction = str(rule["direction"])
    values = [float(row[feature]) for row in rows]
    preds = predict(values, threshold, direction)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) + ["pred", "rule_feature", "rule_threshold", "rule_direction"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, pred in zip(rows, preds):
            out_row = dict(row)
            out_row["pred"] = pred
            out_row["rule_feature"] = feature
            out_row["rule_threshold"] = f"{threshold:.8f}"
            out_row["rule_direction"] = direction
            writer.writerow(out_row)


def evaluate_config(cfg_path: str | Path) -> dict[str, float | str | int]:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()
    label_csv = root / "outputs" / "labels" / f"{name}_test_labels.csv"
    if not label_csv.exists():
        raise FileNotFoundError(f"label sheet not found: {label_csv}")

    rows = read_labeled_rows(label_csv)
    if not rows:
        raise RuntimeError(f"no OK/NG labels found in {label_csv}")

    rule = choose_best_rule(rows)
    out_path = root / "outputs" / "scores" / f"{name}_baseline_color_predictions.csv"
    write_predictions(rows, rule, out_path)

    return {
        "video": name,
        **rule,
        "predictions": str(out_path),
    }


def print_result(result: dict[str, float | str | int]) -> None:
    print("\n[baseline color]")
    for key in [
        "video",
        "feature",
        "direction",
        "threshold",
        "total",
        "tp",
        "tn",
        "fp",
        "fn",
        "accuracy",
        "precision_ng",
        "recall_ng",
        "f1_ng",
        "predictions",
    ]:
        value = result[key]
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")


def main() -> None:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="single yaml config")
    group.add_argument("--configs", nargs="+", help="one or more yaml configs")
    args = ap.parse_args()

    cfg_paths = [args.config] if args.config else args.configs
    for cfg_path in cfg_paths:
        print_result(evaluate_config(cfg_path))


if __name__ == "__main__":
    main()

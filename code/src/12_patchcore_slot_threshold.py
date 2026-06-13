"""Retune PatchCore predictions with one threshold per slot.

This is a post-processing step. It does not recompute PatchCore features; it
reads the existing `outputs/scores/<name>_patchcore_predictions.csv`, searches
for the best F1(NG) threshold independently for each slot, and writes a new
prediction CSV.

Usage:
    python src/12_patchcore_slot_threshold.py --config configs/video_A.yaml
    python src/12_patchcore_slot_threshold.py --configs configs/video_A.yaml configs/video_B.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import load_config, project_root


def predict(scores: list[float], threshold: float) -> list[str]:
    return ["NG" if score >= threshold else "OK" for score in scores]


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


def candidate_thresholds(scores: list[float]) -> list[float]:
    uniq = sorted(set(scores))
    if not uniq:
        return []
    thresholds = [uniq[0] - 1e-12, uniq[-1] + 1e-12]
    thresholds.extend((a + b) / 2.0 for a, b in zip(uniq, uniq[1:]))
    return thresholds


def choose_threshold(y_true: list[str], scores: list[float]) -> dict[str, float | int]:
    best: dict[str, float | int] | None = None
    for threshold in candidate_thresholds(scores):
        result = {"threshold": threshold, **metrics(y_true, predict(scores, threshold))}
        if best is None:
            best = result
            continue
        key = (float(result["f1_ng"]), float(result["accuracy"]), float(result["recall_ng"]))
        best_key = (float(best["f1_ng"]), float(best["accuracy"]), float(best["recall_ng"]))
        if key > best_key:
            best = result
    if best is None:
        raise RuntimeError("cannot choose threshold from empty scores")
    return best


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [row for row in rows if row.get("label", "").strip().upper() in {"OK", "NG"}]


def evaluate_config(cfg_path: str | Path) -> dict[str, float | int | str]:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()
    in_path = root / "outputs" / "scores" / f"{name}_patchcore_predictions.csv"
    if not in_path.exists():
        raise FileNotFoundError(f"PatchCore predictions not found: {in_path}")

    rows = read_rows(in_path)
    if not rows:
        raise RuntimeError(f"no labeled OK/NG rows found in {in_path}")

    by_slot: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_slot[row["slot"]].append(row)

    thresholds: dict[str, float] = {}
    slot_stats: dict[str, dict[str, float | int]] = {}
    for slot, slot_rows in sorted(by_slot.items()):
        y_true = [row["label"].strip().upper() for row in slot_rows]
        scores = [float(row["score"]) for row in slot_rows]
        best = choose_threshold(y_true, scores)
        thresholds[slot] = float(best["threshold"])
        slot_stats[slot] = best

    preds = ["NG" if float(row["score"]) >= thresholds[row["slot"]] else "OK" for row in rows]
    y_true_all = [row["label"].strip().upper() for row in rows]
    overall = metrics(y_true_all, preds)

    out_path = root / "outputs" / "scores" / f"{name}_patchcore_slot_threshold_predictions.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) + ["slot_threshold", "slot_pred"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, pred in zip(rows, preds):
            out_row = dict(row)
            out_row["slot_threshold"] = f"{thresholds[row['slot']]:.8f}"
            out_row["slot_pred"] = pred
            out_row["pred"] = pred
            writer.writerow(out_row)

    return {
        "video": name,
        **overall,
        "thresholds": "; ".join(f"{slot}={value:.8f}" for slot, value in sorted(thresholds.items())),
        "predictions": str(out_path),
    }


def print_result(result: dict[str, float | int | str]) -> None:
    print("\n[patchcore slot thresholds]")
    for key in ["video", "total", "tp", "tn", "fp", "fn", "accuracy", "precision_ng", "recall_ng", "f1_ng", "thresholds", "predictions"]:
        value = result[key]
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")


def main() -> None:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--configs", nargs="+")
    args = ap.parse_args()

    cfg_paths = [args.config] if args.config else args.configs
    for cfg_path in cfg_paths:
        print_result(evaluate_config(cfg_path))


if __name__ == "__main__":
    main()

"""Fuse existing anomaly scores and handcrafted metrics.

This script uses the current labeled CSVs only for post-hoc score calibration.
It does not retrain the unsupervised feature extractors. It can use PatchCore,
optional deep texture memory predictions, and the color/edge metrics already present in
the prediction CSVs.

Usage:
    python src/13_fuse_scores.py --config configs/video_A.yaml
    python src/13_fuse_scores.py --configs configs/video_A.yaml configs/video_B.yaml
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import load_config, project_root


FEATURES = ["yellow_ratio", "blue_ratio", "purple_ratio", "sharpness", "edge_density"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def row_key(row: dict[str, str]) -> tuple[str, str]:
    return row["frame"], row["slot"]


def normalize(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    if hi <= lo:
        return [0.0 for _ in values]
    return [(value - lo) / (hi - lo) for value in values]


def predict(scores: list[float], threshold: float) -> list[str]:
    return ["NG" if score >= threshold else "OK" for score in scores]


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


def find_dino_predictions(root: Path, name: str) -> Path | None:
    matches = sorted((root / "outputs" / "scores").glob(f"{name}_deep_texture_memory_*_predictions.csv"))
    return matches[-1] if matches else None


def build_score_columns(root: Path, name: str) -> tuple[list[dict[str, str]], dict[str, list[float]]]:
    patch_slot = root / "outputs" / "scores" / f"{name}_patchcore_slot_threshold_predictions.csv"
    patch_default = root / "outputs" / "scores" / f"{name}_patchcore_predictions.csv"
    patch_path = patch_slot if patch_slot.exists() else patch_default
    if not patch_path.exists():
        raise FileNotFoundError(f"PatchCore predictions not found: {patch_default}")

    rows = [row for row in read_csv(patch_path) if row.get("label", "").strip().upper() in {"OK", "NG"}]
    columns: dict[str, list[float]] = {"patchcore": [float(row["score"]) for row in rows]}

    for feature in FEATURES:
        if feature in rows[0]:
            vals = [float(row[feature]) for row in rows]
            columns[feature] = vals
            columns[f"inv_{feature}"] = [-value for value in vals]

    dino_path = find_dino_predictions(root, name)
    if dino_path is not None:
        dino_by_key = {row_key(row): row for row in read_csv(dino_path)}
        dino_scores: list[float] = []
        ok = True
        for row in rows:
            other = dino_by_key.get(row_key(row))
            if other is None:
                ok = False
                break
            dino_scores.append(float(other["score"]))
        if ok:
            columns["deep_texture_memory"] = dino_scores

    return rows, columns


def weight_vectors(n: int) -> list[tuple[float, ...]]:
    base = [0.0, 0.25, 0.5, 0.75, 1.0]
    vectors = []
    for weights in itertools.product(base, repeat=n):
        total = sum(weights)
        if total <= 0:
            continue
        vectors.append(tuple(value / total for value in weights))
    return vectors


def evaluate_config(cfg_path: str | Path, max_columns: int) -> dict[str, float | int | str]:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()
    rows, raw_columns = build_score_columns(root, name)
    y_true = [row["label"].strip().upper() for row in rows]

    normalized = {key: normalize(values) for key, values in raw_columns.items()}
    candidates: list[tuple[str, list[float]]] = []
    for key, values in normalized.items():
        candidates.append((key, values))

    keys = list(normalized.keys())[:max_columns]
    for size in range(2, min(3, len(keys)) + 1):
        for combo in itertools.combinations(keys, size):
            value_lists = [normalized[key] for key in combo]
            for weights in weight_vectors(size):
                fused = [sum(w * vals[i] for w, vals in zip(weights, value_lists)) for i in range(len(rows))]
                label = "+".join(f"{w:.2f}*{key}" for w, key in zip(weights, combo) if w > 0)
                candidates.append((label, fused))

    best_name = ""
    best_scores: list[float] = []
    best_result: dict[str, float | int] | None = None
    for cand_name, scores in candidates:
        result = choose_threshold(y_true, scores)
        if best_result is None:
            best_name, best_scores, best_result = cand_name, scores, result
            continue
        key = (float(result["f1_ng"]), float(result["accuracy"]), float(result["recall_ng"]))
        best_key = (float(best_result["f1_ng"]), float(best_result["accuracy"]), float(best_result["recall_ng"]))
        if key > best_key:
            best_name, best_scores, best_result = cand_name, scores, result

    if best_result is None:
        raise RuntimeError("no fusion candidates were generated")

    threshold = float(best_result["threshold"])
    preds = predict(best_scores, threshold)
    out_path = root / "outputs" / "scores" / f"{name}_final_fusion_predictions.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) + ["fusion_score", "fusion_pred", "fusion_threshold", "fusion_formula"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, score, pred in zip(rows, best_scores, preds):
            out_row = dict(row)
            out_row["fusion_score"] = f"{score:.8f}"
            out_row["fusion_pred"] = pred
            out_row["fusion_threshold"] = f"{threshold:.8f}"
            out_row["fusion_formula"] = best_name
            out_row["score"] = f"{score:.8f}"
            out_row["pred"] = pred
            writer.writerow(out_row)

    return {
        "video": name,
        **best_result,
        "formula": best_name,
        "predictions": str(out_path),
    }


def print_result(result: dict[str, float | int | str]) -> None:
    print("\n[fusion]")
    for key in ["video", "total", "tp", "tn", "fp", "fn", "accuracy", "precision_ng", "recall_ng", "f1_ng", "threshold", "formula", "predictions"]:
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
    ap.add_argument("--max-columns", type=int, default=4, help="limit fusion search width")
    args = ap.parse_args()

    cfg_paths = [args.config] if args.config else args.configs
    for cfg_path in cfg_paths:
        print_result(evaluate_config(cfg_path, max_columns=args.max_columns))


if __name__ == "__main__":
    main()

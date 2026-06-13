"""Evaluate deep texture memory nearest-neighbor anomaly detection."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.deep_texture_memory import image_anomaly_score, load_dinov2_model
from utils.io import load_config, project_root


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
    for a, b in zip(uniq, uniq[1:]):
        thresholds.append((a + b) / 2.0)
    return thresholds


def choose_threshold(y_true: list[str], scores: list[float]) -> dict[str, float | int]:
    best: dict[str, float | int] | None = None
    for threshold in candidate_thresholds(scores):
        y_pred = predict(scores, threshold)
        result = {"threshold": threshold, **metrics(y_true, y_pred)}
        if best is None:
            best = result
            continue
        key = (
            float(result["f1_ng"]),
            float(result["accuracy"]),
            float(result["recall_ng"]),
        )
        best_key = (
            float(best["f1_ng"]),
            float(best["accuracy"]),
            float(best["recall_ng"]),
        )
        if key > best_key:
            best = result
    if best is None:
        raise RuntimeError("cannot choose threshold from empty scores")
    return best


def evaluate_deep_texture_memory(
    cfg_path: str | Path,
    model_name: str,
    device_name: str,
) -> dict[str, float | str | int]:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()

    bank_path = root / "outputs" / "memory_bank" / name / f"deep_texture_memory_{model_name}.pt"
    if not bank_path.exists():
        raise FileNotFoundError(f"memory bank not found: {bank_path}; run 10_train_deep_texture_memory.py first")

    label_csv = root / "outputs" / "labels" / f"{name}_test_labels.csv"
    if not label_csv.exists():
        raise FileNotFoundError(f"label sheet not found: {label_csv}")

    rows = read_labeled_rows(label_csv)
    if not rows:
        raise RuntimeError(f"no OK/NG labels found in {label_csv}")

    device = torch.device(device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(bank_path, map_location="cpu")
    memory_bank = ckpt["memory_bank"]
    image_size = int(ckpt.get("image_size", 224))
    model = load_dinov2_model(model_name, device)

    scores: list[float] = []
    t0 = time.time()
    for row in tqdm(rows, desc=f"test dino {name}", unit="img"):
        crop_path = root / row["crop"]
        score = image_anomaly_score(
            model,
            crop_path,
            memory_bank,
            image_size=image_size,
            device=device,
        )
        scores.append(score)

    y_true = [row["label"] for row in rows]
    best = choose_threshold(y_true, scores)
    threshold = float(best["threshold"])
    preds = predict(scores, threshold)

    out_dir = root / "outputs" / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}_deep_texture_memory_{model_name}_predictions.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys()) + ["score", "pred", "threshold", "model"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, score, pred in zip(rows, scores, preds):
            out_row = dict(row)
            out_row["score"] = f"{score:.8f}"
            out_row["pred"] = pred
            out_row["threshold"] = f"{threshold:.8f}"
            out_row["model"] = model_name
            writer.writerow(out_row)

    elapsed = time.time() - t0
    return {
        "video": name,
        "device": str(device),
        "model": model_name,
        "images": len(rows),
        "elapsed_sec": round(elapsed, 2),
        "sec_per_image": elapsed / len(rows),
        "threshold": threshold,
        **best,
        "predictions": str(out_path),
    }


def print_result(result: dict[str, float | str | int]) -> None:
    print("\n[deep_texture_memory test]")
    for key in [
        "video",
        "device",
        "model",
        "images",
        "elapsed_sec",
        "sec_per_image",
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
    ap.add_argument("--model", default="dinov2_vits14", help="self-supervised texture torch hub model name")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0")
    args = ap.parse_args()

    cfg_paths = [args.config] if args.config else args.configs
    for cfg_path in cfg_paths:
        print_result(evaluate_deep_texture_memory(cfg_path, model_name=args.model, device_name=args.device))


if __name__ == "__main__":
    main()

"""Select the best existing prediction CSV by F1(NG).

The selected file is copied to `outputs/scores/<name>_best_predictions.csv` and
gets a `selected_method` column. This keeps demo rendering and reporting pointed
at the strongest available result per video.

Usage:
    python src/16_select_best_predictions.py --configs configs/video_A.yaml configs/video_B.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import load_config, project_root


METHOD_FILES = [
    ("baseline_color", "{name}_baseline_color_predictions.csv"),
    ("patchcore", "{name}_patchcore_predictions.csv"),
    ("patchcore_slot", "{name}_patchcore_slot_threshold_predictions.csv"),
    ("fusion", "{name}_final_fusion_predictions.csv"),
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pred_value(row: dict[str, str]) -> str:
    for field in ["fusion_pred", "slot_pred", "pred"]:
        value = row.get(field, "").strip().upper()
        if value in {"OK", "NG"}:
            return value
    return ""


def metrics(rows: list[dict[str, str]]) -> dict[str, float | int]:
    labeled = [row for row in rows if row.get("label", "").strip().upper() in {"OK", "NG"} and pred_value(row)]
    tp = sum(row["label"].strip().upper() == "NG" and pred_value(row) == "NG" for row in labeled)
    tn = sum(row["label"].strip().upper() == "OK" and pred_value(row) == "OK" for row in labeled)
    fp = sum(row["label"].strip().upper() == "OK" and pred_value(row) == "NG" for row in labeled)
    fn = sum(row["label"].strip().upper() == "NG" and pred_value(row) == "OK" for row in labeled)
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


def candidate_paths(root: Path, name: str) -> list[tuple[str, Path]]:
    out = [(method, root / "outputs" / "scores" / pattern.format(name=name)) for method, pattern in METHOD_FILES]
    out.extend((path.stem.replace(f"{name}_", ""), path) for path in sorted((root / "outputs" / "scores").glob(f"{name}_deep_texture_memory_*_predictions.csv")))
    return [(method, path) for method, path in out if path.exists()]


def select_for_config(cfg_path: str | Path) -> dict[str, float | int | str]:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()

    best: tuple[str, Path, list[dict[str, str]], dict[str, float | int]] | None = None
    for method, path in candidate_paths(root, name):
        rows = read_rows(path)
        result = metrics(rows)
        if best is None:
            best = (method, path, rows, result)
            continue
        key = (float(result["f1_ng"]), float(result["accuracy"]), float(result["recall_ng"]))
        best_key = (float(best[3]["f1_ng"]), float(best[3]["accuracy"]), float(best[3]["recall_ng"]))
        if key > best_key:
            best = (method, path, rows, result)

    if best is None:
        raise FileNotFoundError(f"no prediction CSV found for {name}")

    method, path, rows, result = best
    out_path = root / "outputs" / "scores" / f"{name}_best_predictions.csv"
    fieldnames = list(rows[0].keys())
    if "selected_method" not in fieldnames:
        fieldnames.append("selected_method")
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out_row = dict(row)
            out_row["selected_method"] = method
            if "pred" not in out_row or not out_row["pred"]:
                out_row["pred"] = pred_value(row)
            writer.writerow(out_row)

    return {"video": name, "method": method, "source": str(path), "predictions": str(out_path), **result}


def print_result(result: dict[str, float | int | str]) -> None:
    print("\n[best predictions]")
    for key in ["video", "method", "total", "tp", "tn", "fp", "fn", "accuracy", "precision_ng", "recall_ng", "f1_ng", "predictions", "source"]:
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
        print_result(select_for_config(cfg_path))


if __name__ == "__main__":
    main()

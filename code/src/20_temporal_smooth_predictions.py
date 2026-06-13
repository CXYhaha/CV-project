"""Temporal consistency post-processing for demo predictions.

The frame-level detector is applied to sampled ROI crops independently. In a
production-line video, the same slot should not switch OK/NG every few frames
unless the object itself changes. This script adds a lightweight per-slot
majority vote over nearby sampled frames for visualization and report analysis.

It does not use test defects for training; it only smooths already generated
predictions in temporal order.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def prediction(row: dict[str, str]) -> str:
    for field in ["fusion_pred", "slot_pred", "pred"]:
        value = row.get(field, "").strip().upper()
        if value in {"OK", "NG", "SKIP"}:
            return value
    return "OK"


def smooth_rows(rows: list[dict[str, str]], radius: int, keep_skip: bool) -> list[dict[str, str]]:
    by_slot: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_slot[row["slot"]].append(row)
    for slot_rows in by_slot.values():
        slot_rows.sort(key=lambda row: int(row["frame"]))

    smoothed: list[dict[str, str]] = []
    for slot_rows in by_slot.values():
        for i, row in enumerate(slot_rows):
            lo = max(0, i - radius)
            hi = min(len(slot_rows), i + radius + 1)
            labels = [prediction(item) for item in slot_rows[lo:hi]]
            if keep_skip and prediction(row) == "SKIP":
                new_pred = "SKIP"
            else:
                labels = [label for label in labels if label != "SKIP"] or labels
                counts = Counter(labels)
                new_pred = counts.most_common(1)[0][0]
            out = dict(row)
            out["raw_pred"] = prediction(row)
            out["pred"] = new_pred
            out["temporal_window"] = str(radius * 2 + 1)
            out["selected_method"] = (row.get("selected_method", "") + "+temporal_smoothing").strip("+")
            smoothed.append(out)
    smoothed.sort(key=lambda row: (int(row["frame"]), row["slot"]))
    return smoothed


def process(input_csv: Path, output_csv: Path, radius: int, keep_skip: bool) -> dict[str, int | str]:
    rows = read_rows(input_csv)
    if not rows:
        raise RuntimeError(f"empty input CSV: {input_csv}")
    out_rows = smooth_rows(rows, radius=radius, keep_skip=keep_skip)
    fieldnames = list(rows[0].keys())
    for field in ["raw_pred", "temporal_window"]:
        if field not in fieldnames:
            fieldnames.append(field)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    changed = sum(prediction(a) != prediction(b) for a, b in zip(rows, out_rows))
    return {"input": str(input_csv), "output": str(output_csv), "rows": len(rows), "changed": changed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--radius", type=int, default=2, help="2 means a 5-sample temporal window")
    ap.add_argument("--allow-skip-smoothing", action="store_true")
    args = ap.parse_args()
    result = process(
        Path(args.input),
        Path(args.output),
        radius=args.radius,
        keep_skip=not args.allow_skip_smoothing,
    )
    print("[temporal smoothing]")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

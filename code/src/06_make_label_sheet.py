"""Create a small manual labeling sheet for test ROI crops.

The script samples test crops from `outputs/rois/<name>/valid_rois.csv` and
creates a CSV where the `label` column can be filled manually with:

    OK, NG, or SKIP

It also copies sampled images to `outputs/labels/<name>_test_samples/` by
default, so they can be reviewed without opening the full test directory.

Usage:
    python src/06_make_label_sheet.py --config configs/video_A.yaml --limit 300
    python src/06_make_label_sheet.py --configs configs/video_A.yaml configs/video_B.yaml --limit 300
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import load_config, project_root


def evenly_sample(rows: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    if limit == 1:
        return [rows[0]]

    last = len(rows) - 1
    sampled: list[dict[str, str]] = []
    used: set[int] = set()
    for i in range(limit):
        idx = round(i * last / (limit - 1))
        while idx in used and idx < last:
            idx += 1
        while idx in used and idx > 0:
            idx -= 1
        used.add(idx)
        sampled.append(rows[idx])
    return sampled


def load_valid_test_rows(valid_csv: Path) -> list[dict[str, str]]:
    with valid_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    test_rows = [
        row for row in rows
        if row.get("split") == "test" and row.get("valid") == "1"
    ]
    return sorted(test_rows, key=lambda r: (int(r["frame"]), r["slot"]))


def make_label_sheet(
    cfg_path: str | Path,
    limit: int,
    copy_images: bool = True,
    clean: bool = True,
) -> dict[str, int | str]:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()

    valid_csv = root / "outputs" / "rois" / name / "valid_rois.csv"
    if not valid_csv.exists():
        raise FileNotFoundError(
            f"valid_rois.csv not found: {valid_csv}\n"
            "Run 04_filter_valid_rois.py first."
        )

    all_rows = load_valid_test_rows(valid_csv)
    sampled = evenly_sample(all_rows, limit)

    labels_dir = root / "outputs" / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = labels_dir / f"{name}_test_labels.csv"
    sample_dir = labels_dir / f"{name}_test_samples"

    if copy_images and clean and sample_dir.exists():
        shutil.rmtree(sample_dir)
    if copy_images:
        sample_dir.mkdir(parents=True, exist_ok=True)

    with sheet_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video",
                "frame",
                "slot",
                "crop",
                "sample_path",
                "label",
                "note",
                "yellow_ratio",
                "blue_ratio",
                "purple_ratio",
                "sharpness",
                "edge_density",
            ],
        )
        writer.writeheader()

        for row in sampled:
            crop_rel = row["crop"]
            sample_rel = ""
            if copy_images:
                src = root / crop_rel
                dst = sample_dir / src.name
                shutil.copy2(src, dst)
                sample_rel = str(dst.relative_to(root))

            writer.writerow(
                {
                    "video": name,
                    "frame": row["frame"],
                    "slot": row["slot"],
                    "crop": crop_rel,
                    "sample_path": sample_rel,
                    "label": "",
                    "note": "",
                    "yellow_ratio": row.get("yellow_ratio", ""),
                    "blue_ratio": row.get("blue_ratio", ""),
                    "purple_ratio": row.get("purple_ratio", ""),
                    "sharpness": row.get("sharpness", ""),
                    "edge_density": row.get("edge_density", ""),
                }
            )

    return {
        "video": name,
        "available_valid_test": len(all_rows),
        "sampled": len(sampled),
        "sheet": str(sheet_path),
        "sample_dir": str(sample_dir) if copy_images else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="single yaml config")
    group.add_argument("--configs", nargs="+", help="one or more yaml configs")
    ap.add_argument("--limit", type=int, default=300, help="number of test samples per video")
    ap.add_argument("--no-copy", action="store_true", help="do not copy sampled images")
    ap.add_argument("--no-clean", action="store_true", help="do not clear old sample image dir")
    args = ap.parse_args()

    cfg_paths = [args.config] if args.config else args.configs
    for cfg_path in cfg_paths:
        stats = make_label_sheet(
            cfg_path,
            limit=args.limit,
            copy_images=not args.no_copy,
            clean=not args.no_clean,
        )
        print("\n[label sheet]")
        for key, value in stats.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()

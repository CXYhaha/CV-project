"""Build a small training subset from manually/automatically filtered OK crops.

By default this copies the first 1000 images, sorted by filename, from:

    outputs/rois/<name>/filtered/train/OK/

to:

    outputs/rois/<name>/train_subset/OK/

The source directory is left untouched.

Usage:
    python src/05_make_train_subset.py --config configs/video_A.yaml
    python src/05_make_train_subset.py --config configs/video_B.yaml
    python src/05_make_train_subset.py --configs configs/video_A.yaml configs/video_B.yaml --limit 1000
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.io import load_config, project_root


def make_subset(cfg_path: str | Path, limit: int, clean: bool = True) -> dict[str, int | str]:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()

    src_dir = root / "outputs" / "rois" / name / "filtered" / "train" / "OK"
    dst_dir = root / "outputs" / "rois" / name / "train_subset" / "OK"
    metadata_path = dst_dir.parent / "metadata.csv"

    if not src_dir.exists():
        raise FileNotFoundError(
            f"filtered training directory not found: {src_dir}\n"
            "Run 04_filter_valid_rois.py --copy-valid first, or create this directory manually."
        )

    if clean and dst_dir.parent.exists():
        shutil.rmtree(dst_dir.parent)
    dst_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(src_dir.glob("*.jpg"))[:limit]

    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["video", "index", "filename", "source", "subset_path"],
        )
        writer.writeheader()

        for i, src in enumerate(images):
            dst = dst_dir / src.name
            shutil.copy2(src, dst)
            writer.writerow(
                {
                    "video": name,
                    "index": i,
                    "filename": src.name,
                    "source": str(src.relative_to(root)),
                    "subset_path": str(dst.relative_to(root)),
                }
            )

    return {
        "video": name,
        "source_count": len(list(src_dir.glob("*.jpg"))),
        "copied": len(images),
        "source_dir": str(src_dir),
        "output_dir": str(dst_dir),
        "metadata": str(metadata_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="single yaml config")
    group.add_argument("--configs", nargs="+", help="one or more yaml configs")
    ap.add_argument("--limit", type=int, default=1000, help="number of images to copy")
    ap.add_argument(
        "--no-clean",
        action="store_true",
        help="do not delete an existing train_subset directory first",
    )
    args = ap.parse_args()

    cfg_paths = [args.config] if args.config else args.configs
    for cfg_path in cfg_paths:
        stats = make_subset(cfg_path, limit=args.limit, clean=not args.no_clean)
        print("\n[train subset]")
        for key, value in stats.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()

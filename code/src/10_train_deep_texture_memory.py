"""Train an deep texture memory bank from OK ROI crops."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.deep_texture_memory import extract_patch_features, load_dinov2_model, sample_memory_bank
from utils.io import load_config, project_root


def train_deep_texture_memory(
    cfg_path: str | Path,
    model_name: str,
    image_size: int,
    batch_size: int,
    max_patches: int,
    seed: int,
    device_name: str,
) -> dict:
    cfg = load_config(cfg_path)
    name = cfg["name"]
    root = project_root()

    train_dir = root / "outputs" / "rois" / name / "train_subset" / "OK"
    if not train_dir.exists():
        raise FileNotFoundError(f"train subset not found: {train_dir}")

    image_paths = sorted(train_dir.glob("*.jpg"))
    if not image_paths:
        raise RuntimeError(f"no training images found in {train_dir}")

    device = torch.device(device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_dinov2_model(model_name, device)

    t0 = time.time()
    all_features: list[torch.Tensor] = []
    for start in tqdm(range(0, len(image_paths), batch_size), desc=f"train dino {name}", unit="batch"):
        batch_paths = image_paths[start:start + batch_size]
        feats = extract_patch_features(model, batch_paths, image_size, device, batch_size=len(batch_paths))
        all_features.append(feats)

    features = torch.cat(all_features, dim=0)
    memory_bank = sample_memory_bank(features, max_patches=max_patches, seed=seed)

    out_dir = root / "outputs" / "memory_bank" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = out_dir / f"deep_texture_memory_{model_name}.pt"
    torch.save(
        {
            "video": name,
            "memory_bank": memory_bank,
            "image_size": image_size,
            "model": model_name,
            "train_images": len(image_paths),
            "total_patches": len(features),
            "max_patches": max_patches,
            "seed": seed,
        },
        bank_path,
    )

    stats = {
        "video": name,
        "device": str(device),
        "model": model_name,
        "train_images": len(image_paths),
        "total_patches": int(len(features)),
        "memory_patches": int(len(memory_bank)),
        "image_size": image_size,
        "batch_size": batch_size,
        "elapsed_sec": round(time.time() - t0, 2),
        "bank_path": str(bank_path),
    }
    stats_path = out_dir / f"deep_texture_memory_{model_name}_train_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="single yaml config")
    group.add_argument("--configs", nargs="+", help="one or more yaml configs")
    ap.add_argument("--model", default="dinov2_vits14", help="self-supervised texture torch hub model name")
    ap.add_argument("--image-size", type=int, default=224, help="must be divisible by self-supervised texture patch size 14")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-patches", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0")
    args = ap.parse_args()

    if args.image_size % 14 != 0:
        raise ValueError("--image-size must be divisible by 14 for self-supervised texture ViT/14 models")

    cfg_paths = [args.config] if args.config else args.configs
    for cfg_path in cfg_paths:
        stats = train_deep_texture_memory(
            cfg_path,
            model_name=args.model,
            image_size=args.image_size,
            batch_size=args.batch_size,
            max_patches=args.max_patches,
            seed=args.seed,
            device_name=args.device,
        )
        print("\n[deep_texture_memory train]")
        for key, value in stats.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()

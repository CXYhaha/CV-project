"""Deep texture memory patch feature helpers.

This implements the core idea used by DeepTextureMemory for our custom ROI pipeline:
self-supervised texture patch representations from normal reference images are collected in a
memory bank, and test images are scored by nearest-neighbor distances.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from utils.io import imread_unicode


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_dinov2_model(model_name: str, device: torch.device) -> torch.nn.Module:
    """Load self-supervised texture from torch hub.

    Common model names:
      - dinov2_vits14
      - dinov2_vitb14
    """
    model = torch.hub.load("facebookresearch/dinov2", model_name)
    model.eval().to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def load_image_tensor(path: Path, image_size: int, device: torch.device) -> torch.Tensor:
    img = imread_unicode(path)
    if img is None:
        raise RuntimeError(f"failed to read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    arr = img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    return tensor.to(device)


@torch.no_grad()
def dinov2_patch_tokens(model: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
    features = model.forward_features(batch)
    if isinstance(features, dict) and "x_norm_patchtokens" in features:
        tokens = features["x_norm_patchtokens"]
    elif isinstance(features, dict) and "x_prenorm" in features:
        # Fallback: drop CLS token if needed.
        tokens = features["x_prenorm"][:, 1:, :]
    else:
        raise RuntimeError("unexpected self-supervised texture forward_features output")
    return F.normalize(tokens, p=2, dim=-1)


@torch.no_grad()
def extract_patch_features(
    model: torch.nn.Module,
    image_paths: list[Path],
    image_size: int,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    all_features: list[torch.Tensor] = []
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start:start + batch_size]
        tensors = [load_image_tensor(path, image_size, device) for path in batch_paths]
        batch = torch.cat(tensors, dim=0)
        tokens = dinov2_patch_tokens(model, batch)
        all_features.append(tokens.reshape(-1, tokens.shape[-1]).cpu())
    if not all_features:
        raise RuntimeError("no self-supervised texture features extracted")
    return torch.cat(all_features, dim=0)


def sample_memory_bank(features: torch.Tensor, max_patches: int, seed: int) -> torch.Tensor:
    if len(features) <= max_patches:
        return features.contiguous()
    generator = torch.Generator()
    generator.manual_seed(seed)
    indices = torch.randperm(len(features), generator=generator)[:max_patches]
    return features[indices].contiguous()


def image_anomaly_score(
    model: torch.nn.Module,
    image_path: Path,
    memory_bank: torch.Tensor,
    image_size: int,
    device: torch.device,
) -> float:
    features = extract_patch_features(model, [image_path], image_size, device, batch_size=1).to(device)
    bank = memory_bank.to(device)
    dists = torch.cdist(features, bank)
    nearest = dists.min(dim=1).values
    return float(torch.quantile(nearest, 0.95).cpu())

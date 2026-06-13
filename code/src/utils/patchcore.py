"""Small PatchCore-style feature extraction helpers."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from utils.io import imread_unicode


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ResNet18PatchExtractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        self.stem = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
        )
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3_up], dim=1)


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
def extract_patch_features(
    model: nn.Module,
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
        feat = model(batch)
        feat = feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1])
        feat = F.normalize(feat, p=2, dim=1)
        all_features.append(feat.cpu())
    if not all_features:
        raise RuntimeError("no features extracted")
    return torch.cat(all_features, dim=0)


def sample_memory_bank(features: torch.Tensor, max_patches: int, seed: int) -> torch.Tensor:
    if len(features) <= max_patches:
        return features.contiguous()
    generator = torch.Generator()
    generator.manual_seed(seed)
    indices = torch.randperm(len(features), generator=generator)[:max_patches]
    return features[indices].contiguous()


def image_anomaly_score(
    model: nn.Module,
    image_path: Path,
    memory_bank: torch.Tensor,
    image_size: int,
    device: torch.device,
    kth: int = 1,
) -> float:
    features = extract_patch_features(model, [image_path], image_size, device, batch_size=1).to(device)
    bank = memory_bank.to(device)
    dists = torch.cdist(features, bank)
    nearest = torch.topk(dists, k=kth, largest=False, dim=1).values[:, -1]
    # High percentile is more robust than max for noisy backgrounds.
    return float(torch.quantile(nearest, 0.95).cpu())

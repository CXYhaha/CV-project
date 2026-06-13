"""Shared I/O helpers: yaml read/write, path utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def load_config(cfg_path: str | Path) -> dict[str, Any]:
    cfg_path = Path(cfg_path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(cfg_path)
    return cfg


def save_config(cfg: dict[str, Any], cfg_path: str | Path) -> None:
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg_path = Path(cfg_path)
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def frames_dir(video_name: str) -> Path:
    return project_root() / "outputs" / "frames" / video_name


def frame_filename(frame_idx: int) -> str:
    return f"{frame_idx:07d}.jpg"


def imwrite_unicode(path: str | Path, img: np.ndarray, jpeg_quality: int = 92) -> bool:
    """cv2.imwrite but works with non-ASCII paths on Windows.

    cv2.imwrite uses C-level fopen which cannot handle unicode paths on Windows,
    and fails silently. We encode in-memory then write bytes via Python's open().
    """
    path = Path(path)
    ext = path.suffix.lower() or ".jpg"
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    with path.open("wb") as f:
        f.write(buf.tobytes())
    return True


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """cv2.imread but works with non-ASCII paths on Windows."""
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)

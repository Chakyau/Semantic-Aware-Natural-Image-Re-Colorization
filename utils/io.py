from __future__ import annotations

import csv
import os
import random
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        if p:
            Path(p).mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_device(device: str | None = None) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def write_csv(path: str, header: list[str], rows: list[list]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def list_images(root: str) -> list[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = []
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in exts:
            files.append(str(p))
    return files


def norm_path(path: str) -> str:
    return os.path.normpath(path)

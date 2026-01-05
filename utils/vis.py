from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np
from PIL import Image

VOC_COLORS = [
    (0, 0, 0),
    (128, 0, 0),
    (0, 128, 0),
    (128, 128, 0),
    (0, 0, 128),
    (128, 0, 128),
    (0, 128, 128),
    (128, 128, 128),
    (64, 0, 0),
    (192, 0, 0),
    (64, 128, 0),
    (192, 128, 0),
    (64, 0, 128),
    (192, 0, 128),
    (64, 128, 128),
    (192, 128, 128),
    (0, 64, 0),
    (128, 64, 0),
    (0, 192, 0),
    (128, 192, 0),
    (0, 64, 128),
]


def colorize_mask(mask: np.ndarray) -> Image.Image:
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, color in enumerate(VOC_COLORS):
        out[mask == idx] = color
    return Image.fromarray(out, mode="RGB")


def make_grid(images: List[Image.Image], cols: int, padding: int = 4, bg=(0, 0, 0)) -> Image.Image:
    if not images:
        raise ValueError("No images for grid")
    w, h = images[0].size
    rows = (len(images) + cols - 1) // cols
    grid_w = cols * w + padding * (cols - 1)
    grid_h = rows * h + padding * (rows - 1)
    grid = Image.new("RGB", (grid_w, grid_h), color=bg)
    for i, img in enumerate(images):
        r = i // cols
        c = i % cols
        x = c * (w + padding)
        y = r * (h + padding)
        grid.paste(img, (x, y))
    return grid


def save_grid(path: str, images: List[Image.Image], cols: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    grid = make_grid(images, cols)
    grid.save(path)

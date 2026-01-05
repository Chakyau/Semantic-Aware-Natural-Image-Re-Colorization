from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def psnr(pred: np.ndarray, target: np.ndarray, max_val: float = 1.0) -> float:
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * math.log10(max_val / math.sqrt(mse))


def rgb_to_lab(img: np.ndarray) -> np.ndarray:
    # img: HxWx3, range [0,1]
    img = np.clip(img, 0.0, 1.0)
    mask = img > 0.04045
    img_lin = np.where(mask, ((img + 0.055) / 1.055) ** 2.4, img / 12.92)

    # sRGB to XYZ (D65)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = img_lin @ m.T

    # Normalize by reference white
    ref = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    xyz = xyz / ref

    eps = 0.008856
    kappa = 7.787
    f = np.where(xyz > eps, np.cbrt(xyz), kappa * xyz + 16.0 / 116.0)

    l = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l, a, b], axis=-1)


def lab_l1(pred: np.ndarray, target: np.ndarray) -> float:
    lab_pred = rgb_to_lab(pred)
    lab_tgt = rgb_to_lab(target)
    return float(np.mean(np.abs(lab_pred - lab_tgt)))

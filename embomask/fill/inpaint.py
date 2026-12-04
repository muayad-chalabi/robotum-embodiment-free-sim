"""Fast hole filling (v0): push-pull pyramid interpolation. ~2-3 ms at 640x480 on CPU, no learning.

Learned inpainting (MI-GAN / LaMa) replaces this in v1; the interface stays fill(img, mask) -> img.
"""
from __future__ import annotations

import cv2
import numpy as np


def pushpull_fill(img: np.ndarray, mask: np.ndarray, min_size: int = 4, margin: int = 24) -> np.ndarray:
    """Fill pixels where mask is True from their surroundings (smooth, low-frequency fill).
    Works on the mask's bounding box (+margin) only."""
    if not mask.any():
        return img
    ys, xs = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    y0, y1 = max(ys[0] - margin, 0), min(ys[-1] + margin + 1, mask.shape[0])
    x0, x1 = max(xs[0] - margin, 0), min(xs[-1] + margin + 1, mask.shape[1])
    out = img.copy()
    out[y0:y1, x0:x1] = _pushpull(img[y0:y1, x0:x1], mask[y0:y1, x0:x1], min_size)
    return out


def _pushpull(img, mask, min_size):
    """Push-pull at half resolution (the fill is low-frequency anyway), composited at full resolution."""
    H, W = mask.shape
    w = cv2.resize((~mask).astype(np.float32), (W // 2 or 1, H // 2 or 1), interpolation=cv2.INTER_AREA)
    I = cv2.resize(img, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) * w[..., None]
    pyr = [(I, w)]
    while min(pyr[-1][1].shape) > min_size:
        pyr.append((cv2.pyrDown(pyr[-1][0]), cv2.pyrDown(pyr[-1][1])))
    I, w = pyr[-1]
    est = I / (w[..., None] + 1e-6)
    for I, w in reversed(pyr[:-1]):
        up = cv2.resize(est, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.minimum(w, 1.0)[..., None]
        est = I / (w[..., None] + 1e-6) * a + up * (1 - a)  # I is premultiplied by w
    est = cv2.resize(est, (W, H), interpolation=cv2.INTER_LINEAR)
    out = img.copy()
    np.copyto(out, np.clip(est, 0, 255).astype(np.uint8), where=mask[..., None])
    return out

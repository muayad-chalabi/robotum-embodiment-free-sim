"""Camera post-processing randomisation (applied identically to an image and its robot-free target)."""
from __future__ import annotations

import cv2
import numpy as np


class PostFX:
    def __init__(self, rng, strength: float = 1.0):
        s = strength
        self.gamma = rng.uniform(1 - 0.2 * s, 1 + 0.2 * s)
        self.wb = rng.uniform(1 - 0.08 * s, 1 + 0.08 * s, 3)
        self.gain = rng.uniform(1 - 0.15 * s, 1 + 0.15 * s)
        self.noise = rng.uniform(0, 4 * s)
        self.blur = rng.uniform(0.4, 1.0) if rng.random() < 0.3 * s else 0.0
        self.vignette = rng.uniform(0, 0.35 * s)
        self.seed = int(rng.integers(1 << 30))
        self._vig = {}

    def params(self) -> dict:
        return dict(gamma=self.gamma, wb=self.wb.tolist(), gain=self.gain, noise=self.noise, blur=self.blur,
                    vignette=self.vignette)

    def _maps(self, h, w):
        """Per-channel tone LUT (gain, white balance, gamma) and the vignette map, cached per image size."""
        if (h, w) not in self._vig:
            x = np.arange(256, dtype=np.float32)[:, None] / 255.0
            lut = (np.clip(x * self.wb[None] * self.gain, 0, 1) ** self.gamma * 255 + 0.5).astype(np.uint8)
            y, xx = np.mgrid[0:h, 0:w]
            r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2
            vig = (1 - self.vignette * np.clip(r2 / 2, 0, 1)).astype(np.float32)
            self._vig[(h, w)] = (lut.reshape(256, 1, 3), cv2.merge([vig] * 3))
        return self._vig[(h, w)]

    def __call__(self, img: np.ndarray, frame: int = 0, cam: int = 0) -> np.ndarray:
        lut, vig = self._maps(*img.shape[:2])
        x = cv2.LUT(img, lut)
        x = cv2.multiply(x, vig, dtype=cv2.CV_8U)
        if self.blur:
            x = cv2.GaussianBlur(x, (0, 0), self.blur)
        if self.noise:
            cv2.setRNGSeed(hash((self.seed, frame, cam)) & 0x7FFFFFFF)  # same noise for an image and its GT
            n = np.empty(x.shape, np.int16)
            cv2.randn(n, 0, self.noise)
            x = cv2.add(x, n, dtype=cv2.CV_8U)
        return x

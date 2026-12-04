"""Running background plate for a static camera (head cam).

Every frame, pixels not covered by the (dilated) robot mask overwrite the plate, so moved objects update
as soon as they are seen. Robot pixels are filled from the plate; pixels never seen without the robot
(e.g. the arm bases) are filled by `inpaint` once and cached until enough new pixels have been seen.
"""
from __future__ import annotations

import numpy as np

from embomask.fill.inpaint import pushpull_fill


class RunningPlate:
    def __init__(self, inpaint=pushpull_fill, refresh_frac: float = 0.002):
        self.inpaint, self.refresh_frac = inpaint, refresh_frac
        self.plate = self.seen = self._filled = None
        self._new = 0

    def reset(self):
        self.plate = self.seen = self._filled = None

    def update(self, img: np.ndarray, robot: np.ndarray):
        vis = ~robot
        if self.plate is None:
            self.plate = img.copy()
            self.seen = vis.copy()
            self._new = vis.sum()
        else:
            self._new += (vis & ~self.seen).sum()
            self.seen |= vis
        np.copyto(self.plate, img, where=vis[..., None])
        if self._filled is None or self._new > self.refresh_frac * vis.size:
            self._filled = self.inpaint(self.plate, ~self.seen) if (~self.seen).any() else self.plate.copy()
            self._new = 0
        else:
            np.copyto(self._filled, img, where=vis[..., None])

    def fill(self, img: np.ndarray, robot: np.ndarray) -> np.ndarray:
        out = img.copy()
        np.copyto(out, self._filled, where=robot[..., None])
        return out

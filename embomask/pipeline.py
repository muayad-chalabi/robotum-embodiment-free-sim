"""EmbodimentMasker: RGB + joint state + calibration -> embodiment-free RGB (same code for sim and real).

S1 FK prior (robot mask from forward kinematics through the calibrated fisheye lens)
S2 refine    v0: dilation; v1: learned refinement net
S3 fill      static cams: running background plate; moving (wrist) cams: inpainting
S4 overlay   canonical gripper at each TCP with the metric aperture
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from embomask.calib import RigCalibration
from embomask.fill.inpaint import pushpull_fill
from embomask.fill.plate import RunningPlate
from embomask.fk_prior import FKPrior
from embomask.overlay import VirtualGripper


class EmbodimentMasker:
    def __init__(self, calib, prior_scale: float = 0.375, dilate_px: int = 5, overlay: bool = True,
                 refine=None, inpaint=pushpull_fill, overlay_scale: float = 0.375, work_scale: float = 0.5):
        """work_scale < 1 resizes the input images first and runs every stage at that resolution
        (output at that resolution too); prior/overlay scales are relative to the full camera resolution."""
        self.calib = calib if isinstance(calib, RigCalibration) else RigCalibration.load(calib)
        self.work_scale = work_scale
        self.fk = FKPrior(self.calib, scale=prior_scale)
        dilate_px = max(1, round(dilate_px * work_scale)) if dilate_px else 0
        self.dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2) if dilate_px else None
        self.refine, self.inpaint = refine, inpaint
        self.static = {n for n, c in self.calib.cams.items() if c.arm is None}
        self.plates = {n: RunningPlate(inpaint) for n in self.static}
        self.vg = VirtualGripper({n: c.kb for n, c in self.calib.cams.items()}, scale=overlay_scale) if overlay else None

    def reset(self):
        for p in self.plates.values():
            p.reset()

    def masks(self, images: dict, state: np.ndarray, timings: dict) -> dict:
        t = time.perf_counter()
        prior = self.fk(state, cams=list(images))
        timings["s1_fk_prior"] = time.perf_counter() - t
        t = time.perf_counter()
        out = {}
        for n, img in images.items():
            H, W = img.shape[:2]
            if self.refine is not None:
                robot = self.refine(img, prior[n])
            else:
                robot = cv2.resize((prior[n] >= 3).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                if self.dilate is not None:
                    robot = cv2.dilate(robot, self.dilate)
            out[n] = robot.astype(bool)
        timings["s2_refine"] = time.perf_counter() - t
        return out

    def step(self, images: dict, state: np.ndarray) -> dict:
        """images: cam -> RGB uint8 (H, W, 3); state: native joint state (as in the dataset)."""
        timings = {}
        t0 = time.perf_counter()
        if self.work_scale != 1.0:
            images = {n: cv2.resize(im, None, fx=self.work_scale, fy=self.work_scale, interpolation=cv2.INTER_AREA)
                      for n, im in images.items()}
        robot = self.masks(images, state, timings)
        t = time.perf_counter()
        out = {}
        for n, img in images.items():
            if n in self.plates:
                self.plates[n].update(img, robot[n])
                out[n] = self.plates[n].fill(img, robot[n])
            else:
                out[n] = self.inpaint(img, robot[n])
        timings["s3_fill"] = time.perf_counter() - t
        t = time.perf_counter()
        if self.vg is not None:
            self.vg.set_pose(self.fk.tcp())
            for n in out:
                out[n], _ = self.vg.composite(out[n], n, self.fk.cam_pose(n))
        timings["s4_overlay"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - t0
        return dict(images=out, masks=robot, timings=timings)

    def close(self):
        self.fk.close()
        if self.vg is not None:
            self.vg.close()

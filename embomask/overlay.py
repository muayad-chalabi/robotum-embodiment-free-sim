"""S4: draw a canonical (embodiment-agnostic) two-finger gripper at each arm's TCP pose.

Geometry in the canonical TCP frame (x closing axis, y camera side, z approach): two fingers at
+-(aperture/2) along x, a palm behind them and a short wrist cylinder, the same for every robot.
Rendered through the real lens model, then alpha-composited onto the (robot-free) image.
"""
from __future__ import annotations

import cv2
import mujoco
import numpy as np

from robotum_sim.cameras.fisheye import FisheyeRig
from robotum_sim.scene.builder import SIDES

FINGER = (0.006, 0.010, 0.025)  # half sizes (x, y, z)
FINGER_Z = -0.005                # finger centre along the approach axis
PALM = (0.052, 0.015, 0.010)
PALM_Z = -0.04
WRIST_R, WRIST_HL, WRIST_Z = 0.018, 0.04, -0.09
TINT = {"left": [0.95, 0.55, 0.10, 1], "right": [0.10, 0.70, 0.85, 1]}
BODY_RGBA = [0.78, 0.78, 0.80, 1]


def _model():
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    w = spec.worldbody
    w.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.5, 0.5, 0.5], castshadow=False)
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    for s in SIDES:
        for k in ("f0", "f1"):
            b = w.add_body(name=f"{s}_{k}", mocap=True)
            b.add_geom(type=box, size=list(FINGER), rgba=TINT[s], contype=0, conaffinity=0)
        b = w.add_body(name=f"{s}_palm", mocap=True)
        b.add_geom(type=box, size=list(PALM), rgba=BODY_RGBA, contype=0, conaffinity=0)
        b.add_geom(type=cyl, size=[WRIST_R, WRIST_HL, 0], pos=[0, 0, WRIST_Z - PALM_Z], rgba=BODY_RGBA,
                   contype=0, conaffinity=0)
    w.add_camera(name="cam")
    m = spec.compile()
    m.vis.map.znear = 0.002 / m.stat.extent
    return m


class VirtualGripper:
    def __init__(self, cams: dict, scale: float = 1.0):
        """cams: name -> KBCamera (full-resolution lens models)."""
        self.m = _model()
        self.d = mujoco.MjData(self.m)
        self.rigs = {n: FisheyeRig(self.m, kb.scaled(scale) if scale != 1 else kb, oversample=1.0)
                     for n, kb in cams.items()}
        self.mocap = {self.m.body(i).name: self.m.body_mocapid[i] for i in range(self.m.nbody) if self.m.body_mocapid[i] >= 0}

    def set_pose(self, tcp: dict):
        """tcp: side -> (R, p, aperture)."""
        for s, (R, p, ap) in tcp.items():
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
            for k, sign in (("f0", -1), ("f1", 1)):
                i = self.mocap[f"{s}_{k}"]
                self.d.mocap_pos[i] = p + R[:, 0] * sign * (max(ap, 0) / 2 + FINGER[0]) + R[:, 2] * FINGER_Z
                self.d.mocap_quat[i] = q
            i = self.mocap[f"{s}_palm"]
            self.d.mocap_pos[i] = p + R[:, 2] * PALM_Z
            self.d.mocap_quat[i] = q
        mujoco.mj_kinematics(self.m, self.d)

    def render(self, name: str, pose):
        """-> (rgb uint8 HxWx3, alpha bool HxW) for camera `name` at pose (R_world_cv, t_world)."""
        # one pass: the overlay scene has no skybox (background renders black) and its geoms are always lit
        # (ambient 0.45), so alpha = any non-black pixel
        rgb = self.rigs[name].render(self.d, pose=pose)["rgb"]
        return rgb, rgb.max(-1) > 8

    def composite(self, img, name, pose):
        rgb, a = self.render(name, pose)
        H, W = img.shape[:2]
        if rgb.shape[:2] != (H, W):  # rendered at reduced scale
            rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_NEAREST)  # linear would blend in the black bg
            a = cv2.resize(a.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        out = img.copy()
        np.copyto(out, rgb, where=a[..., None])
        return out, a

    def close(self):
        for r in self.rigs.values():
            r.close()

"""S1: robot mask prior from joint states + calibration (forward kinematics, rendered through the real lens).

Output per camera: class map (background / left_arm / left_gripper / right_arm / right_gripper, ids as in
robotum_sim.scene.builder.CLASSES) at `scale` x the camera resolution, plus the canonical TCP poses.
"""
from __future__ import annotations

import mujoco
import numpy as np

from embomask.calib import RigCalibration
from robotum_sim.cameras.fisheye import FisheyeRig
from robotum_sim.scene.builder import ROBOT_GROUP, SIDES, build_scene, seg_to_class


class FKPrior:
    def __init__(self, calib: RigCalibration, scale: float = 0.5):
        self.calib = calib
        self.sc = build_scene(calib.rig_dict())
        self.robot = self.sc.robot
        m = self.sc.model
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[ROBOT_GROUP] = 1
        # masks need no anti-aliasing: render the pinhole canvas without oversampling
        self.rigs = {n: FisheyeRig(m, c.kb.scaled(scale) if scale != 1 else c.kb, oversample=1.0)
                     for n, c in calib.cams.items()}
        self.body = {n: m.body(f"{c.arm}/{c.body}").id for n, c in calib.cams.items() if c.arm is not None}

    def set_state(self, state: np.ndarray):
        self.sc.set_state(state, forward=False)
        mujoco.mj_kinematics(self.sc.model, self.sc.data)

    def cam_pose(self, name):
        c = self.calib.cams[name]
        if c.arm is None:
            return c.R, c.t
        d, b = self.sc.data, self.body[name]
        Rb = d.xmat[b].reshape(3, 3)
        return Rb @ c.R, Rb @ c.t + d.xpos[b]

    def tcp(self):
        """side -> (R, p, aperture [m]) of the canonical TCP for the current state."""
        x = self.sc.get_state()
        n = len(self.robot.arm_joints)
        out = {}
        for k, s in enumerate(SIDES):
            R, p = self.sc.tcp_pose(s)
            out[s] = (R, p, float(self.robot.aperture(x[k * (n + 1) + n])))
        return out

    def __call__(self, state: np.ndarray, cams=None) -> dict:
        self.set_state(state)
        out = {}
        for n in cams or self.rigs:
            o = self.rigs[n].render(self.sc.data, pose=self.cam_pose(n), seg=True, rgb=False, scene_option=self.opt)
            out[n] = seg_to_class(self.sc, o["seg"])
        return out

    def close(self):
        for r in self.rigs.values():
            r.close()

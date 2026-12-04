"""Render all rig cameras as KB fisheye images with ground-truth passes.

Passes per camera: rgb, seg (class map, see builder.CLASSES), depth (ray distance, m) and robot_free
(rgb with the robot's visual geoms hidden: the exact inpainting target, incl. no robot shadows).
"""
from __future__ import annotations

import mujoco
import numpy as np

from robotum_sim.cameras.fisheye import FisheyeRig
from robotum_sim.scene.builder import ROBOT_GROUP, seg_to_class


class SceneRenderer:
    def __init__(self, scene, cams=None, scale: float = 1.0):
        self.scene = scene
        self.names = cams or list(scene.cams)
        self.rigs = {n: FisheyeRig(scene.model, scene.cams[n].kb.scaled(scale) if scale != 1 else scene.cams[n].kb)
                     for n in self.names}
        self.opt_free = mujoco.MjvOption()
        self.opt_free.geomgroup[ROBOT_GROUP] = 0

    def render(self, seg=True, depth=False, robot_free=False) -> dict:
        d = self.scene.data
        out = {}
        for n in self.names:
            cid = self.scene.cams[n].cam_id
            o = self.rigs[n].render(d, cam_id=cid, seg=seg, depth=depth)
            if seg:
                o["seg"] = seg_to_class(self.scene, o["seg"])
            if robot_free:
                o["robot_free"] = self.rigs[n].render(d, cam_id=cid, scene_option=self.opt_free)["rgb"]
            out[n] = o
        return out

    def close(self):
        for r in self.rigs.values():
            r.close()

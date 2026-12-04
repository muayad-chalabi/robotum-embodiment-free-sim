"""Rig calibration file: what a real calibration provides (intrinsics + extrinsics), written per sim episode.

Format (yaml):
  robot: dk1 | so101
  arms:    {left: {pos: [3], quat: [4]}, right: ...}            # T_world_base (MuJoCo quat wxyz)
  cameras:
    head:       {intrinsics: {KB dict}, R_world_cv: [3x3], t_world: [3]}
    left_wrist: {intrinsics: {...}, arm: left, body: <robot body>, R_body_cv: [3x3], t_body: [3]}
embomask reads the same file for real data, so sim and real share one code path.
"""
from __future__ import annotations

import mujoco
import numpy as np
import yaml

from robotum_sim.cameras.fisheye import CV2MJ
from robotum_sim.scene.builder import SIDES


def scene_calibration(scene) -> dict:
    m, d = scene.model, scene.data
    mujoco.mj_forward(m, d)
    out = dict(robot=scene.robot.name, rig=scene.rig["name"], arms={}, cameras={})
    for s in SIDES:
        b = scene.arms[s].base_body
        out["arms"][s] = dict(pos=d.xpos[b].round(6).tolist(), quat=d.xquat[b].round(6).tolist())
    for n, c in scene.cams.items():
        R_w = d.cam_xmat[c.cam_id].reshape(3, 3) @ CV2MJ
        t_w = d.cam_xpos[c.cam_id]
        e = dict(intrinsics=c.kb.to_dict())
        if c.arm is None:
            e.update(R_world_cv=R_w.round(8).tolist(), t_world=t_w.round(6).tolist())
        else:
            body = m.cam_bodyid[c.cam_id]
            Rb, tb = d.xmat[body].reshape(3, 3), d.xpos[body]
            e.update(arm=c.arm, body=m.body(body).name.split("/", 1)[1],
                     R_body_cv=(Rb.T @ R_w).round(8).tolist(), t_body=(Rb.T @ (t_w - tb)).round(6).tolist())
        out["cameras"][n] = e
    return out


def save_calibration(calib: dict, path):
    with open(path, "w") as f:
        yaml.safe_dump(calib, f, sort_keys=False, default_flow_style=None)


def load_calibration(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

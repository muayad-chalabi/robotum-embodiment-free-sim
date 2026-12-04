"""Per-episode domain randomisation on the compiled model (no recompile): colours, lights, camera poses.

Object sizes/colours are randomised by the tasks themselves when the scene is built.
"""
from __future__ import annotations

import mujoco
import numpy as np

from robotum_sim.control.traj import axis_angle

TABLE_COLORS = [[0.86, 0.86, 0.78], [0.92, 0.92, 0.92], [0.62, 0.45, 0.30], [0.55, 0.55, 0.55],
                [0.75, 0.80, 0.85], [0.35, 0.35, 0.38], [0.80, 0.72, 0.55]]


def _jitter_quat(q, rng, max_deg):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    Rn = axis_angle(axis, np.radians(rng.uniform(-max_deg, max_deg))) @ R.reshape(3, 3)
    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, Rn.ravel())
    return out


def randomize(scene, rng, strength: float = 1.0, cam_jitter: bool = True) -> dict:
    """Randomise appearance and camera placement in place. Returns the sampled parameters."""
    m = scene.model
    p = {}
    s = strength

    def mat(name):
        return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, name)

    base = np.array(TABLE_COLORS[rng.integers(len(TABLE_COLORS))])
    m.mat_rgba[mat("mat_table"), :3] = np.clip(base * rng.uniform(1 - 0.1 * s, 1 + 0.1 * s, 3), 0, 1)
    m.mat_rgba[mat("mat_wall"), :3] = np.clip(rng.uniform(0.25, 0.85) * rng.uniform(0.9, 1.1, 3), 0, 1)
    m.mat_rgba[mat("mat_floor"), :3] = rng.uniform(0.15, 0.6) * rng.uniform(0.85, 1.15, 3)
    m.mat_specular[mat("mat_table")] = rng.uniform(0.0, 0.4 * s)
    p["table_rgb"] = m.mat_rgba[mat("mat_table"), :3].tolist()

    # robot materials: brightness jitter (the real arms differ in finish and exposure)
    k = rng.uniform(1 - 0.15 * s, 1 + 0.15 * s)
    for i in range(m.nmat):
        if m.material(i).name.startswith(("left/", "right/")):
            m.mat_rgba[i, :3] = np.clip(scene.base_mat_rgba[i, :3] * k, 0, 1)
    p["robot_brightness"] = float(k)

    # lights
    for name, (lo, hi) in {"key": (0.4, 0.95), "fill": (0.05, 0.5)}.items():
        lid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, name)
        tint = rng.uniform(1 - 0.12 * s, 1 + 0.12 * s, 3)
        m.light_diffuse[lid] = np.clip(rng.uniform(lo, hi) * tint, 0, 1)
        m.light_pos[lid] = scene.base_light_pos[lid] + rng.uniform(-0.6, 0.6, 3) * s * np.array([1, 1, 0.3])
        d = -m.light_pos[lid] + rng.uniform(-0.3, 0.3, 3)
        m.light_dir[lid] = d / np.linalg.norm(d)
    m.vis.headlight.ambient[:] = rng.uniform(0.1, 0.35)
    p["key_diffuse"] = m.light_diffuse[0].tolist()

    # cameras: head placement +-3 cm / +-3 deg, wrist mounts +-2 mm / +-1 deg
    if cam_jitter:
        for name, c in scene.cams.items():
            cid = c.cam_id
            dp, dr = (0.03, 3.0) if c.arm is None else (0.002, 1.0)
            m.cam_pos[cid] = scene.base_cam_pos[cid] + rng.uniform(-dp, dp, 3) * s
            m.cam_quat[cid] = _jitter_quat(scene.base_cam_quat[cid], rng, dr * s)
    mujoco.mj_forward(m, scene.data)
    return p

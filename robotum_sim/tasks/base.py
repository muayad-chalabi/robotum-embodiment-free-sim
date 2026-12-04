"""Task base: object creation (per episode, so sizes/colours can vary), placement and success."""
from __future__ import annotations

import mujoco
import numpy as np

COLORS = {"red": [0.8, 0.12, 0.1], "green": [0.1, 0.6, 0.15], "blue": [0.15, 0.45, 0.85],
          "yellow": [0.95, 0.8, 0.1], "orange": [0.95, 0.45, 0.05], "purple": [0.5, 0.2, 0.65]}


def add_free_body(spec, name, geoms, pos=(0, 0, 0.1)):
    """geoms: list of dicts for body.add_geom. Adds a free-floating body with these geoms."""
    b = spec.worldbody.add_body(name=name, pos=list(pos))
    b.add_freejoint(name=f"{name}_free")
    for g in geoms:
        g = dict(g)
        g.setdefault("group", 0)
        g.setdefault("condim", 4)
        g.setdefault("friction", [1.0, 0.01, 0.0005])
        g.setdefault("solref", [0.004, 1])
        b.add_geom(**g)
    return name


def set_free_pose(scene, name, pos, yaw=0.0, R=None):
    m, d = scene.model, scene.data
    j = m.joint(f"{name}_free")
    q = np.zeros(4)
    if R is None:
        q[:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    else:
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    d.qpos[j.qposadr[0]:j.qposadr[0] + 7] = np.concatenate([pos, q])
    d.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0


def yaw_of(R) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def sample_positions(rng, n, xr, yr, min_dist, tries=200):
    for _ in range(tries):
        p = np.stack([rng.uniform(*xr, n), rng.uniform(*yr, n)], 1)
        d = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(n)
        if d.min() >= min_dist:
            return p
    raise RuntimeError("could not place objects")


class Task:
    name = "task"
    instruction = ""

    def __init__(self, rig, rng):
        self.rig, self.rng = rig, rng
        self.ws = rig["workspace"]

    def add_objects(self, spec, rig, rng) -> dict:
        raise NotImplementedError

    def reset(self, scene, rng):
        raise NotImplementedError

    def success(self, env) -> bool:
        raise NotImplementedError

    def expert(self, env, rng):
        raise NotImplementedError

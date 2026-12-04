"""Scripted bimanual experts as a sequence of time-synchronised segments.

A segment has a duration and, per arm, a target TCP pose and a closure. Targets may be callables,
which are evaluated at the start of the segment from the live (privileged) object poses, so the expert
re-plans at every phase boundary. Inside a segment the pose follows min-jerk + slerp from the pose
commanded at the segment start.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from robotum_sim.control.traj import axis_angle, interp_pose, min_jerk, topdown, wrap
from robotum_sim.scene.builder import SIDES

HOLD = None  # keep the previous target


@dataclass
class Segment:
    name: str
    duration: float
    pose: dict = field(default_factory=dict)     # side -> (R, p) | callable() -> (R, p) | HOLD
    closure: dict = field(default_factory=dict)  # side -> c | HOLD
    noise: bool = True                           # waypoint noise (off for precise grasp/place moves)


class ScriptedExpert:
    def __init__(self, env, rng, time_jitter=0.2, pos_noise=0.004):
        self.env, self.rng = env, rng
        self.time_jitter, self.pos_noise = time_jitter, pos_noise
        self.segments: list[Segment] = []
        self.robot = env.robot

    # ---------------------------------------------------------------- helpers
    def base_xy(self, side):
        return np.array(self.env.rig["arms"][side]["pos"][:2])

    def natural_yaw(self, side, p):
        """Yaw that points the TCP y axis (camera side) radially away from the arm base."""
        d = p[:2] - self.base_xy(side)
        return float(np.arctan2(-d[0], d[1]))

    def grasp_yaw(self, side, p, obj_yaw, sym=np.pi / 2):
        """Object-aligned yaw (closing axis along a face normal) closest to the natural yaw."""
        nat = self.natural_yaw(side, p)
        k = np.round(wrap(nat - obj_yaw) / sym)
        return float(obj_yaw + k * sym)

    def tilted(self, side, R, p, tilt):
        """Tilt the approach axis towards the arm base by `tilt` rad (helps 5-DOF arms reach)."""
        d = p[:2] - self.base_xy(side)
        axis = np.array([-d[1], d[0], 0.0]) / max(np.linalg.norm(d), 1e-6)
        return axis_angle(axis, -tilt) @ R

    def feasible(self, side, R, p, tilts=(0.0, 0.15, 0.3, 0.45, 0.6), tol=(0.004, 0.06), axis=None):
        """First tilt at which the IK reaches (R, p) within tolerance; falls back to the best one.
        Default: tilt the approach towards the arm base. With `axis` (world), roll about that axis instead
        (both signs), e.g. about a held object's own axis so the object's direction is preserved."""
        ik = self.env.ik
        q0 = ik.cfg.q.copy()
        best = None
        if axis is not None:
            tilts = [0.0] + [sg * t for t in tilts if t > 0 for sg in (1, -1)]
        for t in tilts:
            Rt = self.tilted(side, R, p, t) if axis is None else axis_angle(axis, t) @ R
            tgt = {side: (Rt, p)}
            for _ in range(6):
                ik.solve(tgt)
            e = ik.tcp_error(tgt)[side]
            if best is None or e[0] < best[1][0]:
                best = (Rt, e)
            ik.cfg.update(q0)
            if e[0] < tol[0] and e[1] < tol[1]:
                return Rt, p
        return best[0], p

    def topdown_at(self, side, p, yaw, width=None):
        """Top-down TCP pose over p; fixed-jaw grippers are shifted so the object meets the fixed jaw."""
        R = topdown(yaw)
        p = np.array(p, float)
        if width is not None:
            p = p + R[:, 0] * self.robot.grasp_shift(width)
        p[2] = max(p[2], self.robot.tip_depth + 0.003)  # keep the fingertips off the table
        return R, p

    # ---------------------------------------------------------------- execution
    def plan(self) -> list[Segment]:
        raise NotImplementedError

    def run(self, max_steps=None, on_step: Callable | None = None, on_obs: Callable | None = None):
        """Execute all segments. Every control step: on_obs(obs) before stepping (render images here, so
        they match the observed state), then on_step(obs, action, segment_name) after."""
        env = self.env
        self.segments = self.plan()
        cur = {s: env.tcp_pose(s) for s in SIDES}
        clos = {s: env.closure(env.scene.get_state()[k * (env.n_arm + 1) + env.n_arm]) for k, s in enumerate(SIDES)}
        steps = 0
        for seg in self.segments:
            start = dict(cur)
            goal = {}
            for s in SIDES:
                g = seg.pose.get(s, HOLD)
                if callable(g):
                    g = g()
                if g is not HOLD and seg.noise:
                    R, p = g
                    p = p + self.rng.normal(0, self.pos_noise, 3) * np.array([1, 1, 0.3])
                    g = (R, p)
                goal[s] = start[s] if g is HOLD else g
            c0 = dict(clos)
            c1 = {s: clos[s] if seg.closure.get(s, HOLD) is HOLD else seg.closure[s] for s in SIDES}
            T = seg.duration * (1 + self.rng.uniform(-self.time_jitter, self.time_jitter))
            n = max(1, int(round(T * 30)))
            for i in range(1, n + 1):
                s_ = min_jerk(i / n)
                tg = {s: interp_pose(start[s], goal[s], s_) for s in SIDES}
                cl = {s: c0[s] + (c1[s] - c0[s]) * min(1.0, 2 * i / n) for s in SIDES}
                obs = env.observe()
                if on_obs is not None:
                    on_obs(obs)
                act = env.step(tg, cl)
                if on_step is not None:
                    on_step(obs, act, seg.name)
                steps += 1
                if max_steps and steps >= max_steps:
                    return steps
            cur, clos = goal, c1
        return steps

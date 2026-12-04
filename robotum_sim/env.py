"""BimanualEnv: physics scene + task + IK, stepped at the dataset rate (30 Hz).

Actions are canonical TCP targets per arm (world = task frame) plus a closure value c in [0, 1]
(c = 1 - aperture / APERTURE_REF). IK turns them into native joint targets for the position actuators.
Every step returns both the native (joint) and the embodiment-agnostic (EE) state/action.
"""
from __future__ import annotations

import mujoco
import numpy as np

from robotum_sim.control.ik import BimanualIK
from robotum_sim.control.traj import topdown
from robotum_sim.robots import rot6d
from robotum_sim.scene.builder import SIDES, build_scene, load_rig

FPS = 30
SUBSTEPS = 16
APERTURE_REF = 0.08  # m; closure c = 1 - aperture / APERTURE_REF


class BimanualEnv:
    def __init__(self, rig, task_cls, seed: int = 0):
        self.rig = load_rig(rig) if not isinstance(rig, dict) else rig
        self.task_cls = task_cls
        self.ik = BimanualIK(self.rig, dt=1 / FPS)
        self.robot = self.ik.robot
        self.n_arm = len(self.robot.arm_joints)
        self.rng = np.random.default_rng(seed)
        self.home = self._home_state()
        self.scene = None

    # ------------------------------------------------------------------ setup
    def _home_state(self) -> np.ndarray:
        """Arms above their side of the workspace, top-down, gripper open."""
        seed = np.array((list(self.robot.seed_q) + [0.0]) * 2)
        self.ik.reset(seed)
        ws = self.rig["workspace"]
        z = min(0.12, ws.get("max_lift", 0.12))
        tgt = {s: (topdown(0.0), np.array([0.6 * ws["x"][k], ws["y"][0] - 0.02, z])) for k, s in enumerate(SIDES)}
        for _ in range(12):
            x = self.ik.solve(tgt, grip={s: 0.0 for s in SIDES})
        self.home_tcp = {s: self.ik.sc.tcp_pose(s) for s in SIDES}
        return x

    def reset(self, seed: int | None = None):
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        self.task = self.task_cls(self.rig, rng)
        self.scene = build_scene(self.rig, add_objects=self.task.add_objects, seed=int(rng.integers(1 << 31)))
        m = self.scene.model
        m.opt.timestep = 1 / (FPS * SUBSTEPS)
        home = self.home.copy()
        home[np.arange(len(home)) % (self.n_arm + 1) != self.n_arm] += rng.normal(0, 0.03, len(home) - 2)
        self.scene.set_state(home)
        self.task.reset(self.scene, rng)
        for _ in range(int(0.3 * FPS * SUBSTEPS)):  # let objects settle
            mujoco.mj_step(m, self.scene.data)
        self.ik.reset(self.scene.get_state())
        self.t = 0
        self.q_cmd = self.scene.get_state()
        return self.observe()

    # ------------------------------------------------------------------ io
    def closure(self, g: float) -> float:
        return float(np.clip(1 - self.robot.aperture(g) / APERTURE_REF, 0, 1))

    def g_from_closure(self, c: float) -> float:
        return float(np.clip(self.robot.g_for_aperture(APERTURE_REF * (1 - c)), 0, 1))

    def ee_vector(self, sc_or_ik, gs) -> np.ndarray:
        out = []
        for s in SIDES:
            R, p = sc_or_ik.tcp_pose(s)
            out += list(p) + list(rot6d(R)) + [self.closure(gs[s])]
        return np.array(out)

    def observe(self) -> dict:
        x = self.scene.get_state()
        gs = {s: x[k * (self.n_arm + 1) + self.n_arm] for k, s in enumerate(SIDES)}
        return dict(state=x, ee_state=self.ee_vector(self.scene, gs))

    def step(self, targets: dict, closure: dict) -> dict:
        """targets: side -> (R, p) canonical TCP target; closure: side -> c in [0, 1]."""
        grip = {s: self.g_from_closure(closure[s]) for s in SIDES}
        q = self.ik.solve(targets, grip=grip)
        self.q_cmd = q
        action = dict(action=q.copy(), action_ee=self.ee_vector(self.ik.sc, grip))
        self.scene.apply_action(q)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.scene.model, self.scene.data)
        self.t += 1
        return action

    def tcp_pose(self, side):
        return self.scene.tcp_pose(side)

    def body_pose(self, name):
        b = self.scene.objects[name]
        d = self.scene.data
        return d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy()

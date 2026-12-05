"""Bimanual bar lift: both arms grasp the ends of a bar and lift it together, keeping it level."""
from __future__ import annotations

import mujoco
import numpy as np

from robotum_sim.experts.base import ScriptedExpert, Segment
from robotum_sim.scene.builder import SIDES
from robotum_sim.tasks.base import COLORS, Task, add_free_body, set_free_pose, yaw_of


class BarLift(Task):
    name = "bar_lift"

    def __init__(self, rig, rng):
        super().__init__(rig, rng)
        self.length = rng.uniform(0.24, 0.30)
        self.width = rng.uniform(0.025, 0.035)
        self.mass = rng.uniform(0.12, 0.25)
        self.color = str(rng.choice(list(COLORS)))
        self.lift = rng.uniform(0.05, min(0.08, self.ws.get("max_lift", 0.1) - 0.02))
        self.instruction = f"lift the {self.color} bar with both hands"

    def add_objects(self, spec, rig, rng):
        h = self.width / 2
        return {"bar": add_free_body(spec, "bar", [dict(name="bar_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                                                         size=[self.length / 2, h, h], rgba=COLORS[self.color] + [1],
                                                         mass=self.mass)])}

    def reset(self, scene, rng):
        y0, y1 = self.ws["y"]
        self.rest_z = self.width / 2
        set_free_pose(scene, "bar", [rng.uniform(-0.02, 0.02), rng.uniform(y0, y1), self.rest_z + 0.001],
                      yaw=rng.uniform(-0.25, 0.25))

    def tilt(self, env):
        """Angle between the bar axis and the horizontal plane."""
        R, _ = env.body_pose("bar")
        return float(np.arcsin(np.clip(abs(R[2, 0]), 0, 1)))

    def success(self, env) -> bool:
        _, p = env.body_pose("bar")
        return bool(p[2] > self.rest_z + 0.04 and self.tilt(env) < np.radians(10))

    def stages(self, env) -> dict:
        _, p = env.body_pose("bar")
        return {"lifted_2cm": p[2] > self.rest_z + 0.02, "lifted_4cm": p[2] > self.rest_z + 0.04,
                "success": self.success(env)}

    def expert(self, env, rng):
        return LiftExpert(env, rng, self)


class LiftExpert(ScriptedExpert):
    def __init__(self, env, rng, task: BarLift):
        super().__init__(env, rng)
        self.task = task
        self.inset = rng.uniform(0.025, 0.04)  # grasp distance from each bar end

    def grasp_point(self, side, dz=0.0):
        def f():
            R, p = self.env.body_pose("bar")
            axis = R[:, 0] * (-1 if side == "left" else 1)
            q = p + axis * (self.task.length / 2 - self.inset) + [0, 0, dz]
            # closing axis across the bar (bar-local y), the 180° option closest to the natural yaw
            yaw = self.grasp_yaw(side, q, yaw_of(R) + np.pi / 2, sym=np.pi)
            Rt, pt = self.topdown_at(side, q, yaw, width=self.task.width)
            return self.feasible(side, Rt, pt)
        return f

    def shifted(self, side, dz):
        def f():
            R, p = self.env.tcp_pose(side)
            return self.feasible(side, R, p + [0, 0, dz])
        return f

    def plan(self):
        L, Rr, lift = "left", "right", self.task.lift
        both = lambda fn, *a: {L: fn(L, *a), Rr: fn(Rr, *a)}
        return [
            Segment("pregrasp", 1.5, both(self.grasp_point, 0.06), {L: 0.0, Rr: 0.0}),
            Segment("descend", 0.8, both(self.grasp_point), noise=False),
            Segment("close", 0.6, {}, {L: 1.0, Rr: 1.0}, noise=False),
            Segment("lift", 1.5, both(self.shifted, lift), noise=False),
            Segment("hold", 1.0, {}, noise=False),
        ]

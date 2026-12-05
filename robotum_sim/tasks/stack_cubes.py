"""Bimanual cube stacking: the left arm places cube A on the stack spot, the right arm stacks cube B on it."""
from __future__ import annotations

import mujoco
import numpy as np

from robotum_sim.control.traj import Rz
from robotum_sim.experts.base import HOLD, ScriptedExpert, Segment
from robotum_sim.scene.builder import SIDES
from robotum_sim.tasks.base import COLORS, Task, add_free_body, sample_positions, set_free_pose, yaw_of


class StackCubes(Task):
    name = "stack_cubes"

    def __init__(self, rig, rng):
        super().__init__(rig, rng)
        names = list(COLORS)
        cols = rng.choice(len(names), 3, replace=False)
        self.color = {k: names[c] for k, c in zip("ABC", cols)}
        self.size = {"A": rng.uniform(0.036, 0.045), "B": rng.uniform(0.03, 0.04), "C": rng.uniform(0.03, 0.045)}
        self.distractor = rng.random() < 0.5
        self.instruction = f"stack the {self.color['B']} cube on the {self.color['A']} cube"

    def add_objects(self, spec, rig, rng):
        out = {}
        for k in "ABC" if self.distractor else "AB":
            h = self.size[k] / 2
            out[k] = add_free_body(spec, f"cube_{k}", [dict(name=f"cube_{k}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, h],
                                                             rgba=COLORS[self.color[k]] + [1], mass=0.04)])
        return out

    def reset(self, scene, rng):
        (x0, x1), (y0, y1) = self.ws["x"], self.ws["y"]
        # cubes >= 20 cm apart: the DK-1 gripper rail is 16.6 cm wide, so both hands can grasp at once
        pa = np.array([rng.uniform(x0, x0 + 0.08), rng.uniform(y0, y1)])
        pb = np.array([rng.uniform(x1 - 0.08, x1), rng.uniform(y0, y1)])
        self.spot = np.array([rng.uniform(-0.02, 0.02), rng.uniform(y0, y1) * 0.5 + 0.5 * (y0 + y1) / 2])
        pos = {"A": pa, "B": pb}
        if self.distractor:  # somewhere away from the other cubes and the spot
            for _ in range(100):
                pc = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
                if min(np.linalg.norm(pc - q) for q in (pa, pb, self.spot)) > 0.07:
                    pos["C"] = pc
                    break
            else:
                pos["C"] = np.array([x0 - 0.1, y1 + 0.1])  # out of the way
        for k, p in pos.items():
            set_free_pose(scene, f"cube_{k}", [p[0], p[1], self.size[k] / 2 + 0.001], yaw=rng.uniform(-np.pi, np.pi))

    def success(self, env) -> bool:
        (_, pa), (_, pb) = env.body_pose("A"), env.body_pose("B")
        # B resting on A: right height and B's centre above A's top face
        on_top = (np.linalg.norm(pb[:2] - pa[:2]) < self.size["A"] / 2
                  and abs(pb[2] - (pa[2] + (self.size["A"] + self.size["B"]) / 2)) < 0.008)
        a_down = abs(pa[2] - self.size["A"] / 2) < 0.006
        released = all(np.linalg.norm(env.tcp_pose(s)[1] - pb) > 0.03 for s in SIDES)
        return bool(on_top and a_down and released)

    def stages(self, env) -> dict:
        """Progress predicates (evaluated every step; a stage counts once reached)."""
        (_, pa), (_, pb) = env.body_pose("A"), env.body_pose("B")
        return {"A_lifted": pa[2] > self.size["A"] / 2 + 0.02,
                "B_lifted": pb[2] > self.size["B"] / 2 + 0.02,
                "A_at_spot": bool(np.linalg.norm(pa[:2] - self.spot) < 0.03 and abs(pa[2] - self.size["A"] / 2) < 0.006),
                "success": self.success(env)}

    def expert(self, env, rng):
        return StackExpert(env, rng, self)


class StackExpert(ScriptedExpert):
    def __init__(self, env, rng, task: StackCubes):
        super().__init__(env, rng)
        self.task = task
        self.lift = min(0.08, env.rig["workspace"].get("max_lift", 0.1))

    def grasp(self, side, k, dz=0.0):
        def f():
            R, p = self.env.body_pose(k)
            yaw = self.grasp_yaw(side, p, yaw_of(R))
            Rt, pt = self.topdown_at(side, p + [0, 0, dz], yaw, width=self.task.size[k])
            return self.feasible(side, Rt, pt)
        return f

    def above(self, side, z):
        """Current TCP moved straight up/down to height z."""
        def f():
            R, p = self.env.tcp_pose(side)
            return self.feasible(side, R, np.array([p[0], p[1], z]))
        return f

    def up(self, side, dz):
        """Straight up from the current TCP (after a release, so the fingers clear the object)."""
        def f():
            R, p = self.env.tcp_pose(side)
            return self.feasible(side, R, p + [0, 0, dz])
        return f

    def place_on(self, side, k_held, target_xy, z_obj, dz=0.0):
        """Move so that the held object's centre lands at (target_xy, z_obj + dz), yaw-aligned to cube A."""
        def f():
            Rt, pt = self.env.tcp_pose(side)
            Ro, po = self.env.body_pose(k_held)
            Ra, _ = self.env.body_pose("A")
            dyaw = (yaw_of(Ra) - yaw_of(Ro) + np.pi / 4) % (np.pi / 2) - np.pi / 4  # align faces (mod 90°)
            Rnew = Rz(dyaw) @ Rt
            off = Rz(dyaw) @ (pt - po)  # TCP relative to object centre, rotated with the hand
            tgt = np.array([*target_xy(), z_obj() + dz]) + off
            return self.feasible(side, Rnew, tgt)
        return f

    def wait_pose(self, side):
        """Hold the lifted object out at the side, away from the stack spot."""
        def f():
            R, p = self.env.tcp_pose(side)
            x = self.env.rig["workspace"]["x"][1 if side == "right" else 0]
            return self.feasible(side, R, np.array([x + (0.03 if side == "right" else -0.03), p[1], self.lift]))
        return f

    def home(self, side):
        return lambda: self.env.home_tcp[side]

    def plan(self):
        t, L, Rr = self.task, "left", "right"
        sa, sb = t.size["A"], t.size["B"]
        spot = lambda: t.spot
        a_xy = lambda: self.env.body_pose("A")[1][:2]
        a_top = lambda: self.env.body_pose("A")[1][2] + sa / 2
        return [
            Segment("pregrasp", 1.5, {L: self.grasp(L, "A", 0.06), Rr: self.grasp(Rr, "B", 0.06)}, {L: 0.0, Rr: 0.0}),
            Segment("descend", 0.8, {L: self.grasp(L, "A"), Rr: self.grasp(Rr, "B")}, noise=False),
            Segment("close", 0.5, {}, {L: 1.0, Rr: 1.0}, noise=False),
            Segment("lift", 0.6, {L: self.above(L, self.lift), Rr: self.above(Rr, self.lift)}),
            Segment("right_wait", 0.8, {Rr: self.wait_pose(Rr)}),
            Segment("left_to_spot", 1.2, {L: self.place_on(L, "A", spot, lambda: sa / 2, 0.05)}),
            Segment("left_place", 0.7, {L: self.place_on(L, "A", spot, lambda: sa / 2, 0.002)}, noise=False),
            Segment("left_settle", 0.25, {}),
            Segment("left_release", 0.4, {}, {L: 0.0}),
            Segment("left_up", 0.5, {L: self.up(L, 0.05)}, noise=False),
            Segment("left_retreat", 1.1, {L: self.wait_pose(L), Rr: self.place_on(Rr, "B", a_xy, lambda: a_top() + sb / 2, 0.04)}),
            Segment("right_place", 0.8, {Rr: self.place_on(Rr, "B", a_xy, lambda: a_top() + sb / 2, 0.002)}, noise=False),
            Segment("right_settle", 0.25, {}),
            Segment("right_release", 0.4, {}, {Rr: 0.0}),
            Segment("right_up", 0.5, {Rr: self.up(Rr, 0.05)}, noise=False),
            Segment("right_retreat", 0.8, {Rr: self.home(Rr)}),
            Segment("left_home", 0.8, {L: self.home(L)}),
        ]

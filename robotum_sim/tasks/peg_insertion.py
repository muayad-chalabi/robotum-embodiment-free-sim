"""Bimanual peg insertion: the left arm holds a square socket, the right arm inserts a peg into it mid-air.

Both lie on the table with their axes roughly along world x. The socket mouth is its +x end (facing
the right arm); the peg tip is its -x end.
"""
from __future__ import annotations

import mujoco
import numpy as np

from robotum_sim.control.traj import axis_angle, wrap
from robotum_sim.experts.base import ScriptedExpert, Segment
from robotum_sim.tasks.base import COLORS, Task, add_free_body, set_free_pose, yaw_of

OUTER, HOLE, SOCKET_LEN = 0.022, 0.0135, 0.06   # socket half-width, hole half-width (2.7 cm hole), length
PEG_HALF, PEG_LEN = 0.0100, 0.14                 # 2.0 cm cylinder -> 3.5 mm clearance per side
# The DK-1 gripper housing sticks out 8.7 cm on the wrist-camera side and 2.9 cm on the other. The left hand
# turns its camera side away from the peg; the right hand keeps its natural yaw (turning it away hits the
# joint-6 limit), so the peg is long and held at its back end to keep the hands >12 cm apart.
PEG_GRASP = PEG_LEN / 2 - 0.015  # grasp point from the peg centre, towards its back (+x) end
SOCKET_GRASP = -0.018            # grasp point from the socket centre, away from the mouth


def rot_between(a, b):
    """Smallest rotation taking unit vector a to unit vector b."""
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-9:
        return np.eye(3)
    return axis_angle(v / s, np.arctan2(s, c))


class PegInsertion(Task):
    name = "peg_insertion"

    def __init__(self, rig, rng):
        super().__init__(rig, rng)
        c = rng.choice(list(COLORS), 2, replace=False)
        self.socket_color, self.peg_color = str(c[0]), str(c[1])
        self.instruction = f"insert the {self.peg_color} peg into the {self.socket_color} socket"

    def add_objects(self, spec, rig, rng):
        wall = (OUTER - HOLE) / 2
        rgba = COLORS[self.socket_color] + [1]
        hl = SOCKET_LEN / 2
        walls = []
        for i, (pos, size) in enumerate([
                ([0, 0, HOLE + wall], [hl, OUTER, wall]), ([0, 0, -HOLE - wall], [hl, OUTER, wall]),
                ([0, HOLE + wall, 0], [hl, wall, HOLE]), ([0, -HOLE - wall, 0], [hl, wall, HOLE])]):
            walls.append(dict(name=f"socket_wall{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba,
                              mass=0.02, condim=6, friction=[1.2, 0.03, 0.002]))
        # cylinder (axis = body x) so the peg's roll about its axis doesn't matter in the square hole
        peg = [dict(name="peg_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[PEG_HALF, PEG_LEN / 2, 0],
                    quat=[np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0], rgba=COLORS[self.peg_color] + [1], mass=0.025,
                    condim=6, friction=[1.2, 0.03, 0.002])]  # torsional friction: small jaw patches let it pivot
        return {"socket": add_free_body(spec, "socket", walls), "peg": add_free_body(spec, "peg", peg)}

    def reset(self, scene, rng):
        (x0, x1), (y0, y1) = self.ws["x"], self.ws["y"]
        ym = (y0 + y1) / 2  # forward half: SO-101 can't reach the pregrasp height close to its base
        set_free_pose(scene, "socket", [rng.uniform(x0 + 0.01, x0 + 0.06), rng.uniform(ym, y1), OUTER + 0.001],
                      yaw=rng.uniform(-0.2, 0.2))
        set_free_pose(scene, "peg", [rng.uniform(x1 - 0.03, x1 + 0.01), rng.uniform(ym, y1), PEG_HALF + 0.001],
                      yaw=rng.uniform(-0.2, 0.2))

    def insertion(self, env):
        """(depth of the peg tip past the socket mouth [m], lateral offset of the tip [m]) in socket coords."""
        Rs, ps = env.body_pose("socket")
        Rp, pp = env.body_pose("peg")
        tip = pp - Rp[:, 0] * PEG_LEN / 2
        local = Rs.T @ (tip - ps)
        return float(SOCKET_LEN / 2 - local[0]), float(np.hypot(local[1], local[2]))

    def success(self, env) -> bool:
        depth, lat = self.insertion(env)
        return bool(depth > 0.02 and lat < HOLE)

    def stages(self, env) -> dict:
        (_, ps), (_, pp) = env.body_pose("socket"), env.body_pose("peg")
        depth, lat = self.insertion(env)
        return {"socket_lifted": ps[2] > OUTER + 0.02, "peg_lifted": pp[2] > PEG_HALF + 0.02,
                "tip_at_mouth": bool(depth > -0.02 and lat < 0.02), "success": self.success(env)}

    def expert(self, env, rng):
        return InsertExpert(env, rng, self)


class InsertExpert(ScriptedExpert):
    def __init__(self, env, rng, task: PegInsertion):
        super().__init__(env, rng)
        self.task = task
        ws = env.rig["workspace"]
        self.z_meet = min(0.075, ws.get("max_lift", 0.1) - 0.02)
        self.y_meet = rng.uniform(*ws["y"]) * 0.5
        self.x_mouth = rng.uniform(-0.03, 0.0)   # where the socket mouth ends up
        self.depth = rng.uniform(0.025, 0.03)
        # narrow fixed-jaw grippers (SO-101) have little torsional grip: hold the peg near its centre of mass.
        # The DK-1 needs the back grasp for housing clearance (see PEG_LEN note).
        self.peg_grasp = PEG_GRASP if env.robot.fixed_jaw_x is None else 0.02

    def grasp(self, side, name, along, width, dz=0.0):
        """Top-down grasp across the object at `along` metres from its centre (object-local x)."""
        def f():
            R, p = self.env.body_pose(name)
            q = p + R[:, 0] * along + [0, 0, dz]
            # closing axis across the object, camera side (TCP y) towards -x for both hands: away from the
            # peg for the left hand; for the right hand the +x option is past the DK-1 joint-6 limit and
            # unreachable for the 5-DOF SO-101 (see the PEG_LEN note for the resulting clearance)
            yaw = wrap(yaw_of(R) + np.pi / 2)
            if -np.sin(yaw) > 0:  # TCP y has a +x component -> flip
                yaw = wrap(yaw + np.pi)
            Rt, pt = self.topdown_at(side, q, yaw, width=width)
            return self.feasible(side, Rt, pt)
        return f

    def up(self, side, z):
        def f():
            R, p = self.env.tcp_pose(side)
            return self.feasible(side, R, np.array([p[0], p[1], z]))
        return f

    def place_object(self, side, name, R_target_fn, p_target_fn):
        """TCP pose that brings the held object to (R_target, p_target), keeping the in-hand transform."""
        def f():
            Rt, pt = self.env.tcp_pose(side)
            Ro, po = self.env.body_pose(name)
            R_o_t, p_o_t = Ro.T @ Rt, Ro.T @ (pt - po)  # TCP in object frame
            Rg, pg = R_target_fn(Ro, po), p_target_fn()
            return self.feasible(side, Rg @ R_o_t, pg + Rg @ p_o_t, axis=Rg[:, 0])
        return f

    def socket_target(self):
        """Socket axis along world x, mouth at (x_mouth, y_meet, z_meet)."""
        R_fn = lambda Ro, po: rot_between(Ro[:, 0], np.array([1.0, 0, 0])) @ Ro
        p_fn = lambda: np.array([self.x_mouth - SOCKET_LEN / 2, self.y_meet, self.z_meet])
        return R_fn, p_fn

    def peg_target(self, standoff, planned=False):
        """Peg coaxial with the socket, tip `standoff` metres outside the mouth (negative = inside).
        planned=True uses the socket's *target* pose (while it is still moving), else its live pose."""
        def socket_pose():
            if planned:
                return np.eye(3), np.array([self.x_mouth - SOCKET_LEN / 2, self.y_meet, self.z_meet])
            return self.env.body_pose("socket")

        def R_fn(Ro, po):
            return rot_between(Ro[:, 0], socket_pose()[0][:, 0]) @ Ro

        def p_fn():
            Rs, ps = socket_pose()
            mouth = ps + Rs[:, 0] * SOCKET_LEN / 2
            return mouth + Rs[:, 0] * (standoff + PEG_LEN / 2)
        return R_fn, p_fn

    def push_in(self, side, depth):
        """Pure translation (no rotation) that centres the peg tip on the socket axis and pushes it to `depth`."""
        def f():
            Rt, pt = self.env.tcp_pose(side)
            Rs, ps = self.env.body_pose("socket")
            Rp, pp = self.env.body_pose("peg")
            tip = Rs.T @ (pp - Rp[:, 0] * PEG_LEN / 2 - ps)  # tip in socket coords; mouth at x = +L/2
            move = Rs @ np.array([SOCKET_LEN / 2 - depth - tip[0], -tip[1], -tip[2]])
            return Rt, pt + move
        return f

    def plan(self):
        L, Rr = "left", "right"
        sw, pw = 2 * OUTER, 2 * PEG_HALF
        s_R, s_p = self.socket_target()
        return [
            Segment("pregrasp", 1.5, {L: self.grasp(L, "socket", SOCKET_GRASP, sw, 0.05),
                                      Rr: self.grasp(Rr, "peg", self.peg_grasp, pw, 0.05)}, {L: 0.0, Rr: 0.0}),
            Segment("descend", 0.8, {L: self.grasp(L, "socket", SOCKET_GRASP, sw),
                                     Rr: self.grasp(Rr, "peg", self.peg_grasp, pw)}, noise=False),
            Segment("close", 0.6, {}, {L: 1.0, Rr: 1.0}, noise=False),
            Segment("lift", 0.8, {L: self.up(L, self.z_meet), Rr: self.up(Rr, self.z_meet)}),
            Segment("present", 2.0, {L: self.place_object(L, "socket", s_R, s_p),
                                     Rr: self.place_object(Rr, "peg", *self.peg_target(0.06, planned=True))}),
            Segment("align", 1.0, {Rr: self.place_object(Rr, "peg", *self.peg_target(0.012))}, noise=False),
            Segment("insert", 1.2, {Rr: self.push_in(Rr, self.depth)}, noise=False),
            Segment("hold", 0.6, {}, noise=False),
        ]

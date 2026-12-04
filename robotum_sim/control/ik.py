"""Two-arm differential IK (mink) on a robot-only copy of the rig.

The IK model has the same arm base poses as the physics scene but no task objects, so its qpos holds
only robot joints. It tracks the *commanded* joint configuration (warm start from the last solution).
"""
from __future__ import annotations

import mink
import mujoco
import numpy as np

from robotum_sim.scene.builder import SIDES, build_scene


class BimanualIK:
    def __init__(self, rig: dict, dt: float = 1 / 30, orientation_cost: float | None = None, iters: int = 8):
        self.sc = build_scene(rig)  # no objects
        m = self.sc.model
        self.robot = self.sc.robot
        self.dt, self.iters = dt, iters
        n_arm = len(self.robot.arm_joints)
        if orientation_cost is None:  # 5-DOF arms can't hit every orientation: favour position
            orientation_cost = 1.0 if n_arm >= 6 else 0.1
        self.cfg = mink.Configuration(m)
        self.tasks = {s: mink.FrameTask(f"{s}/tcp_canon", "site", position_cost=1.0,
                                        orientation_cost=orientation_cost, lm_damping=1e-3) for s in SIDES}
        self.posture = mink.PostureTask(m, cost=1e-3)
        grip_dofs = [m.jnt_dofadr[m.joint(f"{s}/{j}").id] for s in SIDES for j in self.robot.gripper_joints]
        self.freeze = mink.DofFreezingTask(m, dof_indices=grip_dofs)
        limits = [mink.ConfigurationLimit(m)]
        vmax = {f"{s}/{j}": np.pi for s in SIDES for j in self.robot.arm_joints}
        limits.append(mink.VelocityLimit(m, vmax))
        col = self._collision_pairs(m)
        if col:
            limits.append(mink.CollisionAvoidanceLimit(m, col, minimum_distance_from_collisions=0.01,
                                                       collision_detection_distance=0.05))
        self.limits = limits
        self.reset(self.sc.get_state())

    def _collision_pairs(self, m):
        """Arm-vs-arm pairs, and arm-links-vs-table pairs (the gripper must be allowed near the table)."""
        from robotum_sim.scene.builder import CLASSES

        def coll_geoms(side, gripper=True):
            out = []
            for g in range(m.ngeom):
                if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                    continue
                b = m.geom_bodyid[g]
                if b == self.sc.arms[side].base_body or not m.body(b).name.startswith(f"{side}/"):
                    continue
                if gripper or self.sc.geom_class[g] != CLASSES.index(f"{side}_gripper"):
                    out.append(g)
            return out
        table = [m.geom("table_top").id]
        return [(coll_geoms("left"), coll_geoms("right")),
                (coll_geoms("left", False), table), (coll_geoms("right", False), table)]

    def reset(self, state: np.ndarray):
        self.sc.set_state(state)
        self.cfg.update(self.sc.data.qpos.copy())
        self.posture.set_target_from_configuration(self.cfg)

    def solve(self, targets: dict, grip: dict | None = None) -> np.ndarray:
        """targets: side -> (R_world, p_world) of the canonical TCP. Returns the native joint state."""
        for s, (R, p) in targets.items():
            self.tasks[s].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), p))
        tasks = [self.tasks[s] for s in targets] + [self.posture]
        for _ in range(self.iters):
            v = mink.solve_ik(self.cfg, tasks, self.dt / self.iters * 4, "daqp", damping=1e-3,
                              limits=self.limits, constraints=[self.freeze])
            self.cfg.integrate_inplace(v, self.dt / self.iters * 4)
        self.sc.data.qpos[:] = self.cfg.q
        mujoco.mj_kinematics(self.sc.model, self.sc.data)
        x = self.sc.get_state()
        if grip is not None:
            n = len(self.robot.arm_joints)
            for k, s in enumerate(SIDES):
                x[k * (n + 1) + n] = grip[s]
        return x

    def tcp_error(self, targets: dict):
        """Position [m] and orientation [rad] error of the current IK solution."""
        out = {}
        for s, (R, p) in targets.items():
            Rc, pc = self.sc.tcp_pose(s)
            ang = np.arccos(np.clip((np.trace(R.T @ Rc) - 1) / 2, -1, 1))
            out[s] = (float(np.linalg.norm(pc - p)), float(ang))
        return out

"""Robot descriptions shared by the sim (robotum_sim) and the masking pipeline (embomask).

Canonical TCP frame (identical meaning for every embodiment):
  z = approach direction (out of the gripper), x = closing axis, y = towards the wrist camera.
  The origin is the grasp centre between the fingers.
Gripper state `g` is normalised: 0 = open, 1 = closed (the real DK-1 convention).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@dataclass
class RobotModel:
    name: str
    mjcf: Path
    base_body: str
    arm_joints: list[str]          # in native state order
    gripper_joints: list[str]      # all joints moved by the gripper
    arm_actuators: list[str]
    gripper_actuator: str
    tcp_body: str                  # body the canonical TCP site is attached to
    tcp_pos: tuple                 # TCP origin in tcp_body frame
    tcp_R: np.ndarray              # columns = TCP x, y, z axes in tcp_body frame
    wrist_camera: str
    state_names: list[str]         # LeRobot names per arm, without the left_/right_ prefix
    gripper_bodies: list[str]      # bodies labelled "gripper" (rest of the arm is "arm")
    seed_q: tuple = ()             # IK seed for the arm joints (elbow-up, gripper over the table)
    # grasp: fixed-jaw grippers must offset the TCP so the object touches the fixed jaw
    fixed_jaw_x: float | None = None  # fixed-jaw inner face along TCP x [m]; None = symmetric gripper
    tip_depth: float = 0.02        # fingertip distance beyond the TCP along the approach axis [m]
    # gripper mapping, g in [0, 1]
    g_open: float = 0.0
    g_closed: float = 1.0
    aperture_lut: tuple = field(default=((0.0, 1.0), (0.08, 0.0)))  # (g samples, aperture [m] samples)

    def gripper_qpos(self, g: float) -> np.ndarray:
        """Joint positions of all gripper joints for normalised state g (kinematic posing)."""
        raise NotImplementedError

    def gripper_ctrl(self, g: float) -> float:
        raise NotImplementedError

    def gripper_from_qpos(self, q: np.ndarray) -> float:
        raise NotImplementedError

    def aperture(self, g) -> np.ndarray:
        gs, ap = self.aperture_lut
        return np.interp(g, gs, ap)

    def g_for_aperture(self, a) -> np.ndarray:
        gs, ap = self.aperture_lut
        order = np.argsort(ap)
        return np.interp(a, np.asarray(ap)[order], np.asarray(gs)[order])

    def grasp_shift(self, width: float, clearance: float = 0.006) -> float:
        """Shift of the TCP along its x axis (closing axis) so an object of `width` is grasped cleanly:
        the fixed jaw descends `clearance` away from the object face, the moving jaw then pushes it over."""
        return 0.0 if self.fixed_jaw_x is None else -(self.fixed_jaw_x - width / 2 - clearance)

    def load_spec(self) -> mujoco.MjSpec:
        spec = mujoco.MjSpec.from_file(str(self.mjcf))
        body = spec.body(self.tcp_body)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(self.tcp_R).ravel())
        body.add_site(name="tcp_canon", pos=list(self.tcp_pos), quat=list(quat), size=[0.005] * 3,
                      group=5, rgba=[1, 0, 0, 1])
        return spec


def rot6d(R: np.ndarray) -> np.ndarray:
    """First two columns of a rotation matrix (Zhou et al. 2019), flattened column-major."""
    return np.concatenate([R[:, 0], R[:, 1]])


def rot_from_6d(v: np.ndarray) -> np.ndarray:
    a, b = v[:3], v[3:6]
    x = a / np.linalg.norm(a)
    b = b - x * (x @ b)
    y = b / np.linalg.norm(b)
    return np.stack([x, y, np.cross(x, y)], 1)

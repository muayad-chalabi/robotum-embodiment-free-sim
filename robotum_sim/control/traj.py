"""Pose interpolation helpers (min-jerk position + slerp orientation) and canonical grasp frames."""
from __future__ import annotations

import mujoco
import numpy as np

# Canonical top-down TCP orientation at yaw 0: approach down (-z), camera side forward (+y), closing along x.
R_TOPDOWN = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], float)


def Rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def axis_angle(axis, ang) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), ang)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def topdown(yaw: float) -> np.ndarray:
    return Rz(yaw) @ R_TOPDOWN


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def slerp(R0, R1, s) -> np.ndarray:
    q0, q1 = _quat(R0), _quat(R1)
    if q0 @ q1 < 0:
        q1 = -q1
    d = np.clip(q0 @ q1, -1, 1)
    th = np.arccos(d)
    q = q0 if th < 1e-6 else (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q / np.linalg.norm(q))
    return R.reshape(3, 3)


def interp_pose(a, b, s):
    """a, b: (R, p). s in [0, 1] (already shaped)."""
    return slerp(a[0], b[0], s), a[1] + (b[1] - a[1]) * s

"""SO-101 (MuJoCo Menagerie robotstudio_so101, Apache-2.0)."""
from functools import cached_property

import mujoco
import numpy as np

from .base import ASSETS, RobotModel

G_OPEN_RAD, G_CLOSED_RAD = 0.9, -0.17  # jaw angle at g = 0 / g = 1
FIXED_JAW_Z = -0.017  # inner surface of the fixed jaw along the gripperframe z axis


class SO101(RobotModel):
    def g_to_rad(self, g):
        return G_OPEN_RAD + np.asarray(g) * (G_CLOSED_RAD - G_OPEN_RAD)

    def gripper_qpos(self, g):
        return np.array([self.g_to_rad(g)])

    def gripper_ctrl(self, g):
        return float(self.g_to_rad(g))

    def gripper_from_qpos(self, q):
        return float((q[0] - G_OPEN_RAD) / (G_CLOSED_RAD - G_OPEN_RAD))

    @cached_property
    def _lut(self):
        """Aperture vs g, measured from the MJCF: mid-jaw point of the moving jaw to the fixed jaw."""
        m = mujoco.MjModel.from_xml_path(str(self.mjcf))
        d = mujoco.MjData(m)
        gs = np.linspace(0, 1, 21)
        ap = []
        for g in gs:
            d.qpos[m.joint("gripper").qposadr[0]] = self.g_to_rad(g)
            mujoco.mj_kinematics(m, d)
            s = d.site("gripperframe")
            p = s.xmat.reshape(3, 3).T @ (d.geom("moving_jaw_box3").xpos - s.xpos)
            ap.append(max(p[2] - FIXED_JAW_Z, 0.0))
        return gs, np.array(ap)

    @property
    def aperture_lut(self):
        return self._lut

    @aperture_lut.setter
    def aperture_lut(self, _):
        pass


SO101_MODEL = SO101(
    name="so101",
    mjcf=ASSETS / "so101/so101.xml",
    base_body="base",
    arm_joints=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
    gripper_joints=["gripper"],
    arm_actuators=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
    gripper_actuator="gripper",
    tcp_body="gripper",
    # gripperframe site (in body "gripper") is at pos (0.012, -0.000218, -0.098127), quat (1, 0, 1, 0);
    # tcp_pos/R below are expressed in the gripper body frame, see _gf_to_body().
    tcp_pos=(0.0, 0.0, 0.0),
    tcp_R=np.eye(3),
    wrist_camera="wrist_cam",
    seed_q=(0.0, -1.0, 1.0, 1.2, 0.0),
    fixed_jaw_x=0.020,
    tip_depth=0.018,
    state_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
    gripper_bodies=["gripper", "moving_jaw_so101_v1", "camera_mount"],
)


def _gf_to_body():
    """Express the canonical TCP (defined in gripperframe coords) in the 'gripper' body frame."""
    q = np.array([1.0, 0, 1, 0]) / np.sqrt(2)
    R_b_gf = np.zeros(9)
    mujoco.mju_quat2Mat(R_b_gf, q)
    R_b_gf = R_b_gf.reshape(3, 3)
    p_b_gf = np.array([0.012, -0.000218, -0.098127])
    # in gripperframe: TCP 1.8 cm behind the tip, ~2 cm off the fixed jaw; z=approach(+x_gf), y=camera(+y_gf), x=-z_gf
    p_gf = np.array([-0.018, 0.0, 0.003])
    R_gf_tcp = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    return tuple(p_b_gf + R_b_gf @ p_gf), R_b_gf @ R_gf_tcp


SO101_MODEL.tcp_pos, SO101_MODEL.tcp_R = _gf_to_body()

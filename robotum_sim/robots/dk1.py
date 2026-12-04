"""TRLC DK-1 follower (generated MJCF, see scripts/convert_dk1_urdf.py)."""
import numpy as np

from .base import ASSETS, RobotModel

FINGER_TRAVEL = 0.041  # m per finger at g = 1 (matches the real driver: 4.7 rad x 8.75 mm spur gear)
OPEN_APERTURE = 0.081  # m between the finger pads at g = 0


class DK1(RobotModel):
    def gripper_qpos(self, g):
        return np.array([-FINGER_TRAVEL * g, -FINGER_TRAVEL * g])

    def gripper_ctrl(self, g):
        return FINGER_TRAVEL * float(g)

    def gripper_from_qpos(self, q):
        return float(-np.mean(q) / FINGER_TRAVEL)


DK1_MODEL = DK1(
    name="dk1",
    mjcf=ASSETS / "dk1/dk1.xml",
    base_body="base_link",
    arm_joints=[f"joint_{i}" for i in range(1, 7)],
    gripper_joints=["gripper_left", "gripper_right"],
    arm_actuators=[f"act_joint_{i}" for i in range(1, 7)],
    gripper_actuator="act_gripper",
    tcp_body="link6-7",
    tcp_pos=(0.14, 0.0, 0.0),
    tcp_R=np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float),  # x=y_link, y=z_link (camera side), z=x_link
    wrist_camera="wrist",
    seed_q=(0.0, 1.0, 1.2, 0.3, 0.0, 0.0),
    state_names=[f"joint_{i}" for i in range(1, 7)] + ["gripper"],
    gripper_bodies=["link6-7", "finger_left", "finger_right", "wrist_cam_mount"],
    aperture_lut=((0.0, 1.0), (OPEN_APERTURE, OPEN_APERTURE - 2 * FINGER_TRAVEL)),
)

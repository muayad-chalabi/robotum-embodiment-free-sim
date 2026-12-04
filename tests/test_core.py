"""Fast checks of the core building blocks (run: MUJOCO_GL=egl pytest -q tests)."""
import numpy as np
import pytest

from robotum_sim.cameras.fisheye import KBCamera
from robotum_sim.cameras.calib import scene_calibration
from robotum_sim.robots import ROBOTS, rot6d, rot_from_6d
from robotum_sim.scene.builder import CLASSES, build_scene


def test_kb_roundtrip():
    cam = KBCamera.from_json("robotum_sim/assets/calib/calib_left_wrist.json")
    rays, valid = cam.rays()
    v, u = np.mgrid[0:cam.height, 0:cam.width]
    err = np.abs(cam.project(rays[valid]) - np.stack([u, v], -1)[valid]).max()
    assert valid.all() and err < 1e-6


def test_rot6d_roundtrip():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R = q * np.sign(np.linalg.det(q))
    assert np.allclose(rot_from_6d(rot6d(R)), R)


@pytest.mark.parametrize("robot", ["dk1", "so101"])
def test_aperture_monotonic(robot):
    r = ROBOTS[robot]
    a = r.aperture(np.linspace(0, 1, 11))
    assert np.all(np.diff(a) < 0) and a[0] > 0.06
    assert abs(r.g_for_aperture(r.aperture(0.3)) - 0.3) < 1e-3


@pytest.mark.parametrize("rig", ["dk1_common", "so101_common", "dk1_matched"])
def test_scene_builds_and_calib_roundtrip(rig):
    sc = build_scene(rig)
    assert sc.geom_class.max() == CLASSES.index("right_gripper")
    calib = scene_calibration(sc)
    from embomask.calib import RigCalibration
    rc = RigCalibration.load(calib)
    sc2 = build_scene(rc.rig_dict())  # robot-only scene from the calibration (as embomask does)
    sc2.set_state(sc.get_state())
    for s in ("left", "right"):
        assert np.allclose(sc.tcp_pose(s)[1], sc2.tcp_pose(s)[1], atol=1e-6)


@pytest.mark.parametrize("rig", ["dk1_common", "so101_common"])
def test_ik_reaches_workspace_centre(rig):
    from robotum_sim.control.ik import BimanualIK
    from robotum_sim.control.traj import topdown
    ik = BimanualIK(build_scene(rig).rig)
    robot = ik.robot
    ik.reset(np.array((list(robot.seed_q) + [0.0]) * 2))
    # +-12 cm: the DK-1 gripper rails (16.6 cm wide) would collide closer together
    tgt = {"left": (topdown(0.0), np.array([-0.12, 0.0, 0.05])), "right": (topdown(0.0), np.array([0.12, 0.0, 0.05]))}
    for _ in range(30):  # from a distant seed; each solve is velocity-limited
        ik.solve(tgt)
    for s, (dp, dr) in ik.tcp_error(tgt).items():
        assert dp < 0.005


def test_pushpull_fills():
    from embomask.fill.inpaint import pushpull_fill
    img = np.full((120, 160, 3), 200, np.uint8)
    m = np.zeros((120, 160), bool)
    m[40:80, 60:100] = True
    img[m] = 0
    out = pushpull_fill(img, m)
    assert np.abs(out[m].astype(int) - 200).max() < 3

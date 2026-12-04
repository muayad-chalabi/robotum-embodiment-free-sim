"""Run an embodiment-free ACT policy on a real bimanual robot (DK-1 or SO-101 via LeRobot), or dry-run it
on a recorded real dataset.

Pipeline per control step (target >= 10 Hz):
  robot.get_observation() -> 3 fisheye images + native joint state
  -> embomask (FK prior from the joint state + calibration, plate/inpaint fill, virtual gripper)
  -> ACT (embodiment-free images + canonical EE state) -> 20-D canonical TCP action
  -> IK of *this* robot (mink, robotum_sim.control.ik) -> native joint targets -> robot.send_action()

Requirements on the real rig: a calibration file in the calib.yaml format (head intrinsics/extrinsics, arm
base poses, wrist hand-eye; see robotum_sim/cameras/calib.py) whose world frame is the task frame used in
training (origin at the workspace centre on the table, x right from the head cam, y away from it, z up).

usage:
  # dry run on recorded real data (no robot): measures the full pipeline rate, writes a side-by-side video
  python scripts/run_real.py --policy muacha/robotum-act-dk1-stack-cubes --calib work/calib_real_dk1.yaml \
      --dry-run ~/synthetic_views/data/dk1 --video out/real_dryrun.mp4
  # real robot (DK-1 bimanual through the trlc-dk1 LeRobot plugin)
  python scripts/run_real.py --policy ... --calib my_calib.yaml --robot.type bi_dk1_follower \
      --robot.left_arm_port /dev/ttyACM0 --robot.right_arm_port /dev/ttyACM1 --task "stack the red cube on the blue cube"
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eval_policy import CAMS, PolicyRunner, action_to_targets  # noqa: E402

from embomask.calib import RigCalibration  # noqa: E402
from embomask.data_io import LeRobotReader  # noqa: E402
from robotum_sim.control.ik import BimanualIK  # noqa: E402
from robotum_sim.env import APERTURE_REF  # noqa: E402
from robotum_sim.record.sidecar import write_video  # noqa: E402
from robotum_sim.robots import rot6d  # noqa: E402
from robotum_sim.scene.builder import SIDES  # noqa: E402


class RealController:
    """Canonical-action <-> native-joint glue for one robot, from its calibration."""

    def __init__(self, calib: RigCalibration, policy, fps: float):
        self.runner = PolicyRunner(policy, calib)
        self.ik = BimanualIK(calib.rig_dict(), dt=1 / fps)
        self.robot = self.ik.robot
        self.n = len(self.robot.arm_joints)

    def ee_state(self, state):
        """Canonical EE state (20-D) from the measured joint state (FK in the calibrated task frame)."""
        self.ik.sc.set_state(state)
        out = []
        for k, s in enumerate(SIDES):
            R, p = self.ik.sc.tcp_pose(s)
            ap = float(self.robot.aperture(state[k * (self.n + 1) + self.n]))
            out += list(p) + list(rot6d(R)) + [np.clip(1 - ap / APERTURE_REF, 0, 1)]
        return np.array(out)

    def reset(self, state):
        self.runner.reset()
        self.ik.reset(state)

    def step(self, images, state, task):
        a, ef = self.runner(images, state, self.ee_state(state), task)
        tg, cl = action_to_targets(a)
        grip = {s: float(np.clip(self.robot.g_for_aperture(APERTURE_REF * (1 - cl[s])), 0, 1)) for s in SIDES}
        q = self.ik.solve(tg, grip=grip)
        return q, ef


def dry_run(args, ctrl):
    R = LeRobotReader(args.dry_run)
    S = R.column()
    lo, hi = R.episode_bounds(args.episode)
    hi = min(hi, lo + args.max_steps)
    streams = {c: R.iter_frames(c) for c in CAMS}
    for _ in range(lo):
        for c in CAMS:
            next(streams[c])
    ctrl.reset(S[lo])
    frames, dt = [], []
    for i in range(lo, hi):
        imgs = {c: next(streams[c]) for c in CAMS}
        t0 = time.perf_counter()
        q, ef = ctrl.step(imgs, S[i], args.task)
        dt.append(time.perf_counter() - t0)
        if args.video and (i - lo) % 2 == 0:
            import cv2
            small = {c: cv2.resize(imgs[c], ef[c].shape[1::-1]) for c in CAMS}
            frames.append(np.vstack([np.hstack([small[c] for c in CAMS]), np.hstack([ef[c] for c in CAMS])]))
    d = np.array(dt[5:]) * 1000
    print(f"full pipeline (embomask + ACT + IK), {len(d)} steps: median {np.median(d):.1f} ms, p95 "
          f"{np.percentile(d, 95):.1f} ms -> {1000 / np.percentile(d, 95):.1f} Hz at p95")
    tm = ctrl.runner.timings[5:]
    print("median ms per stage:", {k: round(float(np.median([t[k] for t in tm])) * 1000, 1) for k in tm[0]})
    if args.video:
        write_video(args.video, frames, fps=15, crf=23)
        print("video:", args.video)


def real_run(args, ctrl, robot):
    names = [f"{s}_{n}.pos" for s in SIDES for n in ctrl.robot.state_names]
    robot.connect()
    try:
        obs = robot.get_observation()
        ctrl.reset(np.array([obs[k] for k in names]))
        period = 1 / args.fps
        for _ in range(args.max_steps):
            t0 = time.perf_counter()
            obs = robot.get_observation()
            state = np.array([obs[k] for k in names])
            q, _ = ctrl.step({c: obs[c] for c in CAMS}, state, args.task)
            robot.send_action({k: float(v) for k, v in zip(names, q)})
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    finally:
        robot.disconnect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="local pretrained_model dir or HF repo id")
    ap.add_argument("--calib", required=True, help="real rig calibration (calib.yaml format)")
    ap.add_argument("--task", default="", help="language instruction (ACT ignores it)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--dry-run", help="real LeRobot dataset to replay instead of a robot")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--video")
    ap.add_argument("--robot.type", dest="robot_type", default="bi_dk1_follower")
    ap.add_argument("--robot.left_arm_port", dest="left_port")
    ap.add_argument("--robot.right_arm_port", dest="right_port")
    args = ap.parse_args()
    ctrl = RealController(RigCalibration.load(args.calib), args.policy, args.fps)
    if args.dry_run:
        return dry_run(args, ctrl)
    from lerobot.robots import make_robot_from_config  # needs the robot plugin (e.g. trlc-dk1) installed
    from lerobot.robots.config import RobotConfig

    cfg = RobotConfig.get_choice_class(args.robot_type)(left_arm_port=args.left_port, right_arm_port=args.right_port)
    real_run(args, ctrl, make_robot_from_config(cfg))


if __name__ == "__main__":
    main()

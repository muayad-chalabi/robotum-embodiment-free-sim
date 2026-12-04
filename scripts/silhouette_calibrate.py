"""Coarse board-free calibration of a real bimanual rig from robot silhouettes.

Fits the head-camera pose and both arm-base poses so that the FK-rendered robot silhouette matches
the real robot over many frames. The real robot mask is |frame - per-episode median plate| plus dark
pixels, which is noisy (silver links on a white table are weak), so the result is a starting point
for the ChArUco calibration in the vault's Calibration Plan, not a replacement.

usage: python scripts/silhouette_calibrate.py --data ~/synthetic_views/data/dk1 --rig dk1_matched
"""
import argparse
import json
from pathlib import Path

import cma
import cv2
import mujoco
import numpy as np
import yaml

from embomask.data_io import LeRobotReader
from robotum_sim.cameras.fisheye import FisheyeRig
from robotum_sim.scene.builder import ROBOT_GROUP, SIDES, build_scene, load_rig, lookat_R

SCALE = 0.25  # render/compare at 160x120


def euler_R(rx, ry, rz):
    R = np.zeros(9)
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([rx, ry, rz]), "xyz")
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def real_masks(reader, cam, idx, every=6, thr=30):
    """Robot foreground masks from per-episode median plates."""
    out = {}
    eps = reader.df["episode_index"].values
    for e in np.unique(eps[idx]):
        lo, hi = reader.episode_bounds(int(e))
        fr = reader.frames(cam, range(lo, hi, every))
        plate = np.median(np.stack(list(fr.values())), 0).astype(np.int16)
        want = [i for i in idx if lo <= i < hi]
        fr.update(reader.frames(cam, want))
        for i in want:
            f = fr[i].astype(np.int16)
            diff = np.abs(f - plate).max(-1) > thr
            dark = f.max(-1) < 60
            m = (diff | (dark & (np.abs(f - plate).max(-1) > 15))).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            out[i] = cv2.resize(m, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA) > 0
    return out


class Fitter:
    # params: cam (x, y, z, rx, ry, rz), left base (x, y, yaw), right base (x, y, yaw), base z
    STEP = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.08, 0.05, 0.05, 0.08, 0.02])

    def __init__(self, rig, states, masks):
        self.sc = build_scene(rig)
        self.states, self.masks = states, masks
        self.keys = sorted(masks)
        m = self.sc.model
        self.kb = self.sc.cams["head"].kb.scaled(SCALE)
        self.fr = FisheyeRig(m, self.kb)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[ROBOT_GROUP] = 1
        self.base_ids = {s: self.sc.arms[s].base_body for s in SIDES}
        # world frame of each base = attach frame; body_pos of the base body is relative to world
        R0 = lookat_R(rig["cameras"]["head"]["pos"], rig["cameras"]["head"]["lookat"])
        self.R0 = R0
        self.x0 = np.zeros(13)
        self.x0[:3] = rig["cameras"]["head"]["pos"]
        for k, s in enumerate(SIDES):
            a = rig["arms"][s]
            self.x0[6 + 3 * k:9 + 3 * k] = [a["pos"][0], a["pos"][1], np.radians(a["yaw_deg"])]
        self.x0[12] = rig["arms"]["left"]["pos"][2]

    def apply(self, x):
        m = self.sc.model
        for k, s in enumerate(SIDES):
            bx, by, yaw = x[6 + 3 * k:9 + 3 * k]
            b = self.base_ids[s]
            m.body_pos[b] = [bx, by, x[12]]
            m.body_quat[b] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        R = self.R0 @ euler_R(*x[3:6])
        return R, x[:3]

    def render_mask(self, x, i):
        pose = self.apply(x)
        self.sc.set_state(self.states[i], forward=False)
        mujoco.mj_kinematics(self.sc.model, self.sc.data)
        o = self.fr.render(self.sc.data, pose=pose, seg=True, rgb=False, scene_option=self.opt)
        return o["seg"][..., 0] >= 0

    def loss(self, z):
        x = self.x0 + z * self.STEP
        inter = union = 0
        for i in self.keys:
            s = self.render_mask(x, i)
            r = self.masks[i]
            inter += (s & r).sum()
            union += (s | r).sum()
        return 1 - inter / max(union, 1)

    def fit(self, iters=250, popsize=16, seed=0):
        es = cma.CMAEvolutionStrategy(np.zeros(13), 1.0, dict(popsize=popsize, seed=seed, maxiter=iters, verbose=-9))
        while not es.stop():
            zs = es.ask()
            es.tell(zs, [self.loss(z) for z in zs])
            if es.countiter % 25 == 0:
                print(f"iter {es.countiter}: IoU {1 - es.result.fbest:.3f}", flush=True)
        return self.x0 + es.result.xbest * self.STEP, 1 - es.result.fbest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/synthetic_views/data/dk1")
    ap.add_argument("--rig", default="dk1_matched")
    ap.add_argument("--n", type=int, default=36, help="frames used for the fit")
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--out", default="work/calib_fit")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    R = LeRobotReader(args.data)
    S = R.column()
    # frames where the arms are well away from the rest pose, spread over all episodes
    moving = np.nonzero(np.abs(S - S[0]).max(1) > 0.5)[0]
    idx = moving[np.linspace(0, len(moving) - 1, args.n).astype(int)]
    masks = real_masks(R, "head", idx)
    rig = load_rig(args.rig)
    f = Fitter(rig, {i: S[i] for i in idx}, masks)
    print(f"initial IoU {1 - f.loss(np.zeros(13)):.3f} on {len(idx)} frames")
    x, iou = f.fit(args.iters)
    print(f"final IoU {iou:.3f}")

    # write the fitted rig
    Rc, t = f.apply(x)
    fitted = dict(rig)
    fitted["name"] = rig["name"]
    look = t + Rc[:, 2] * (t[2] / max(-Rc[2, 2], 1e-3))  # optical axis hits the table plane
    fitted["cameras"] = dict(rig["cameras"])
    fitted["cameras"]["head"] = dict(rig["cameras"]["head"], pos=[round(float(v), 4) for v in t],
                                     lookat=[round(float(v), 4) for v in look])
    fitted["arms"] = {s: dict(pos=[round(float(x[6 + 3 * k]), 4), round(float(x[7 + 3 * k]), 4), round(float(x[12]), 4)],
                              yaw_deg=round(float(np.degrees(x[8 + 3 * k])), 2)) for k, s in enumerate(SIDES)}
    # note: lookat cannot encode camera roll; keep the full rotation too
    fitted["cameras"]["head"]["R_world_cv"] = np.round(Rc, 6).tolist()
    (out / f"{rig['name']}_fit.yaml").write_text(yaml.safe_dump(fitted, sort_keys=False))
    json.dump(dict(iou=iou, x=x.tolist(), frames=idx.tolist()), open(out / "fit.json", "w"), indent=1)

    # overlay for a visual check
    fr = R.frames("head", idx[::6])
    tiles = []
    for i in idx[::6]:
        s = cv2.resize(f.render_mask(x, i).astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
        img = fr[i].copy()
        cnts, _ = cv2.findContours(s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, (255, 0, 255), 2)
        rm = cv2.resize(masks[i].astype(np.uint8) * 255, (640, 480), interpolation=cv2.INTER_NEAREST)
        tiles.append(np.hstack([img, np.dstack([rm] * 3)]))
    cv2.imwrite(str(out / "overlay.jpg"), cv2.resize(np.vstack(tiles)[..., ::-1], None, fx=0.5, fy=0.5))
    print("wrote", out)


if __name__ == "__main__":
    main()

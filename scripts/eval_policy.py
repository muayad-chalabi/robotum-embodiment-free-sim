"""Closed-loop evaluation of a policy-view ACT model in sim, on any embodiment.

For every test seed of the target dataset the episode's scene is recreated exactly (task sampling,
domain randomisation, camera post-FX). Each step: render the 3 fisheye cameras -> embomask (online, from
RGB + joint state + calibration only) -> ACT -> canonical TCP targets -> IK of the *target* robot.

usage: python scripts/eval_policy.py --policy out/models/act_dk1_stack_cubes --task stack_cubes \
           --rigs dk1_common so101_common --out out/eval/act_dk1_stack_cubes.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from embomask.pipeline import EmbodimentMasker
from robotum_sim.cameras.calib import scene_calibration
from robotum_sim.env import BimanualEnv
from robotum_sim.record.sidecar import write_video
from robotum_sim.render.multipass import SceneRenderer
from robotum_sim.render.postfx import PostFX
from robotum_sim.robots import rot_from_6d
from robotum_sim.scene.builder import SIDES
from robotum_sim.scene.randomize import randomize
from robotum_sim.tasks import TASKS

MAX_STEPS = {"stack_cubes": 480, "bar_lift": 260, "peg_insertion": 420}
CAMS = ["head", "left_wrist", "right_wrist"]


def load_policy(path, device="cuda", n_action_steps=None, temporal_ensemble=None):
    """n_action_steps: re-plan every k steps (default: as trained). temporal_ensemble: ACT temporal-ensembling
    coefficient (re-plans every step and averages overlapping chunks)."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(path)
    if temporal_ensemble is not None:
        cfg.temporal_ensemble_coeff, cfg.n_action_steps = temporal_ensemble, 1
    elif n_action_steps is not None:
        cfg.n_action_steps = n_action_steps
    policy = ACTPolicy.from_pretrained(path, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(path))
    return policy, pre, post


def test_seeds(dataset_root, n_test=10):
    """Seeds of the test-split episodes of a generated dataset (from the GT sidecar)."""
    root = Path(dataset_root)
    info = json.loads((root / "meta/info.json").read_text())
    a, b = map(int, info["splits"]["test"].split(":"))
    return [json.loads((root / f"sim/episode_{e:06d}/meta.json").read_text())["seed"] for e in range(a, b)][:n_test]


def action_to_targets(a):
    tg, cl = {}, {}
    for k, s in enumerate(SIDES):
        v = a[10 * k:10 * (k + 1)]
        tg[s] = (rot_from_6d(v[3:9]), v[:3].copy())
        cl[s] = float(np.clip(v[9], 0, 1))
    return tg, cl


class PolicyRunner:
    """embomask + ACT: images + joint state -> 20-D canonical action. Shared by sim eval and the real runner."""

    def __init__(self, policy_path, calib, size=(320, 240), device="cuda", n_action_steps=None, temporal_ensemble=None):
        self.policy, self.pre, self.post = load_policy(policy_path, device, n_action_steps, temporal_ensemble)
        self.em = EmbodimentMasker(calib)
        self.size = size
        self.timings = []

    def reset(self):
        self.policy.reset()
        self.em.reset()

    @torch.no_grad()
    def __call__(self, images: dict, state: np.ndarray, ee_state: np.ndarray, task: str):
        t0 = time.perf_counter()
        ef = self.em.step(images, state)
        t1 = time.perf_counter()
        def prep(im):  # embomask already works at the policy resolution (work_scale 0.5 -> 320x240)
            im = im if im.shape[1::-1] == tuple(self.size) else cv2.resize(im, self.size, interpolation=cv2.INTER_AREA)
            return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255
        obs = {f"observation.images.{c}": prep(ef["images"][c]) for c in CAMS}
        obs["observation.state"] = torch.from_numpy(ee_state.astype(np.float32))
        obs["task"] = task
        act = self.post(self.policy.select_action(self.pre(obs)))
        t2 = time.perf_counter()
        self.timings.append(dict(embomask=t1 - t0, policy=t2 - t1, **{k: v for k, v in ef["timings"].items()}))
        return act.squeeze(0).cpu().numpy().astype(np.float64), ef["images"]


def rollout(runner_factory, rig, task_name, seed, max_steps, video=None):
    env = BimanualEnv(rig, TASKS[task_name], seed=seed)
    env.reset(seed)
    rng = np.random.default_rng((seed, 7))  # same order of draws as scripts/gen_dataset.py
    randomize(env.scene, rng)
    fx = PostFX(rng)
    runner = runner_factory(scene_calibration(env.scene))
    runner.reset()
    ren = SceneRenderer(env.scene)
    frames, success, t_success, stages = [], False, None, {}
    for t in range(max_steps):
        r = ren.render(seg=False)
        imgs = {c: fx(r[c]["rgb"], env.t, k) for k, c in enumerate(CAMS)}
        obs = env.observe()
        a, ef = runner(imgs, obs["state"], obs["ee_state"], env.task.instruction)
        tg, cl = action_to_targets(a)
        env.step(tg, cl)
        if video is not None and t % 2 == 0:
            small = {c: cv2.resize(imgs[c], ef[c].shape[1::-1], interpolation=cv2.INTER_AREA) for c in CAMS}
            frames.append(np.vstack([np.hstack([small[c] for c in CAMS]), np.hstack([ef[c] for c in CAMS])]))
        for k, v in env.task.stages(env).items():  # a stage counts once it has been reached
            stages[k] = stages.get(k, False) or bool(v)
        if stages["success"]:
            success, t_success = True, t
            break
    ren.close()
    if video is not None and frames:
        write_video(video, frames, fps=15, crf=23)
    return dict(rig=rig, seed=seed, success=success, steps=t + 1, t_success=t_success, stages=stages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="pretrained_model dir or HF repo id")
    ap.add_argument("--task", required=True)
    ap.add_argument("--rigs", nargs="+", default=["dk1_common", "so101_common"])
    ap.add_argument("--data", default="out", help="dir with the generated <rig>_<task> datasets (test seeds)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--videos", type=int, default=1, help="save videos of the first N episodes per rig")
    ap.add_argument("--seeds", type=int, nargs="*", help="override the test seeds (debugging)")
    ap.add_argument("--n-action-steps", type=int, help="re-plan every k steps (default: as trained)")
    ap.add_argument("--temporal-ensemble", type=float, help="ACT temporal ensembling coefficient, e.g. 0.01")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    runner = {}

    def factory(calib):  # policy loaded once; embomask rebuilt per episode (calibration differs per episode)
        if "r" not in runner:
            runner["r"] = PolicyRunner(args.policy, calib, n_action_steps=args.n_action_steps,
                                       temporal_ensemble=args.temporal_ensemble)
        else:
            runner["r"].em.close()
            runner["r"].em = EmbodimentMasker(calib)
        return runner["r"]

    results = []
    for rig in args.rigs:
        seeds = args.seeds or test_seeds(Path(args.data) / f"{rig}_{args.task}", args.n)
        for i, seed in enumerate(seeds):
            vid = out.parent / f"{out.stem}_{rig}_seed{seed}.mp4" if i < args.videos else None
            t0 = time.time()
            res = rollout(factory, rig, args.task, seed, MAX_STEPS[args.task], vid)
            results.append(res)
            print(f"{rig} seed {seed}: {'SUCCESS' if res['success'] else 'fail'} ({res['steps']} steps, "
                  f"{time.time() - t0:.0f} s)", flush=True)
    tim = runner["r"].timings
    summary = {rig: float(np.mean([r["success"] for r in results if r["rig"] == rig])) for rig in args.rigs}
    stage_rates = {rig: {k: float(np.mean([r["stages"].get(k, False) for r in results if r["rig"] == rig]))
                         for k in results[0]["stages"]} for rig in args.rigs}
    timing = {k: float(np.median([t[k] for t in tim]) * 1000) for k in tim[0]}
    json.dump(dict(policy=str(args.policy), task=args.task, success_rate=summary, stage_rates=stage_rates,
                   timing_ms_median=timing, episodes=results), open(out, "w"), indent=1)
    print("success rate:", summary, "| stages:", stage_rates, "| median ms:", {k: round(v, 1) for k, v in timing.items()})


if __name__ == "__main__":
    main()

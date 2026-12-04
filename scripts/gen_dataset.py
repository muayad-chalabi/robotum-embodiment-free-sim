"""Generate a LeRobot v3 dataset of scripted bimanual demos with GT sidecar (seg, calib, robot-free, depth).

Only successful episodes are kept (failed ones are discarded from the LeRobot buffer).

usage: python scripts/gen_dataset.py --rig dk1_common --task stack_cubes --n 100 --out out/dk1_common_stack
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from robotum_sim.cameras.calib import scene_calibration
from robotum_sim.env import FPS, BimanualEnv
from robotum_sim.record.lerobot_writer import EpisodeWriter
from robotum_sim.record.sidecar import Sidecar
from robotum_sim.render.multipass import SceneRenderer
from robotum_sim.render.postfx import PostFX
from robotum_sim.scene.randomize import randomize
from robotum_sim.tasks import TASKS

MIN_FREE_GB = 5.0


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", default="dk1_common")
    ap.add_argument("--task", default="stack_cubes")
    ap.add_argument("--n", type=int, default=10, help="successful episodes to write")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--gt-frac", type=float, default=0.2, help="fraction of episodes with robot-free GT")
    ap.add_argument("--depth", action="store_true", help="also store depth GT (~200 MB per episode)")
    ap.add_argument("--dr", type=float, default=1.0, help="domain randomisation strength")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and args.overwrite:
        shutil.rmtree(out)
    if out.exists():
        raise SystemExit(f"{out} exists (resume of LeRobot datasets isn't supported; use --overwrite)")

    env = BimanualEnv(args.rig, TASKS[args.task], seed=args.seed0)
    cams = list(env.rig["cameras"])
    names = [f"{s}_{n}.pos" for s in ("left", "right") for n in env.robot.state_names]
    writer = EpisodeWriter(out, args.repo_id or f"local/{out.name}", cams, names,
                           robot_type=f"bi_{env.robot.name}_sim", fps=FPS)
    seed, ok, tried, t_start = args.seed0, 0, 0, time.time()
    while ok < args.n:
        if free_gb(out) < MIN_FREE_GB:
            print(f"stopping: less than {MIN_FREE_GB} GB free")
            break
        t0 = time.time()
        rng = np.random.default_rng((seed, 7))
        env.reset(seed)
        dr = randomize(env.scene, rng, strength=args.dr)
        fx = PostFX(rng, strength=args.dr)
        gt = bool(rng.random() < args.gt_frac)
        ren = SceneRenderer(env.scene)
        side = Sidecar(out, writer.num_episodes, cams, gt, depth=args.depth)
        pending = {}

        def on_obs(obs):
            r = ren.render(seg=True, depth=gt and args.depth, robot_free=gt)
            pending["img"] = {c: fx(r[c]["rgb"], env.t, k) for k, c in enumerate(cams)}
            pending["free"] = {c: fx(r[c]["robot_free"], env.t, k) for k, c in enumerate(cams)} if gt else None
            pending["r"] = r

        def on_step(obs, act, phase):
            writer.add(pending["img"], obs, act, env.task.instruction)
            side.add(pending["r"], pending["free"])

        calib = scene_calibration(env.scene)
        expert = env.task.expert(env, np.random.default_rng((seed, 11)))
        steps = expert.run(on_step=on_step, on_obs=on_obs)
        ren.close()
        success = env.task.success(env)
        tried += 1
        if success:
            ep = writer.num_episodes
            writer.save()
            side.save(calib, dict(seed=seed, rig=args.rig, task=args.task, instruction=env.task.instruction,
                                  steps=steps, gt=gt, domain_randomization=dr, postfx=fx.params(),
                                  task_params={k: v for k, v in vars(env.task).items()
                                               if isinstance(v, (int, float, str, dict)) and k not in ("rig", "ws")}))
            ok += 1
            print(f"ep {ep}: seed {seed} {steps} steps{' +GT' if gt else ''} in {time.time() - t0:.1f} s "
                  f"[{ok}/{args.n}, success rate {ok / tried:.0%}, {free_gb(out):.1f} GB free]", flush=True)
        else:
            writer.discard()
            side.discard()
            print(f"seed {seed}: failed, discarded", flush=True)
        seed += 1
    writer.finalize()
    json.dump(dict(rig=args.rig, task=args.task, episodes=ok, tried=tried, seed0=args.seed0, dr=args.dr,
                   gt_frac=args.gt_frac, wall_s=time.time() - t_start),
              open(out / "sim" / "generation.json", "w"), indent=1)
    print(f"done: {ok} episodes in {(time.time() - t_start) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()

"""Run a scripted expert for several seeds, print the success rate and save a head-cam video.

usage: python scripts/view_expert.py --rig dk1_common --task stack_cubes --seeds 10 [--video]
"""
import argparse
import time
from pathlib import Path

import av
import numpy as np

from robotum_sim.cameras.fisheye import FisheyeRig
from robotum_sim.env import BimanualEnv
from robotum_sim.tasks import TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", default="dk1_common")
    ap.add_argument("--task", default="stack_cubes")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--video", action="store_true", help="save a head+wrist video of the first episode")
    ap.add_argument("--out", default="work/experts")
    ap.add_argument("--trace", action="store_true", help="print object/TCP/gripper state at every segment start")
    ap.add_argument("--only", type=int, nargs="*", help="run only these seeds")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = BimanualEnv(args.rig, TASKS[args.task], seed=0)
    ok, phase_log = [], []
    for seed in (args.only or range(args.seeds)):
        t0 = time.time()
        env.reset(seed)
        frames, rigs = [], None
        if args.video and seed == 0:
            rigs = {n: FisheyeRig(env.scene.model, c.kb.scaled(0.5)) for n, c in env.scene.cams.items()}

        last, errs = [None], []

        def on_step(obs, act, phase):
            if args.trace:
                errs.append(max(np.linalg.norm(env.ik.sc.tcp_pose(s)[1] - env.tcp_pose(s)[1]) for s in ("left", "right")))
                if phase != last[0]:
                    last[0] = phase
                    objs = " ".join(f"{k} {np.round(env.body_pose(k)[1], 3)}" for k in env.scene.objects)
                    tcp = " ".join(f"{s[0]} {np.round(env.tcp_pose(s)[1], 3)}" for s in ("left", "right"))
                    x = env.scene.get_state()
                    g = x[env.n_arm::env.n_arm + 1].round(2)
                    print(f"  {phase:14s} {objs} | tcp {tcp} | g {g} | track {1000 * max(errs[-15:]):.0f} mm")
            if rigs is not None and env.t % 2 == 0:
                imgs = [rigs[n].render(env.scene.data, cam_id=c.cam_id)["rgb"] for n, c in env.scene.cams.items()]
                frames.append(np.hstack(imgs))
        expert = env.task.expert(env, np.random.default_rng(seed))
        n = expert.run(on_step=on_step)
        s = env.task.success(env)
        ok.append(s)
        print(f"seed {seed}: {'OK ' if s else 'FAIL'} {n} steps ({n / 30:.1f} s sim, {time.time() - t0:.1f} s wall) "
              f"{env.task.instruction}", flush=True)
        if frames:
            path = out / f"{args.rig}_{args.task}_seed{seed}.mp4"
            with av.open(str(path), "w") as c:
                st = c.add_stream("libx264", rate=15)
                st.width, st.height, st.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
                for f in frames:
                    c.mux(st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
                c.mux(st.encode())
            for r in rigs.values():
                r.close()
            print("video:", path)
    print(f"{args.rig} {args.task}: success {np.mean(ok):.0%} ({sum(ok)}/{len(ok)})")


if __name__ == "__main__":
    main()

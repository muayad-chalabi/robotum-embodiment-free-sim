"""Derive a policy-training dataset ("policy view") from a generated sim dataset.

  observation.images.<cam>  <- observation.images.<cam>_embfree (embomask output), resized to --size
  observation.state         <- observation.ee_state (20-D canonical TCP state, embodiment-agnostic)
  action                    <- action_ee            (20-D canonical TCP targets + closure)

Only the train split is copied. `--view raw` uses the raw camera streams instead (baseline).

usage: python scripts/make_policy_dataset.py --src out/dk1_common_stack_cubes --out out/policy/dk1_stack_cubes
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from embomask.data_io import LeRobotReader
from robotum_sim.record.lerobot_writer import EE_NAMES

CAMS = ["head", "left_wrist", "right_wrist"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", choices=["embfree", "raw"], default="embfree")
    ap.add_argument("--size", type=int, nargs=2, default=[320, 240], help="W H")
    ap.add_argument("--cams", nargs="+", default=CAMS, help="cameras to keep (e.g. head only for an ablation)")
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src = LeRobotReader(args.src)
    split = src.info.get("splits", {}).get("train", f"0:{src.info['total_episodes']}")
    e0, e1 = map(int, split.split(":"))
    W, H = args.size
    cams = args.cams
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    feats = {f"observation.images.{c}": dict(dtype="video", shape=(H, W, 3), names=["height", "width", "channels"])
             for c in cams}
    feats["observation.state"] = dict(dtype="float32", shape=(20,), names=EE_NAMES)
    feats["action"] = dict(dtype="float32", shape=(20,), names=EE_NAMES)
    ds = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=src.fps, features=feats, root=out,
                               robot_type=src.info["robot_type"], use_videos=True, image_writer_threads=4)
    suffix = "_embfree" if args.view == "embfree" else ""
    streams = {c: src.iter_frames(c + suffix) for c in cams}  # streamed in global frame order
    pos = 0  # global index of the next frame the streams yield
    tasks = {int(i): t for t, i in zip(src.tasks_df.index, src.tasks_df["task_index"])}
    ee, act = src.column("observation.ee_state"), src.column("action_ee")
    for e in range(e0, e1):
        lo, hi = src.episode_bounds(e)
        task = tasks[int(src.df["task_index"].values[lo])]
        while pos < lo:  # skip frames before this episode
            for c in cams:
                next(streams[c])
            pos += 1
        for i in range(lo, hi):
            im = {c: next(streams[c]) for c in cams}
            pos += 1
            f = {f"observation.images.{c}": im[c] if im[c].shape[:2] == (H, W)
                 else cv2.resize(im[c], (W, H), interpolation=cv2.INTER_AREA) for c in cams}
            f.update({"observation.state": ee[i].astype(np.float32), "action": act[i].astype(np.float32), "task": task})
            ds.add_frame(f)
        ds.save_episode()
        print(f"episode {e} ({hi - lo} frames)", flush=True)
    ds.finalize()
    meta = dict(source=str(args.src), view=args.view, size=[W, H], episodes=[e0, e1], cams=cams)
    (out / "meta" / "policy_view.json").write_text(json.dumps(meta, indent=1))
    print("done:", out)


if __name__ == "__main__":
    main()

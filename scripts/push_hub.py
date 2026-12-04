"""Publish the generated datasets and trained ACT models to the Hugging Face Hub (public), with cards.

usage: python scripts/push_hub.py --datasets --models [--user muacha] [--private]
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

GITHUB = "https://github.com/muayad-chalabi/robotum-embodiment-free-sim"
TASK_TEXT = {"stack_cubes": "bimanual cube stacking (left places cube A on a spot, right stacks cube B on it)",
             "bar_lift": "bimanual bar lift (both hands grasp the ends of a bar and lift it level)",
             "peg_insertion": "bimanual peg insertion (left holds a square socket, right inserts a peg mid-air)"}
ROBOT_TEXT = {"dk1": "TRLC DK-1 (6-DOF + parallel gripper)", "so101": "SO-101 (5-DOF + jaw gripper)"}


def dataset_card(repo, robot, task, info, gen):
    feats = "\n".join(f"| `{k}` | {v['dtype']} | {v['shape']} |" for k, v in info["features"].items())
    return f"""---
license: apache-2.0
task_categories: [robotics]
tags: [LeRobot, simulation, mujoco, bimanual, cross-embodiment, embodiment-free, {robot}]
configs:
- config_name: default
  data_files: data/*/*.parquet
---
# RoboTUM sim: {ROBOT_TEXT[robot]} — {task.replace('_', ' ')}

Scripted-expert demonstrations of **{TASK_TEXT[task]}** in MuJoCo, on the shared "common stage" used for
cross-embodiment experiments (identical table, cameras, lenses and objects for DK-1 and SO-101; only the arms differ).
Code, generation and evaluation: {GITHUB}

- {info['total_episodes']} episodes, {info['total_frames']} frames @ {info['fps']} fps. Splits: `{info['splits']}`
  (the test episodes' seeds are the closed-loop evaluation scenes).
- Expert success rate during generation: {gen.get('episodes', 0)}/{gen.get('tried', 0)} (only successes are kept).
- Domain randomisation per episode: table/wall/floor colours, lights, robot brightness, head camera ±3 cm/±3°,
  wrist mounts ±2 mm/±1°, camera gamma/white balance/gain/noise/blur/vignetting.

## Features

| key | dtype | shape |
|---|---|---|
{feats}

- `observation.images.{{head,left_wrist,right_wrist}}`: raw fisheye renders (real Kannala-Brandt lens models of the
  RoboTUM DK-1 cameras).
- `observation.images.*_embfree`: the same frames after **embomask** (robot + gripper removed, canonical virtual gripper
  drawn at each TCP), computed online from RGB + joint state + calibration only, exactly as at deployment.
- `observation.state` / `action`: native joint positions (rad) + gripper (0 open … 1 closed).
- `observation.ee_state` / `action_ee`: embodiment-agnostic canonical TCP per arm in the task frame:
  position (3) + rotation 6D (6) + closure (1) = 20-D.

## Ground truth (`sim/episode_XXXXXX/`)

`seg.npz` (per-pixel classes: background, table, object, left/right arm, left/right gripper), `calib.yaml`
(camera intrinsics/extrinsics + arm base poses, the format embomask reads), `meta.json` (seed, task and
randomisation parameters) and, for ~20 % of episodes, `robot_free_<cam>.mp4` (the scene rendered without the robot).

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("{repo}")
```
"""


def model_card(repo, robot, task, ds_repo, evals):
    rows = ""
    for rig, sr in evals.get("success_rate", {}).items():
        target = rig.split("_")[0]
        kind = "in-embodiment" if target == robot else "zero-shot cross-embodiment"
        rows += f"| {target} | {kind} | {sr:.0%} |\n"
    return f"""---
license: apache-2.0
library_name: lerobot
pipeline_tag: robotics
tags: [act, LeRobot, cross-embodiment, embodiment-free, simulation, {robot}]
datasets: [{ds_repo}]
---
# ACT, embodiment-free — {task.replace('_', ' ')}, trained on {robot.upper()}

ACT (LeRobot) trained on the 50 training episodes of [{ds_repo}](https://huggingface.co/datasets/{ds_repo}),
using only embodiment-free inputs: the three **embomask** camera streams (320×240) and the canonical 20-D TCP state.
It predicts canonical TCP actions (position + 6D rotation + closure per arm), which any robot executes through its
own IK, so the same model can run on DK-1 or SO-101.

## Closed-loop results (sim, 10 held-out test scenes per robot)

| executed on | setting | success |
|---|---|---|
{rows}
Inference pipeline (embomask + ACT + IK) runs at ≥10 Hz with 3 cameras on an RTX A3000 laptop GPU.
Code, evaluation and real-robot runner: {GITHUB}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="muacha")
    ap.add_argument("--datasets", action="store_true")
    ap.add_argument("--models", action="store_true")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--only", nargs="*", help="dataset dir names to include, e.g. dk1_common_stack_cubes")
    args = ap.parse_args()
    api = HfApi()
    for rig_dir in sorted(Path("out").glob("*_common_*")):
        if args.only and rig_dir.name not in args.only:
            continue
        robot, task = rig_dir.name.split("_common_")
        ds_repo = f"{args.user}/robotum-sim-{robot}-{task.replace('_', '-')}"
        if args.datasets:
            info = json.loads((rig_dir / "meta/info.json").read_text())
            gen = json.loads((rig_dir / "sim/generation.json").read_text())
            (rig_dir / "README.md").write_text(dataset_card(ds_repo, robot, task, info, gen))
            api.create_repo(ds_repo, repo_type="dataset", private=args.private, exist_ok=True)
            api.upload_large_folder(repo_id=ds_repo, repo_type="dataset", folder_path=str(rig_dir))
            try:
                api.create_tag(ds_repo, tag="v3.0", repo_type="dataset")
            except Exception:
                pass  # tag exists
            print("dataset:", ds_repo)
        model_dir = Path(f"out/models/act_{robot}_{task}")
        if args.models and model_dir.exists():
            m_repo = f"{args.user}/robotum-act-{robot}-{task.replace('_', '-')}"
            ev_p = Path(f"out/eval/act_{robot}_{task}.json")
            evals = json.loads(ev_p.read_text()) if ev_p.exists() else {}
            (model_dir / "README.md").write_text(model_card(m_repo, robot, task, ds_repo, evals))
            if ev_p.exists():
                (model_dir / "eval_results.json").write_text(ev_p.read_text())
            api.create_repo(m_repo, repo_type="model", private=args.private, exist_ok=True)
            api.upload_folder(repo_id=m_repo, repo_type="model", folder_path=str(model_dir))
            print("model:", m_repo)


if __name__ == "__main__":
    main()

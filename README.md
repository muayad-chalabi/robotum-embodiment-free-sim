# RoboTUM Embodiment-Free Sim

Bimanual manipulation in MuJoCo for two different robots — **TRLC DK-1** (6-DOF, parallel gripper) and
**SO-101** (5-DOF, jaw gripper) — with scripted experts, simulated fisheye cameras, and **embomask**, a
real-time pipeline that removes the robot from camera images and draws a generic virtual gripper in its
place. Policies trained on these *embodiment-free* observations, with actions in a shared end-effector space,
can be executed on a robot they were never trained on.

**Result:** see [Results](#results). ACT policies are trained on one robot and evaluated closed-loop on both:
in-embodiment and **zero-shot cross-embodiment**.

| | |
|---|---|
| Datasets (HF, public) | `muacha/robotum-sim-{dk1,so101}-{stack-cubes,bar-lift,peg-insertion}` — 60 episodes each (50 train / 10 test) |
| Models (HF, public) | `muacha/robotum-act-{dk1,so101}-{stack-cubes,bar-lift,peg-insertion}` |
| Inference | `scripts/run_real.py` — embomask + ACT + IK at ≥ 10 Hz with 3 cameras (RTX A3000 laptop GPU) |

![results](docs/results.png)

---

## Contents

1. [How it works](#how-it-works)
2. [Install](#install)
3. [Quick start](#quick-start)
4. [Reproduce everything](#reproduce-everything)
5. [Results](#results)
6. [Running on a real robot](#running-on-a-real-robot)
7. [Repository layout](#repository-layout)
8. [Conventions](#conventions)
9. [Limitations and next steps](#limitations-and-next-steps)
10. [Licences and credits](#licences-and-credits)

---

## How it works

```
 robotum_sim (simulation only)                       embomask (sim AND real, >= 10 Hz)
 ─────────────────────────────                       ─────────────────────────────────
 rig: two arms + table + 3 fisheye cameras            inputs: 3 RGB fisheye images, joint state, calibration
 task: randomised objects, success check              S1 FK prior   robot mask from forward kinematics,
 scripted expert: canonical TCP waypoints                           rendered through the calibrated lens
   -> mink IK -> joint targets -> physics             S2 refine     dilation (v0)
 renderer: RGB + GT segmentation + robot-free         S3 fill       head cam: running background plate
 writer: LeRobot v3 + GT sidecar + calib.yaml                       wrist cams: push-pull inpainting
                                                      S4 overlay    canonical two-finger gripper at each TCP
                                                      output: embodiment-free RGB (320x240) per camera
 policy (LeRobot ACT)
   inputs : 3 embodiment-free images + canonical TCP state (20-D)
   outputs: canonical TCP actions (20-D) -> IK of whichever robot executes them
```

**Embodiment-free observation.** The robot (arm and gripper) is masked using forward kinematics of the
measured joint state, projected through the calibrated fisheye cameras, then filled: from a running background
plate for the static head camera, by inpainting for the moving wrist cameras. A canonical gripper — identical for
every robot — is rendered at each tool-centre point (TCP) with the true metric opening, so the policy still sees
where the hand is and whether it is open. embomask needs only **RGB + joint states + a calibration file**, so the
identical code runs on simulated and real data.

**Shared action space.** Every robot exposes a *canonical TCP* (z = approach direction, x = closing axis,
y = towards the wrist camera, origin at the grasp centre). State and actions are per-arm
`position (3) + 6D rotation (6) + closure (1)`, i.e. 20-D for two arms, in a task frame centred on the workspace.
Each robot maps them to joints with its own IK (mink), so a policy never sees joint angles.

**Common stage.** For the cross-embodiment experiment both robots work on an identical stage (table, head camera
pose, lenses, objects, workspace); only the arms and their base positions differ.

## Install

Tested on Ubuntu 22.04/24.04, Python 3.10, NVIDIA GPU with EGL (headless rendering), CUDA 12.

```bash
git clone https://github.com/muayad-chalabi/robotum-embodiment-free-sim.git
cd robotum-embodiment-free-sim
conda create -n robotum python=3.10 -y && conda activate robotum
pip install -e ".[dev]"            # pulls lerobot 0.4.4, mujoco 3.15, mink, torch
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl   # or: source env.sh (expects a .venv)
MUJOCO_GL=egl PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests   # ~10 s, should print "10 passed"
```

Notes:
- Video encoding/decoding uses PyAV (`video_backend=pyav`); a system ffmpeg is not needed.
- Heavy jobs are wrapped in `./run_capped.sh` (a `systemd-run --user` scope with a RAM cap, `MEM=6G`), so a runaway
  process is OOM-killed alone. Without systemd, just drop the prefix.
- If pytest crashes with a ROS `launch_testing` plugin error, keep `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.

## Quick start

```bash
# watch a scripted expert (prints success, writes an mp4 of the 3 cameras)
python scripts/view_expert.py --rig so101_common --task peg_insertion --seeds 5 --video

# a few episodes of data with GT (LeRobot v3 + sim/ sidecar)
python scripts/gen_dataset.py --rig dk1_common --task stack_cubes --n 3 --out out/demo --overwrite

# evaluate a published model on both robots (downloads from the Hub; needs the dataset for the test seeds)
huggingface-cli download muacha/robotum-sim-so101-stack-cubes --repo-type dataset --local-dir out/so101_common_stack_cubes
huggingface-cli download muacha/robotum-sim-dk1-stack-cubes --repo-type dataset --local-dir out/dk1_common_stack_cubes
python scripts/eval_policy.py --policy muacha/robotum-act-dk1-stack-cubes --task stack_cubes \
    --rigs dk1_common so101_common --out out/eval/act_dk1_stack_cubes.json

# embomask speed on your machine
python scripts/bench_embomask.py --data out/demo --calib out/demo/sim/episode_000000/calib.yaml
```

## Reproduce everything

The full pipeline that produced the published datasets, models and results:

| step | command | time (RTX A3000 laptop) |
|---|---|---|
| 1. datasets (6 × 60 episodes, raw + embodiment-free streams, GT) | `./scripts/gen_all.sh` | ~3.5 h (3 parallel lanes) |
| 2. policy views + 6 ACT models (15k steps, batch 16) | `./scripts/train_all.sh` | ~3 h (2 trainings share the GPU) |
| 3. closed-loop evaluation, 10 test scenes × 2 robots per model + summary | `./scripts/eval_all.sh` | ~2 h |
| 4. publish to the Hub | `python scripts/push_hub.py --datasets --models` | network bound |

Everything is seeded: episode `k` of a dataset is fully determined by its seed (task sampling, domain randomisation,
camera noise, expert timing). The test split is the last 10 episodes; evaluation recreates exactly those scenes.

Generation details: only expert successes are kept; ~20 % of episodes additionally get robot-free renders.
Expert success rates (50 seeds each): DK-1 stack / lift / insert 100 / 100 / 100 %, SO-101 90 / 94 / 98 %.

## Results

<!-- RESULTS -->
_Filled in by `scripts/summarize_results.py` (see `docs/results.md`)._
<!-- /RESULTS -->

## Running on a real robot

`scripts/run_real.py` runs the same `PolicyRunner` (embomask + ACT) used in simulation, then maps the canonical
action through the real robot's IK and sends joint targets via LeRobot.

What the real rig needs:
1. **Calibration file** in the `calib.yaml` format (see `robotum_sim/cameras/calib.py`): Kannala-Brandt intrinsics for
   the 3 cameras, head-camera pose, both arm-base poses, and the wrist hand-eye transforms. Its world frame must be the
   training task frame: origin at the workspace centre on the table top, x to the right as seen from the head camera,
   y away from it, z up. For the real RoboTUM DK-1 rig a board-free estimate (`scripts/silhouette_calibrate.py`,
   exported with `scripts/export_rig_calib.py --rig dk1_matched`) is in `docs/calib_real_dk1.yaml`; a ChArUco
   calibration is recommended.
2. **Camera layout** matching the training stage (head camera above/behind the arms, wrist cameras on the grippers).
   The released models were trained on the sim *common stage*; for real deployment, place the head camera
   accordingly or regenerate data with a rig file that matches your setup (`robotum_sim/robots/rigs/*.yaml`).
3. The robot's LeRobot plugin (DK-1: `pip install -e ~/trlc-dk1`; SO-101 is built into LeRobot).

```bash
# dry run on a recorded real dataset: no robot, measures the full rate, writes a raw|embodiment-free video
python scripts/run_real.py --policy muacha/robotum-act-dk1-stack-cubes --calib docs/calib_real_dk1.yaml \
    --dry-run <path to a real LeRobot dataset with head/left_wrist/right_wrist> --video out/real_dryrun.mp4

# real DK-1
python scripts/run_real.py --policy muacha/robotum-act-dk1-stack-cubes --calib my_calib.yaml \
    --robot.type bi_dk1_follower --robot.left_arm_port /dev/ttyACM0 --robot.right_arm_port /dev/ttyACM1 --fps 10
```

Measured on the real RoboTUM DK-1 recording (3 cameras, 640×480), full pipeline embomask + ACT + IK:
**12.3 Hz at p95** (14 Hz median); embomask ≈ 57 ms, ACT ≈ 5 ms.

![real](docs/real_dryrun.jpg)

## Repository layout

```
robotum_sim/                 simulation
  assets/dk1/                DK-1 MJCF generated from the TRLC URDF (scripts/convert_dk1_urdf.py)
  assets/so101/              SO-101 from MuJoCo Menagerie
  assets/calib/              Kannala-Brandt intrinsics of the real RoboTUM DK-1 cameras
  robots/                    RobotModel (joints, gripper mapping, canonical TCP), rigs/*.yaml
  scene/                     MjSpec scene builder, segmentation classes, domain randomisation
  cameras/                   fisheye rendering (pinhole canvas / cubemap -> KB remap), calibration I/O
  control/                   two-arm mink IK, min-jerk/slerp trajectories
  tasks/                     stack_cubes, bar_lift, peg_insertion (objects, reset, success, expert)
  experts/                   segment-based scripted expert with per-segment re-planning
  render/, record/           multi-pass renderer, post-FX, LeRobot writer, GT sidecar
  env.py                     BimanualEnv (30 Hz control, canonical actions in, native + EE state out)
embomask/                    embodiment-free observation pipeline (sim and real)
  calib.py fk_prior.py fill/ overlay.py pipeline.py data_io.py
scripts/
  convert_dk1_urdf.py silhouette_calibrate.py export_rig_calib.py     robot models, real-rig calibration
  view_expert.py gen_dataset.py gen_all.sh                            experts and datasets
  make_policy_dataset.py train_all.sh                                 ACT training (LeRobot)
  eval_policy.py eval_all.sh summarize_results.py                     closed-loop evaluation
  run_real.py bench_embomask.py push_hub.py                           deployment, speed, publishing
tests/                       fast checks (fisheye round trip, rot6d, apertures, scenes, IK, fill)
docs/                        result figures, real-rig calibration, notes
```

## Conventions

- **World = task frame**: origin at the workspace centre on the table top, x right (as seen from the head camera),
  y away from the head camera, z up. Units: metres, radians.
- **Cameras**: OpenCV convention (x right, y down, z forward); Kannala-Brandt fisheye
  `r = f (θ + k1 θ³ + k2 θ⁵ + k3 θ⁷ + k4 θ⁹)`.
- **Gripper**: native `g ∈ [0, 1]` (0 open, 1 closed); canonical closure `c = 1 − aperture / 8 cm`.
- **Segmentation classes**: 0 background, 1 table, 2 object, 3 left arm, 4 left gripper, 5 right arm, 6 right gripper.
- **Dataset keys**: `observation.images.{head,left_wrist,right_wrist}` raw (640×480), `…_embfree` embomask output
  (320×240), `observation.state`/`action` native joints, `observation.ee_state`/`action_ee` canonical 20-D.

## Limitations and next steps

- embomask v0 uses a dilated FK prior and a non-learned fill: robot **shadows remain**, and the fill smears near held
  objects. Planned: a learned mask refinement (prior + RGB) and learned inpainting, trained on the GT sidecar.
- Wrist cameras differ between robots in their pose relative to the TCP. This leaks embodiment through the wrist
  views, and is one reason zero-shot transfer is harder than in-embodiment execution.
- SO-101 has 5 DOF; some canonical orientations commanded by a DK-1-trained policy are unreachable and are
  approximated by its IK (position-prioritised).
- On the real DK-1 rig the wrist-camera mount in the URDF is off by 10–20 px, so real fingertips can stick out of
  the mask. Fit the hand-eye transform (e.g. ChArUco) before real deployment.
- The released models are trained in simulation only; no real-robot rollouts have been performed yet.

## Licences and credits

Code: Apache-2.0. DK-1 model derived from [TRLC DK-1](https://github.com/robot-learning-co/trlc-dk1) (Apache-2.0,
© The Robot Learning Company). SO-101 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(Apache-2.0, derived from TheRobotStudio SO-ARM100). Built on [MuJoCo](https://mujoco.org),
[mink](https://github.com/kevinzakka/mink) and [LeRobot](https://github.com/huggingface/lerobot).

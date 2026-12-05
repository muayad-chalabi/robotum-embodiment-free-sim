#!/bin/bash
# Final stretch after the main chain (scripts/after_gen.sh):
#  1. head-camera-only ablation for bar lift (tests whether the wrist views leak embodiment)
#  2. continue both stacking models to 30k steps and re-evaluate them
#  3. summarise
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl
for r in dk1 so101; do [ -d out/policy/${r}_bar_lift_headonly ] || .venv/bin/python scripts/make_policy_dataset.py \
  --src out/${r}_common_bar_lift --out out/policy/${r}_bar_lift_headonly --cams head > out/logs/view_${r}_headonly.log 2>&1 & done; wait
while [ ! -f out/logs/after_gen.done ]; do sleep 60; done
./scripts/train_one.sh dk1 bar_lift headonly & ./scripts/train_one.sh so101 bar_lift headonly & wait
mkdir -p out/eval/ablation
for r in dk1 so101; do
  MEM=6G ./run_capped.sh .venv/bin/python scripts/eval_policy.py --policy out/models/act_${r}_bar_lift_headonly \
    --task bar_lift --out out/eval/ablation/act_${r}_bar_lift_headonly.json > out/logs/eval_${r}_bar_headonly.log 2>&1 &
done; wait
./scripts/resume_train.sh dk1 stack_cubes 30000 & ./scripts/resume_train.sh so101 stack_cubes 30000 & wait
rm -f out/eval/act_*_stack_cubes.json
./scripts/eval_all.sh > out/logs/eval_all_2.log 2>&1
echo done > out/logs/finish_all.done

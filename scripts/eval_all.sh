#!/bin/bash
# Evaluate the 6 ACT models on both embodiments (10 held-out test scenes each), then summarise.
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl
mkdir -p out/eval out/logs
ev() {  # $1 robot, $2 task
  [ -f out/eval/act_$1_$2.json ] && return
  MEM=${MEM:-6G} ./run_capped.sh .venv/bin/python scripts/eval_policy.py --policy out/models/act_$1_$2 --task $2 \
    --rigs dk1_common so101_common --out out/eval/act_$1_$2.json > out/logs/eval_$1_$2.log 2>&1
}
for task in stack_cubes bar_lift peg_insertion; do
  ev dk1 $task & ev so101 $task & wait
done
.venv/bin/python scripts/summarize_results.py --out out/results

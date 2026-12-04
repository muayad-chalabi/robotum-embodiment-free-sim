#!/bin/bash
# Train the 6 ACT models (3 tasks x 2 embodiments) on the policy view of each dataset (embodiment-free
# images + canonical EE state/action). Two trainings share the GPU at a time. Models -> out/models/.
cd "$(dirname "$0")/.."
STEPS=${STEPS:-15000}
mkdir -p out/policy out/models out/logs
train() { ./scripts/train_one.sh "$@"; }
for task in ${TASKS:-stack_cubes bar_lift peg_insertion}; do
  train dk1 $task & train so101 $task & wait
done
echo "all trained"

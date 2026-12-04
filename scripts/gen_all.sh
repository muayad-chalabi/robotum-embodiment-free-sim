#!/bin/bash
# First data batch (2026-12-04): common-stage datasets for both embodiments.
# 4 RAM-capped jobs in parallel; logs in out/logs/.
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl
mkdir -p out/logs
gen() { MEM=5G ./run_capped.sh .venv/bin/python scripts/gen_dataset.py --rig $1 --task $2 --n $3 --out out/$1_$2 --overwrite > out/logs/$1_$2.log 2>&1; }
gen dk1_common stack_cubes 120 &
gen so101_common stack_cubes 120 &
(gen dk1_common bar_lift 40; gen dk1_common peg_insertion 40) &
(gen so101_common bar_lift 40; gen so101_common peg_insertion 40) &
wait
echo "all done"

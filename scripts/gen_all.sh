#!/bin/bash
# The 6 datasets: 3 tasks x 2 embodiments on the common stage, 60 episodes each (50 train / 10 test),
# raw + embodiment-free (embomask) camera streams. 3 RAM-capped lanes in parallel; logs in out/logs/.
cd "$(dirname "$0")/.."
export MUJOCO_GL=egl
mkdir -p out/logs
N=${N:-60}
gen() {
  MEM=${MEM:-6G} ./run_capped.sh .venv/bin/python scripts/gen_dataset.py --rig $1 --task $2 --n $N --n-test 10 \
    --out out/$1_$2 --repo-id muacha/robotum-sim-${1%_common}-${2//_/-} --overwrite > out/logs/$1_$2.log 2>&1
}
(gen dk1_common stack_cubes; gen so101_common bar_lift) &
(gen so101_common stack_cubes; gen dk1_common bar_lift) &
(gen dk1_common peg_insertion; gen so101_common peg_insertion) &
wait
echo "all done"

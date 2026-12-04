#!/bin/bash
# Wait for dataset generation to finish, then train the 6 models and evaluate them.
cd "$(dirname "$0")/.."
while pgrep -f "[s]cripts/gen_dataset.py" > /dev/null; do sleep 60; done
./scripts/train_all.sh > out/logs/train_all.log 2>&1
./scripts/eval_all.sh > out/logs/eval_all.log 2>&1
echo done > out/logs/after_gen.done

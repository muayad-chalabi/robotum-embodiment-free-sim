#!/bin/bash
# After the main chain: continue both stacking models to 40k steps and re-evaluate them.
cd "$(dirname "$0")/.."
while [ ! -f out/logs/after_gen.done ]; do sleep 60; done
./scripts/resume_train.sh dk1 stack_cubes 40000 & ./scripts/resume_train.sh so101 stack_cubes 40000 & wait
rm -f out/eval/act_*_stack_cubes.json
./scripts/eval_all.sh > out/logs/eval_all_2.log 2>&1
echo done > out/logs/finish_stack.done

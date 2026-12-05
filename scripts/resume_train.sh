#!/bin/bash
# Continue an ACT training from its last checkpoint to more steps: scripts/resume_train.sh <robot> <task> <steps>
cd "$(dirname "$0")/.."
name=act_$1_$2
MEM=${MEM:-8G} ./run_capped.sh .venv/bin/python -m lerobot.scripts.lerobot_train \
  --config_path=out/train/$name/checkpoints/last/pretrained_model/train_config.json --resume=true \
  --steps=$3 --save_freq=$3 > out/logs/resume_$name.log 2>&1 \
&& rm -rf out/models/$name && cp -r out/train/$name/checkpoints/last/pretrained_model out/models/$name

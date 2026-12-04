#!/bin/bash
# Train one ACT model: scripts/train_one.sh <robot> <task>   (same settings as train_all.sh)
cd "$(dirname "$0")/.."
STEPS=${STEPS:-15000}
r=$1 task=$2 name=act_$1_$2 src=out/$1_common_$2 view=out/policy/$1_$2
mkdir -p out/policy out/models out/logs
[ -d $view ] || .venv/bin/python scripts/make_policy_dataset.py --src $src --out $view > out/logs/view_${r}_$task.log 2>&1
[ -d out/models/$name ] && exit 0
MEM=${MEM:-8G} ./run_capped.sh .venv/bin/python -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=local/${r}_$task --dataset.root=$view --dataset.video_backend=pyav \
  --policy.type=act --policy.push_to_hub=false --policy.device=cuda \
  --policy.chunk_size=50 --policy.n_action_steps=25 \
  --batch_size=16 --steps=$STEPS --save_freq=$STEPS --log_freq=200 --num_workers=4 --seed=1000 \
  --wandb.enable=false --job_name=$name --output_dir=out/train/$name > out/logs/train_$name.log 2>&1 \
&& cp -r out/train/$name/checkpoints/last/pretrained_model out/models/$name

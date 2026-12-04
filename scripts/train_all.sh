#!/bin/bash
# Train the 6 ACT models (3 tasks x 2 embodiments) on the policy view of each dataset (embodiment-free
# images + canonical EE state/action). Two trainings share the GPU at a time. Models -> out/models/.
cd "$(dirname "$0")/.."
STEPS=${STEPS:-15000}
mkdir -p out/policy out/models out/logs
train() {  # $1 robot (dk1|so101), $2 task
  local name=act_$1_$2 src=out/$1_common_$2 view=out/policy/$1_$2
  [ -d $view ] || .venv/bin/python scripts/make_policy_dataset.py --src $src --out $view > out/logs/view_$1_$2.log 2>&1
  [ -d out/models/$name ] && return
  MEM=${MEM:-8G} ./run_capped.sh .venv/bin/python -m lerobot.scripts.lerobot_train \
    --dataset.repo_id=local/$1_$2 --dataset.root=$view --dataset.video_backend=pyav \
    --policy.type=act --policy.push_to_hub=false --policy.device=cuda \
    --policy.chunk_size=50 --policy.n_action_steps=25 \
    --batch_size=16 --steps=$STEPS --save_freq=$STEPS --log_freq=200 --num_workers=4 --seed=1000 \
    --wandb.enable=false --job_name=$name --output_dir=out/train/$name > out/logs/train_$name.log 2>&1 \
  && cp -r out/train/$name/checkpoints/last/pretrained_model out/models/$name
}
for task in ${TASKS:-stack_cubes bar_lift peg_insertion}; do
  train dk1 $task & train so101 $task & wait
done
echo "all trained"

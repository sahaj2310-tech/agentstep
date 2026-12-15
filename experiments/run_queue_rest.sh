#!/usr/bin/env bash
# GPU work after the rev_core queue of run_queue.sh, in order of importance.
# Replaces rev_full and run_queue_extra.sh with a shorter plan: the large encoders
# get the long schedule on seed 42 only (their seed spread comes from the
# original three-seed runs), and the encoder is trained on two further hash salts.
# Usage: bash experiments/run_queue_rest.sh
set -u
PY="${AGENTSTEP_PY:-$HOME/.agv/Scripts/python.exe}"
WORK="${AGENTSTEP_WORK:-$HOME/.agentstep_work}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$WORK/logs"
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

run() {
  local tag="$1"; shift
  if [ -f "$WORK/runs/$tag/summary.json" ]; then echo "skip $tag (done)"; return; fi
  echo "start $tag $(date +%H:%M:%S)"
  "$PY" "$HERE/train_encoder.py" --tag "$tag" "$@" > "$WORK/logs/$tag.log" 2>&1
  local rc=$?
  echo "end   $tag $(date +%H:%M:%S) exit $rc"
  grep -h "TEST acc" "$WORK/logs/$tag.log" || tail -3 "$WORK/logs/$tag.log"
}

step() {
  local name="$1"; shift
  echo "start $name $(date +%H:%M:%S)"
  "$PY" "$@" > "$WORK/logs/$name.log" 2>&1
  echo "end   $name $(date +%H:%M:%S) exit $?"; tail -2 "$WORK/logs/$name.log"
}

LARGE="--model FacebookAI/xlm-roberta-large --lr 1e-5 --batch 16 --epochs 3"
BASE="--model FacebookAI/xlm-roberta-base --lr 3e-5 --batch 16 --epochs 3"
LONG="--epochs 8 --evals_per_epoch 2 --patience 3"
LLONG="--epochs 4 --evals_per_epoch 2 --patience 2"
R="--corpus real --prune 1 --max_len 512"
SW="--corpus real --real_path $WORK/swe/snapshots.jsonl --prune 1 --max_len 512"

run real_large_repo_long_s42 $R $LARGE --split repo --seed 42 $LLONG --grad_ckpt 1
for s in 43 44; do run real_base_leak_run_s$s $R $BASE --split leak_run --seed $s $LONG; done
for s in 43 44; do
  run real_base_leak_row_s$s   $R $BASE --split leak_row --seed $s $LONG
  run real_base_leak_issue_s$s $R $BASE --split leak_issue --seed $s $LONG
done
for s in 42 43 44; do run swe_base_repo_long_s$s $SW $BASE --split repo --seed $s $LONG; done
run swe_base_leak_run_s42 $SW $BASE --split leak_run --seed 42 $LONG
for s in 42 43 44; do run sim_base_long_s$s --corpus sim --prune 1 $BASE --scheme v1 --seed $s $LONG; done
for k in 7 11; do run real_base_repo_long_salt$k $R $BASE --split repo --seed 42 --salt $k $LONG; done
for f in REPO TASK HIST LASTOBS; do run real_base_drop${f}_s42 $R $BASE --split repo --seed 42 --drop_field $f; done
run real_base_repo_lr1e5_s42 $R --model FacebookAI/xlm-roberta-base --lr 1e-5 --batch 16 --epochs 3 --split repo --seed 42
run real_base_repo_lr5e5_s42 $R --model FacebookAI/xlm-roberta-base --lr 5e-5 --batch 16 --epochs 3 --split repo --seed 42

for c in real sim; do
  sp=repo; [ "$c" = sim ] && sp=group
  if [ -f "$HERE/results/llm_$c.json" ]; then echo "skip llm_$c (done)"; continue; fi
  step llm_$c "$HERE/llm_baseline.py" --corpus $c --split $sp --n 1000
done
step latency "$HERE/latency.py" --run sim_large_long_s42
echo "rest queue finished $(date +%H:%M:%S)"

#!/usr/bin/env bash
# Run encoder trainings one after another on the single GPU.
# Usage: bash experiments/run_queue.sh <queue name>
# Each run logs to $AGENTSTEP_WORK/logs/<tag>.log and writes its outputs to
# $AGENTSTEP_WORK/runs/<tag>/. A failed run does not stop the queue.
set -u
PY="${AGENTSTEP_PY:-$HOME/.agv/Scripts/python.exe}"
WORK="${AGENTSTEP_WORK:-$HOME/.agentstep_work}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$WORK/logs"
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

run() {
  local tag="$1"; shift
  if [ -f "$WORK/runs/$tag/summary.json" ]; then
    echo "skip $tag (done)"; return
  fi
  echo "start $tag $(date +%H:%M:%S)"
  "$PY" "$HERE/train_encoder.py" --tag "$tag" "$@" > "$WORK/logs/$tag.log" 2>&1
  local rc=$?
  echo "end   $tag $(date +%H:%M:%S) exit $rc"
  grep -h "TEST acc" "$WORK/logs/$tag.log" || tail -3 "$WORK/logs/$tag.log"
}

LARGE="--model FacebookAI/xlm-roberta-large --lr 1e-5 --batch 16 --epochs 3"
BASE="--model FacebookAI/xlm-roberta-base --lr 3e-5 --batch 16 --epochs 3"

case "${1:-first}" in
  first)
    run sim_large_v1_s42      --corpus sim  $LARGE --scheme v1 --prune 1 --seed 42 --save_model 1
    run real_large_repo_s42   --corpus real $LARGE --split repo --prune 1 --seed 42 --max_len 512 --epochs 2 --grad_ckpt 1
    run sim_base_v1_s42       --corpus sim  $BASE  --scheme v1 --prune 1 --seed 42
    run sim_base_v1_s42_full  --corpus sim  $BASE  --scheme v1 --prune 0 --seed 42
    run sim_base_row_s42      --corpus sim  $BASE  --scheme v1 --prune 1 --seed 42 --split row
    run real_base_repo_s42    --corpus real $BASE  --split repo --prune 1 --seed 42 --max_len 512
    run real_base_instance_s42 --corpus real $BASE --split instance --prune 1 --seed 42 --max_len 512
    run real_base_row_s42     --corpus real $BASE  --split row --prune 1 --seed 42 --max_len 512
    ;;
  second)
    run sim_base_v2_s42       --corpus sim  $BASE  --scheme v2 --prune 1 --seed 42
    run sim_base_v3_s42       --corpus sim  $BASE  --scheme v3 --prune 1 --seed 42 --max_len 512
    run sim_base_v4_s42       --corpus sim  $BASE  --scheme v4 --prune 1 --seed 42 --max_len 512
    run sim_large_v1_s43      --corpus sim  $LARGE --scheme v1 --prune 1 --seed 43
    run sim_large_v1_s44      --corpus sim  $LARGE --scheme v1 --prune 1 --seed 44
    run real_base_traj_s42    --corpus real $BASE  --split traj --prune 1 --seed 42 --max_len 512
    run sim_base_v1_s43       --corpus sim  $BASE  --scheme v1 --prune 1 --seed 43
    run sim_base_v1_s44       --corpus sim  $BASE  --scheme v1 --prune 1 --seed 44
    ;;
  seeds)
    # Two more seeds for the real-data results.
    run real_base_repo_s43    --corpus real $BASE  --split repo --prune 1 --seed 43 --max_len 512
    run real_base_traj_s43    --corpus real $BASE  --split traj --prune 1 --seed 43 --max_len 512
    run real_base_repo_s44    --corpus real $BASE  --split repo --prune 1 --seed 44 --max_len 512
    run real_base_traj_s44    --corpus real $BASE  --split traj --prune 1 --seed 44 --max_len 512
    run real_large_repo_s43   --corpus real $LARGE --split repo --prune 1 --seed 43 --max_len 512 --epochs 2 --grad_ckpt 1
    run real_large_repo_s44   --corpus real $LARGE --split repo --prune 1 --seed 44 --max_len 512 --epochs 2 --grad_ckpt 1
    ;;
  rev_core)
    # Resubmission, safe core (about 15 GPU hours). Long recipe: up to 8 epochs,
    # two validation evaluations per epoch, early stop after 3 without a new best.
    LONG="--epochs 8 --evals_per_epoch 2 --patience 3"
    LLONG="--epochs 4 --evals_per_epoch 2 --patience 2"
    R="--corpus real --prune 1 --max_len 512"
    run real_base_repo_long_s42   $R $BASE --split repo --seed 42 $LONG
    run real_base_leak_run_s42    $R $BASE --split leak_run --seed 42 $LONG
    run real_base_leak_row_s42    $R $BASE --split leak_row --seed 42 $LONG
    run real_base_leak_issue_s42  $R $BASE --split leak_issue --seed 42 $LONG
    run real_large_repo_long_s42  $R $LARGE --split repo --seed 42 $LLONG --grad_ckpt 1
    run sim_large_long_s42        --corpus sim --prune 1 $LARGE --scheme v1 --seed 42 $LLONG --save_model 1
    run real_base_repo_long_s43   $R $BASE --split repo --seed 43 $LONG
    run real_base_repo_long_s44   $R $BASE --split repo --seed 44 $LONG
    run sim_base_v4p_s42          --corpus sim --prune 1 $BASE --scheme v4p --seed 42 --max_len 512
    run real_base_repo_freeze_s42 --corpus real --prune 0 --max_len 512 $BASE --split repo --seed 42 --freeze_emb 1
    ;;
  rev_full)
    LONG="--epochs 8 --evals_per_epoch 2 --patience 3"
    LLONG="--epochs 4 --evals_per_epoch 2 --patience 2"
    R="--corpus real --prune 1 --max_len 512"
    for s in 43 44; do
      run real_base_leak_run_s$s   $R $BASE --split leak_run --seed $s $LONG
      run real_base_leak_row_s$s   $R $BASE --split leak_row --seed $s $LONG
      run real_base_leak_issue_s$s $R $BASE --split leak_issue --seed $s $LONG
    done
    for k in 7 11 13 17; do
      run real_base_repo_long_salt$k $R $BASE --split repo --seed 42 --salt $k $LONG
    done
    for f in REPO TASK HIST LASTOBS; do
      run real_base_drop${f}_s42   $R $BASE --split repo --seed 42 --drop_field $f
    done
    run real_base_repo_lr1e5_s42   $R --model FacebookAI/xlm-roberta-base --lr 1e-5 --batch 16 --epochs 3 --split repo --seed 42
    run real_base_repo_lr5e5_s42   $R --model FacebookAI/xlm-roberta-base --lr 5e-5 --batch 16 --epochs 3 --split repo --seed 42
    SW="--corpus real --real_path $WORK/swe/snapshots.jsonl --prune 1 --max_len 512"
    for s in 42 43 44; do
      run swe_base_repo_long_s$s   $SW $BASE --split repo --seed $s $LONG
    done
    run swe_base_traj_long_s42     $SW $BASE --split traj --seed 42 $LONG
    for s in 43 44; do
      run real_large_repo_long_s$s $R $LARGE --split repo --seed $s $LLONG --grad_ckpt 1
      run sim_large_long_s$s       --corpus sim --prune 1 $LARGE --scheme v1 --seed $s $LLONG
    done
    for s in 42 43 44; do
      run sim_base_long_s$s        --corpus sim --prune 1 $BASE --scheme v1 --seed $s $LONG
    done
    ;;
esac
echo "queue ${1:-first} finished $(date +%H:%M:%S)"

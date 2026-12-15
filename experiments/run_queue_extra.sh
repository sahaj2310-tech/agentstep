#!/usr/bin/env bash
# GPU work that follows the rev_core and rev_full queues of run_queue.sh:
# the shared-test leakage runs on the SWE-agent corpus, then the generative
# baseline and the latency measurement, which need an otherwise idle GPU.
# Usage: bash experiments/run_queue_extra.sh
set -u
PY="${AGENTSTEP_PY:-$HOME/.agv/Scripts/python.exe}"
WORK="${AGENTSTEP_WORK:-$HOME/.agentstep_work}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$WORK/logs"
export PYTHONIOENCODING=utf-8 TOKENIZERS_PARALLELISM=false

run() {
  local tag="$1"; shift
  if [ -f "$WORK/runs/$tag/summary.json" ]; then echo "skip $tag (done)"; return; fi
  echo "start $tag $(date +%H:%M:%S)"
  HF_HUB_OFFLINE=1 "$PY" "$HERE/train_encoder.py" --tag "$tag" "$@" > "$WORK/logs/$tag.log" 2>&1
  echo "end   $tag $(date +%H:%M:%S) exit $?"
  grep -h "TEST acc" "$WORK/logs/$tag.log" || tail -3 "$WORK/logs/$tag.log"
}

BASE="--model FacebookAI/xlm-roberta-base --lr 3e-5 --batch 16 --epochs 3"
LONG="--epochs 8 --evals_per_epoch 2 --patience 3"
SW="--corpus real --real_path $WORK/swe/snapshots.jsonl --prune 1 --max_len 512"
LARGE="--model FacebookAI/xlm-roberta-large --lr 1e-5 --batch 16 --epochs 3"
LLONG="--epochs 4 --evals_per_epoch 2 --patience 2"
# rerun of the rev_core run that ran out of memory after its first validation
run real_large_repo_long_s42 --corpus real --prune 1 --max_len 512 $LARGE --split repo --seed 42 $LLONG --grad_ckpt 1
run swe_base_leak_run_s42 $SW $BASE --split leak_run --seed 42 $LONG
run swe_base_leak_row_s42 $SW $BASE --split leak_row --seed 42 $LONG

echo "start mapping_llm $(date +%H:%M:%S)"
HF_HUB_OFFLINE=1 "$PY" "$HERE/mapping_check.py" --llm > "$WORK/logs/mapping_llm.log" 2>&1
echo "end   mapping_llm $(date +%H:%M:%S) exit $?"; tail -2 "$WORK/logs/mapping_llm.log"

for c in real sim; do
  sp=repo; [ "$c" = sim ] && sp=group
  if [ -f "$HERE/results/llm_$c.json" ]; then echo "skip llm_$c (done)"; continue; fi
  echo "start llm_$c $(date +%H:%M:%S)"
  HF_HUB_OFFLINE=1 "$PY" "$HERE/llm_baseline.py" --corpus $c --split $sp --n 2000 > "$WORK/logs/llm_$c.log" 2>&1
  echo "end   llm_$c $(date +%H:%M:%S) exit $?"; tail -3 "$WORK/logs/llm_$c.log"
done

echo "start latency $(date +%H:%M:%S)"
HF_HUB_OFFLINE=1 "$PY" "$HERE/latency.py" --run sim_large_long_s42 > "$WORK/logs/latency.log" 2>&1
echo "end   latency $(date +%H:%M:%S) exit $?"
echo "extra queue finished $(date +%H:%M:%S)"

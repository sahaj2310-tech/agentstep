#!/usr/bin/env bash
# CPU baselines for the resubmission: the six original baselines and the sequence
# and neighbour baselines on every split, leak condition and salt.
# Usage: bash experiments/run_cpu_baselines.sh [real|swe|sim]
set -u
PY="${AGENTSTEP_PY:-$HOME/.agv/Scripts/python.exe}"
WORK="${AGENTSTEP_WORK:-$HOME/.agentstep_work}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export PYTHONIOENCODING=utf-8
both() {  # corpus split [extra args]
  local c="$1" s="$2"; shift 2
  echo "== $c $s $* $(date +%H:%M:%S)"
  "$PY" "$HERE/baselines.py" --corpus "$c" --split "$s" "$@" 2>&1 | grep -v "^ *$" | tail -12
  "$PY" "$HERE/seq_baselines.py" --corpus "$c" --split "$s" "$@" 2>&1 | tail -12
}
case "${1:-real}" in
  real)
    for s in repo instance traj row leak_clean leak_issue leak_run leak_row; do both real $s; done
    for k in 7 11 13 17; do both real repo --salt $k; done
    ;;
  swe)
    for s in repo instance traj row; do both real $s --real_path "$WORK/swe/snapshots.jsonl" --label swe; done
    ;;
  sim)
    "$PY" "$HERE/baselines.py" --corpus sim --split group
    "$PY" "$HERE/baselines.py" --corpus sim --split row
    "$PY" "$HERE/seq_baselines.py" --corpus sim --split row
    ;;
esac

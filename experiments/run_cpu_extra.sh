#!/usr/bin/env bash
# CPU baselines that follow run_cpu_baselines.sh: the alternative (last-program)
# action mapping on OpenHands, and the shared-test leakage conditions on SWE-agent.
# Usage: bash experiments/run_cpu_extra.sh
set -u
PY="${AGENTSTEP_PY:-$HOME/.agv/Scripts/python.exe}"
WORK="${AGENTSTEP_WORK:-$HOME/.agentstep_work}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export PYTHONIOENCODING=utf-8
for s in repo traj; do
  echo "== realalt $s $(date +%H:%M:%S)"
  "$PY" "$HERE/baselines.py" --corpus real --split $s --real_path "$WORK/real/snapshots_lastprog.jsonl" --label realalt 2>&1 | tail -8
done
# labels corrected wherever the tool output contradicts the mapping rule (mapping_check.py --obs)
if [ -f "$WORK/real/snapshots_obsfix.jsonl" ]; then
  echo "== realobs repo $(date +%H:%M:%S)"
  "$PY" "$HERE/baselines.py" --corpus real --split repo --real_path "$WORK/real/snapshots_obsfix.jsonl" --label realobs 2>&1 | tail -8
  "$PY" "$HERE/seq_baselines.py" --corpus real --split repo --real_path "$WORK/real/snapshots_obsfix.jsonl" --label realobs 2>&1 | tail -8
fi
if [ -f "$WORK/swe/snapshots_obsfix.jsonl" ]; then
  echo "== sweobs repo $(date +%H:%M:%S)"
  "$PY" "$HERE/baselines.py" --corpus real --split repo --real_path "$WORK/swe/snapshots_obsfix.jsonl" --label sweobs 2>&1 | tail -8
  "$PY" "$HERE/seq_baselines.py" --corpus real --split repo --real_path "$WORK/swe/snapshots_obsfix.jsonl" --label sweobs 2>&1 | tail -8
fi
for s in leak_clean leak_issue leak_run leak_row; do
  echo "== swe $s $(date +%H:%M:%S)"
  "$PY" "$HERE/baselines.py" --corpus real --split $s --real_path "$WORK/swe/snapshots.jsonl" --label swe 2>&1 | tail -8
  "$PY" "$HERE/seq_baselines.py" --corpus real --split $s --real_path "$WORK/swe/snapshots.jsonl" --label swe 2>&1 | tail -8
done
echo "cpu extra finished $(date +%H:%M:%S)"

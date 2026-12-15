"""Label recovery on a second real scaffold: SWE-agent trajectories with text commands.

Source: nebius/SWE-agent-trajectories (CC BY 4.0), 80,036 runs of a SWE-agent
based agent on real GitHub issues. Unlike OpenHands, this agent writes its
command inside a fenced block of free text, so some assistant turns carry no
valid command. Such turns violate condition (i) of the structural rule when
the history only logs executed commands. This script measures how often that
happens and what it does to the rule, under the two loggings of
real_corpus.recovery_stats.

    python experiments/swe_agent_recovery.py --dir <folder with the parquet files>
"""
from __future__ import annotations

import argparse
import collections
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from real_corpus import classify_bash, recovery_stats  # noqa: E402

FENCE = re.compile(r"```(?:[a-zA-Z]*)\n(.*?)```", re.S)
READ = {"open", "goto", "scroll_up", "scroll_down"}
SEARCH = {"search_dir", "search_file"}


def command_of(text: str):
    blocks = FENCE.findall(text or "")
    if not blocks:
        return None
    cmd = blocks[-1].strip()
    return cmd or None


def classify(cmd: str) -> str:
    head = cmd.split()[0] if cmd.split() else ""
    if head in READ:
        return "read_file"
    if head in SEARCH:
        return "grep_search"
    if head == "find_file":
        return "glob_pattern"
    if head == "edit":
        return "edit_file"
    if head == "create":
        return "write_file"
    if head == "submit":
        return "respond_only"
    return classify_bash(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    import pyarrow.parquet as pq

    rec = {"raw": collections.Counter(), "per_turn": collections.Counter()}
    prof = collections.Counter()
    labels = collections.Counter()
    seen = 0
    for path in sorted(glob.glob(os.path.join(args.dir, "*.parquet"))):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=128, columns=["instance_id", "trajectory"]):
            for row in batch.to_pylist():
                seen += 1
                turns = []
                for m in row["trajectory"] or []:
                    if m.get("role") != "ai":
                        continue
                    cmd = command_of(m.get("text") or "")
                    if cmd is None:
                        turns.append({"label": "respond_only", "acts": [], "text_only": True})
                    else:
                        a = classify(cmd)
                        turns.append({"label": a, "acts": [a], "text_only": False})
                if not turns:
                    continue
                prof["trajectories"] += 1
                prof["turns"] += len(turns)
                mid = 0
                for i, t in enumerate(turns):
                    labels[t["label"]] += 1
                    if t["text_only"]:
                        last = i == len(turns) - 1
                        prof["text_only_last" if last else "text_only_mid"] += 1
                        mid += 0 if last else 1
                prof["trajectories_with_text_only_mid"] += int(mid > 0)
                recovery_stats(turns, rec)
                if args.limit and seen >= args.limit:
                    break
            if args.limit and seen >= args.limit:
                break
        if args.limit and seen >= args.limit:
            break
        print("%s: %d trajectories so far" % (os.path.basename(path), prof["trajectories"]), flush=True)

    res = {"source": "nebius/SWE-agent-trajectories", **dict(prof),
           "label_distribution": dict(labels.most_common()),
           "recovery": {m: {"resolved": rec[m]["resolved"], "correct": rec[m]["correct"],
                            "precision": rec[m]["correct"] / max(1, rec[m]["resolved"]),
                            "coverage": rec[m]["resolved"] / max(1, rec[m]["turns"]),
                            "ceiling": rec[m]["ceiling"] / max(1, rec[m]["turns"])} for m in rec}}
    common.save_json("swe_agent_recovery", res)
    print(res)


if __name__ == "__main__":
    main()

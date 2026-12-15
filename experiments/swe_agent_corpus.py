"""A second real forecasting corpus from another scaffold and model family (R2.1).

Source: nebius/SWE-agent-trajectories (CC BY 4.0), runs of SWE-agent driven by
fine-tuned LLaMA models on real GitHub issues. Commands are written inside a
fenced block of free text; they are mapped with the same rules as OpenHands
(swe_agent_recovery.classify) and serialized with the same r1 scheme, so the
forecasting pipeline runs unchanged.

    python experiments/swe_agent_corpus.py --dir <folder with the parquet files>
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from real_corpus import outcome, serialize_r1  # noqa: E402
from swe_agent_recovery import classify, command_of  # noqa: E402

ISSUE = re.compile(r"ISSUE:\s*(.*?)\s*(?:INSTRUCTIONS:|$)", re.S)


def repo_of(instance_id: str) -> str:
    return instance_id.rsplit("-", 1)[0]


def issue_of(msgs) -> str:
    first = next((m.get("text") or "" for m in msgs if m.get("role") == "user"), "")
    m = ISSUE.search(first)
    return " ".join((m.group(1) if m else first).split())


def parse_swe(msgs):
    """One turn per model message; the observation is the next user message."""
    turns = []
    for k, m in enumerate(msgs):
        if m.get("role") != "ai":
            continue
        obs = ""
        for n in msgs[k + 1:]:
            if n.get("role") == "user":
                obs = n.get("text") or ""
                break
            if n.get("role") == "ai":
                break
        cmd = command_of(m.get("text") or "")
        if cmd is None:
            turns.append({"label": "respond_only", "acts": [], "outs": [], "compact": "", "obs": "",
                          "text_only": True})
        else:
            a = classify(cmd)
            turns.append({"label": a, "acts": [a], "outs": [outcome(a, obs)],
                          "compact": "cmd: " + " ".join(cmd.split())[:160], "obs": obs, "text_only": False})
    return turns


def full_profile(data_dir: str) -> dict:
    """Corpus-level counts over every run, for the corpus table; adds them to swe_corpus_profile.json."""
    import pyarrow.parquet as pq
    issues, repos, lengths, acts = set(), set(), [], set()
    for path in sorted(glob.glob(os.path.join(data_dir, "*.parquet"))):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["instance_id", "trajectory"]):
            for row in batch.to_pylist():
                turns = parse_swe(row["trajectory"] or [])
                if not turns:
                    continue
                issues.add(row["instance_id"])
                repos.add(repo_of(row["instance_id"]))
                lengths.append(len(turns))
                acts.update(t["label"] for t in turns)
    full = {"runs": len(lengths), "issues": len(issues), "repositories": len(repos),
            "turns": int(sum(lengths)), "turns_mean": float(sum(lengths) / len(lengths)),
            "turns_max": int(max(lengths)), "actions_observed": len(acts)}
    try:
        prof = common.load_json("swe_corpus_profile")
    except FileNotFoundError:
        prof = {}
    prof["full_corpus"] = full
    common.save_json("swe_corpus_profile", prof)
    print(json.dumps(full, indent=1))
    return full


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--issue_fraction", type=float, default=0.07)
    ap.add_argument("--steps_per_traj", type=int, default=12)
    ap.add_argument("--profile_only", action="store_true",
                    help="only count issues, repositories and turns of the whole corpus")
    args = ap.parse_args()
    if args.profile_only:
        return full_profile(args.dir)
    out_dir = os.path.join(common.WORK, "swe")
    os.makedirs(out_dir, exist_ok=True)
    prof = collections.Counter()
    labels, models = collections.Counter(), collections.Counter()
    issues, repos, runs_of = set(), set(), collections.Counter()
    n_out = 0
    with io.open(os.path.join(out_dir, "snapshots.jsonl"), "w", encoding="utf-8", newline="\n") as out:
        for fi, path in enumerate(sorted(glob.glob(os.path.join(args.dir, "*.parquet")))):
            pf = pq.ParquetFile(path)
            ri = 0
            for batch in pf.iter_batches(batch_size=128,
                                         columns=["instance_id", "model_name", "target", "trajectory"]):
                for row in batch.to_pylist():
                    ri += 1
                    inst = row["instance_id"]
                    if common.unit_hash(inst, "swe-sample") >= args.issue_fraction:
                        continue
                    msgs = row["trajectory"] or []
                    turns = parse_swe(msgs)
                    if not turns:
                        continue
                    traj = "swe_%02d_%06d" % (fi, ri)
                    issue = issue_of(msgs)
                    prof["runs"] += 1
                    prof["resolved"] += int(bool(row.get("target")))
                    models[row.get("model_name")] += 1
                    issues.add(inst)
                    repos.add(repo_of(inst))
                    runs_of[inst] += 1
                    rng = random.Random(traj)
                    for n in sorted(rng.sample(range(len(turns)), min(args.steps_per_traj, len(turns)))):
                        labels[turns[n]["label"]] += 1
                        out.write(json.dumps({
                            "id": "%s-turn_%03d" % (traj, n + 1), "traj": traj, "instance": inst,
                            "repo": repo_of(inst), "turn": n + 1, "n_turns": len(turns),
                            "resolved": bool(row.get("target")), "model": row.get("model_name"),
                            "label": turns[n]["label"], "text": serialize_r1(repo_of(inst), issue, turns, n),
                        }, ensure_ascii=False) + "\n")
                        n_out += 1
            print("%s: %d runs, %d snapshots" % (os.path.basename(path), prof["runs"], n_out), flush=True)
    res = {"source": "nebius/SWE-agent-trajectories", "issue_fraction": args.issue_fraction,
           "runs": prof["runs"], "issues": len(issues), "repositories": len(repos),
           "runs_per_issue_mean": prof["runs"] / max(1, len(issues)),
           "resolved_share": prof["resolved"] / max(1, prof["runs"]), "snapshots": n_out,
           "models": dict(models.most_common()),
           "label_share": {k: v / n_out for k, v in labels.most_common()}}
    common.save_json("swe_corpus_profile", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

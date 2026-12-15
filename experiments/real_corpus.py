"""Build the real-trajectory corpus from public OpenHands agent logs.

Source: nebius/SWE-rebench-openhands-trajectories (CC BY 4.0), 67,074 runs of
the OpenHands agent (Qwen3-Coder-480B-A35B-Instruct) on real GitHub issues.

The script streams the parquet file in small batches and

1. maps every tool call onto the 14-action label set (Section III),
2. profiles all trajectories (steps, actions, text-only turns, multi-call turns),
3. replays the structural label-recovery rule of Section IV on snapshots built
   with the same six-action history window as the simulated corpus, both under
   the raw logging and under logging that records one entry per turn,
4. writes a modeling set: up to K sampled steps from each trajectory of a
   hash-selected subset of issues, serialized as text, with repository,
   issue and trajectory keys for grouped splitting.

    python experiments/real_corpus.py --parquet <path to trajectories.parquet>
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

HIST_WINDOW = 6          # actions retained per snapshot, as in the simulated corpus
SERIAL_HIST = 8          # actions shown to the model (matches scheme v1)

TEST_RUNNER = re.compile(
    r"(\bpytest\b|\bpy\.test\b|\bnosetests\b|\btox\b|\bnox\b|python[\d.]*\s+-m\s+(pytest|unittest|nose)\b"
    r"|runtests(\.py)?\b|manage\.py\s+test\b|\b(npm|yarn|pnpm)\s+(run\s+)?test\b"
    r"|\b(go|cargo|mvn|gradle|make|dotnet)\s+test\b|\b(jest|mocha|phpunit|rspec|vitest|ctest)\b)")
LINTERS = {"flake8", "pylint", "mypy", "ruff", "black", "isort", "pyflakes", "pycodestyle",
           "pyright", "eslint", "tsc", "shellcheck", "pydocstyle", "bandit"}
LINT_MODULE = re.compile(r"python[\d.]*\s+-m\s+(flake8|pylint|mypy|ruff|black|py_compile|pyflakes|compileall|isort)\b")
SEARCHERS = {"grep", "egrep", "fgrep", "rg", "ag", "ack"}
FINDERS = {"find", "fd", "locate"}
LISTERS = {"ls", "tree", "du", "dir"}
READERS = {"cat", "head", "tail", "less", "more", "nl", "sed", "awk", "bat", "wc", "xxd", "od"}
PREFIX = re.compile(r"^(timeout\s+\S+\s+|env\s+|sudo\s+|time\s+|nohup\s+|command\s+)+")
ASSIGN = re.compile(r"^(\w+=\S*\s+)+")
NAV = re.compile(r"^(cd|export|source|set|unset|clear|true|pushd|popd|\.)(\s|$)")


def classify_bash(cmd: str, pick: str = "first") -> str:
    """Map one shell command onto the label set by its primary program.

    The primary program is the first program of a compound command; ``pick="last"``
    uses the last one instead (sensitivity analysis of the mapping, R1.3).
    """
    c = (cmd or "").strip()
    if not c:
        return "run_bash"
    segs = [s.strip() for s in re.split(r"\s*(?:&&|;|\|\||\n)\s*", c)]
    segs = [s for s in segs if s and not NAV.match(s) and not re.fullmatch(r"\w+=\S*", s)]
    if not segs:
        return "run_bash"
    primary = segs[0] if pick == "first" else segs[-1]
    head = primary.split("|")[0].strip()
    head = ASSIGN.sub("", PREFIX.sub("", head))
    parts = head.split()
    if not parts:
        return "run_bash"
    prog = os.path.basename(parts[0])
    low = head.lower()
    if TEST_RUNNER.search(low):
        return "run_tests"
    if prog in LINTERS or LINT_MODULE.search(low):
        return "lint_or_typecheck"
    if prog in SEARCHERS or low.startswith("git grep"):
        return "grep_search"
    if prog in FINDERS:
        return "glob_pattern"
    if prog in LISTERS:
        return "list_directory"
    if (prog == "git" and re.search(r"\bgit\s+apply\b", low)) or prog == "patch":
        return "apply_patch"
    if prog == "sed" and re.search(r"(^|\s)-i", head):
        return "edit_file"
    if prog in ("cat", "echo", "printf", "tee") and (">>" in primary or re.search(r"tee\s+-a", primary)):
        return "edit_file"            # appending changes part of an existing file
    if prog in ("cat", "echo", "printf", "tee") and re.search(r">\s*[^\s&|>]", primary):
        return "write_file"
    if prog in READERS:
        return "read_file"
    return "run_bash"


def classify_call(name: str, args: dict, obs: str) -> str:
    if name == "execute_bash":
        return classify_bash(args.get("command", ""))
    if name == "str_replace_editor":
        cmd = args.get("command")
        if cmd == "view":
            o = obs or ""
            if "files and directories" in o[:200] or o.startswith("Here's the files"):
                return "list_directory"
            return "read_file"
        if cmd == "create":
            return "write_file"
        return "edit_file"            # str_replace, insert, undo_edit
    if name in ("think", "task_tracker"):
        return "plan_task"
    if name == "finish":
        return "respond_only"
    return "run_bash"


EXIT = re.compile(r"exit code (-?\d+)")
PYTEST_SUM = re.compile(r"(\d+) (passed|failed|error|errors)")


def outcome(action: str, obs: str) -> str:
    """Compress an observation to the same six tags as the simulated corpus."""
    o = (obs or "")
    tail = o[-400:].lower()
    m = EXIT.search(tail)
    code = int(m.group(1)) if m else None
    if action == "run_tests":
        counts = collections.Counter({k: int(n) for n, k in PYTEST_SUM.findall(tail)})
        if counts.get("passed") and (counts.get("failed") or counts.get("error") or counts.get("errors")):
            return "mixed"
        if counts.get("passed"):
            return "pass"
        if counts.get("failed") or counts.get("error") or counts.get("errors") or (code not in (None, 0)):
            return "fail"
        return "ok"
    if action == "grep_search":
        body = re.sub(r"\[The command completed.*", "", o, flags=re.S).strip()
        return "hit" if body else "none"
    if o.lstrip().lower().startswith("error") or "error:" in o[:200].lower():
        return "fail"
    if code not in (None, 0):
        return "fail"
    return "ok"


def issue_text(first_user: str) -> str:
    m = re.search(r"<issue_description>(.*?)</issue_description>", first_user or "", re.S)
    t = m.group(1) if m else (first_user or "")
    return " ".join(t.split())


def compact_call(name: str, args: dict) -> str:
    if name == "execute_bash":
        return "bash: " + " ".join(str(args.get("command", "")).split())[:160]
    if name == "str_replace_editor":
        return "editor %s %s" % (args.get("command", ""), args.get("path", ""))
    if name == "think":
        return "think"
    if name == "task_tracker":
        return "task_tracker " + str(args.get("command", ""))
    if name == "finish":
        return "finish"
    return name


def parse_trajectory(msgs):
    """Return the issue text and a list of turns.

    Each assistant message is one turn. A turn holds the action of its first
    tool call (or respond_only when it has none), the actions of all its calls,
    the compact text of the first call, and the observation that followed.
    """
    obs_by_id = {}
    first_user = None
    for m in msgs:
        role = m.get("role")
        if role == "user" and first_user is None:
            first_user = m.get("content") or ""
        if role == "tool" and m.get("tool_call_id"):
            obs_by_id[m["tool_call_id"]] = m.get("content") or ""
    turns = []
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        acts, outs, compact, last_obs = [], [], "", ""
        for c in calls:
            fn = c.get("function") or {}
            name = fn.get("name", "")
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except Exception:
                args = {}
            obs = obs_by_id.get(c.get("id"), "")
            a = classify_call(name, args, obs)
            acts.append(a)
            outs.append(outcome(a, obs))
            if not compact:
                compact = compact_call(name, args)
                last_obs = obs
        if not calls:
            turns.append({"label": "respond_only", "acts": [], "outs": [], "compact": "", "obs": "",
                          "text_only": True})
        else:
            turns.append({"label": acts[0], "acts": acts, "outs": outs, "compact": compact,
                          "obs": last_obs, "text_only": False})
    return issue_text(first_user or ""), turns


BOILER = re.compile(r"\[(Current working directory|Python interpreter|Command finished)[^\]]*\]")


def clip_obs(obs: str, head: int = 300, tail: int = 300) -> str:
    """Keep the start and the end of an observation, where summaries and exit codes live."""
    o = " ".join(BOILER.sub(" ", obs or "").split())
    if len(o) <= head + tail:
        return o
    return o[:head] + " ... " + o[-tail:]


def serialize_r1(repo, issue, turns, n):
    """Text the model sees before turn n (0-based); mirrors scheme v1."""
    hist = []
    for t in turns[:n]:
        for a, o in zip(t["acts"], t["outs"]):
            hist.append("%s(%s)" % (a, o))
    prev = turns[n - 1] if n > 0 else None
    parts = ["[TURN] %d [REPO] %s" % (n + 1, repo),
             "[TASK] " + issue[:600],
             "[HIST] " + (" > ".join(hist[-SERIAL_HIST:]) if hist else "none")]
    if prev is not None and not prev["text_only"]:
        parts.append("[LAST] " + prev["compact"])
        parts.append("[OBS] " + clip_obs(prev["obs"]))
    elif prev is not None:
        parts.append("[LAST] text reply")
    return "\n".join(parts)


def recovery_stats(turns, stats):
    """Replay the label-recovery rule on one trajectory under two loggings.

    raw:      the history records one entry per executed tool call and nothing
              for a text-only turn (the convention of the simulated corpus).
    per_turn: the history records exactly one entry per turn, including
              text-only turns, which satisfies condition (i) by construction.
    """
    for mode in ("raw", "per_turn"):
        hist_by_turn = []        # history visible at the start of each turn
        log = []
        for t in turns:
            hist_by_turn.append(list(log[-HIST_WINDOW:]))
            if mode == "raw":
                log.extend(t["acts"])
            else:
                log.append(t["label"])
        for n in range(len(turns) - 1):
            later = hist_by_turn[n + 1]
            if not later:
                continue
            guess = later[-1]
            stats[mode]["resolved"] += 1
            stats[mode]["correct"] += int(guess == turns[n]["label"])
        stats[mode]["turns"] += len(turns)
        stats[mode]["ceiling"] += max(0, len(turns) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out_dir", default=os.path.join(common.WORK, "real"))
    ap.add_argument("--issue_fraction", type=float, default=0.12,
                    help="share of issues whose trajectories enter the modeling set")
    ap.add_argument("--steps_per_traj", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import pyarrow.parquet as pq

    os.makedirs(args.out_dir, exist_ok=True)
    pf = pq.ParquetFile(args.parquet)
    cols = ["trajectory_id", "instance_id", "repo", "trajectory", "resolved", "exit_status"]
    prof = collections.Counter()
    act_count = collections.Counter()
    tool_count = collections.Counter()
    steps_hist = []
    per_issue = collections.Counter()
    per_repo = collections.Counter()
    rec = {"raw": collections.Counter(), "per_turn": collections.Counter()}
    text_only_mid = text_only_last = multi_call_turns = total_turns = 0
    out_path = os.path.join(args.out_dir, "snapshots.jsonl")
    n_out = 0
    t0 = time.time()
    with io.open(out_path, "w", encoding="utf-8", newline="\n") as out:
        seen = 0
        for batch in pf.iter_batches(batch_size=args.batch, columns=cols):
            for row in batch.to_pylist():
                seen += 1
                msgs = row["trajectory"] or []
                for m in msgs:
                    if m.get("role") == "assistant":
                        for c in (m.get("tool_calls") or []):
                            tool_count[(c.get("function") or {}).get("name", "")] += 1
                issue, turns = parse_trajectory(msgs)
                if not turns:
                    prof["empty"] += 1
                    continue
                prof["trajectories"] += 1
                prof["resolved"] += int(bool(row.get("resolved")))
                per_issue[row["instance_id"]] += 1
                per_repo[row["repo"]] += 1
                steps_hist.append(len(turns))
                for i, t in enumerate(turns):
                    act_count[t["label"]] += 1
                    total_turns += 1
                    if t["text_only"]:
                        if i == len(turns) - 1:
                            text_only_last += 1
                        else:
                            text_only_mid += 1
                    if len(t["acts"]) > 1:
                        multi_call_turns += 1
                recovery_stats(turns, rec)

                if common.unit_hash(row["instance_id"], "real-sample") < args.issue_fraction:
                    rng = random.Random(row["trajectory_id"])
                    k = min(args.steps_per_traj, len(turns))
                    for n in sorted(rng.sample(range(len(turns)), k)):
                        out.write(json.dumps({
                            "id": "%s-turn_%03d" % (row["trajectory_id"], n + 1),
                            "traj": row["trajectory_id"], "instance": row["instance_id"],
                            "repo": row["repo"], "turn": n + 1, "n_turns": len(turns),
                            "resolved": bool(row.get("resolved")),
                            "label": turns[n]["label"],
                            "text": serialize_r1(row["repo"], issue, turns, n),
                        }, ensure_ascii=False) + "\n")
                        n_out += 1
                if args.limit and seen >= args.limit:
                    break
            print("\r%d trajectories, %d snapshots written, %.0f s" % (seen, n_out, time.time() - t0),
                  end="", flush=True)
            if args.limit and seen >= args.limit:
                break
    print()

    steps_hist.sort()
    res = {
        "source": "nebius/SWE-rebench-openhands-trajectories",
        "trajectories": prof["trajectories"], "empty": prof["empty"],
        "resolved_share": prof["resolved"] / max(1, prof["trajectories"]),
        "issues": len(per_issue), "repositories": len(per_repo),
        "trajectories_per_issue_mean": prof["trajectories"] / max(1, len(per_issue)),
        "turns_total": total_turns,
        "turns_per_trajectory": {"mean": sum(steps_hist) / len(steps_hist),
                                 "median": steps_hist[len(steps_hist) // 2],
                                 "max": steps_hist[-1]},
        "label_distribution": dict(act_count.most_common()),
        "tool_calls": dict(tool_count.most_common()),
        "text_only_turns_mid": text_only_mid, "text_only_turns_last": text_only_last,
        "multi_call_turns": multi_call_turns,
        "recovery": {m: {"resolved": rec[m]["resolved"], "correct": rec[m]["correct"],
                         "precision": rec[m]["correct"] / max(1, rec[m]["resolved"]),
                         "coverage": rec[m]["resolved"] / max(1, rec[m]["turns"]),
                         "ceiling": rec[m]["ceiling"] / max(1, rec[m]["turns"])}
                     for m in rec},
        "modeling_set": {"issue_fraction": args.issue_fraction,
                         "steps_per_trajectory": args.steps_per_traj, "snapshots": n_out},
    }
    common.save_json("real_profile", res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("tool_calls",)}, indent=1))


if __name__ == "__main__":
    main()

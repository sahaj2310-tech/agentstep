"""Validation material for the rule-based action mapping (reviewer comments R1.3, R2.2).

One pass over the OpenHands trajectories:

1. draws a stratified sample of 400 assistant turns (at least 120 run_bash turns,
   at least 60 compound shell commands, and at least 10 turns, or all, of every
   observed action) and writes it, with the rule's labels, to a workbook that
   mapping_check.py --llm labels independently;
2. profiles the commands that the rules map to run_bash, by primary program;
3. relabels every modeling snapshot with the last program of a compound command
   instead of the first, for a sensitivity analysis of the mapping.

    python experiments/mapping_sample.py --parquet <trajectories.parquet>
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import re
import sys
from typing import Dict, List, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from real_corpus import ASSIGN, BOILER, NAV, PREFIX, classify_bash, parse_trajectory  # noqa: E402

COMPOUND = re.compile(r"&&|;|\|\||\|")
OUT_DIR = os.path.join(common.REPO, "Paper", "Resubmission", "annotation")
INSTALL = {"pip", "pip3", "conda", "apt", "apt-get", "npm", "yarn", "pnpm", "poetry", "uv", "gem", "cargo"}
FILE_OPS = {"mkdir", "cp", "mv", "rm", "chmod", "touch", "ln", "rmdir", "tar", "unzip", "zip"}
PRINTERS = {"echo", "printf"}


def draw_mapping_sample(turns: Sequence[Dict], n: int = 400, seed: int = common.SEED,
                        min_class: int = 10, min_bash: int = 120, min_compound: int = 60) -> List[Dict]:
    """Stratified, hash-ordered sample of turns; deterministic for a given pool and seed."""
    order = sorted(turns, key=lambda t: common.unit_hash(t["id"], "map", seed))
    chosen, seen = [], set()

    def take(pred, k):
        have = sum(1 for t in chosen if pred(t))
        for t in order:
            if have >= k:
                break
            if t["id"] not in seen and pred(t):
                chosen.append(t)
                seen.add(t["id"])
                have += 1

    for label in sorted({t["label"] for t in turns}):
        take(lambda t, a=label: t["label"] == a, min_class)
    take(lambda t: t["label"] == "run_bash", min_bash)
    take(lambda t: t["compound"], min_compound)
    take(lambda t: True, n)
    return sorted(chosen[:n], key=lambda t: t["id"])


def bash_program(cmd: str) -> str:
    """Coarse category of the primary program of a shell command that maps to run_bash."""
    segs = [s.strip() for s in re.split(r"\s*(?:&&|;|\|\||\n)\s*", (cmd or "").strip())]
    segs = [s for s in segs if s and not NAV.match(s) and not re.fullmatch(r"\w+=\S*", s)]
    if not segs:
        return "navigation_only"
    head = ASSIGN.sub("", PREFIX.sub("", segs[0].split("|")[0].strip()))
    parts = head.split()
    if not parts:
        return "navigation_only"
    prog = os.path.basename(parts[0])
    if re.fullmatch(r"python[\d.]*", prog):
        if len(parts) > 1 and parts[1] == "-c":
            return "python_inline"
        if len(parts) > 1 and parts[1] == "-m" and len(parts) > 2 and parts[2] in INSTALL:
            return "install"
        return "python_script"
    if prog in INSTALL:
        return "install"
    if prog == "git":
        return "git"
    if prog in FILE_OPS:
        return "file_ops"
    if prog in PRINTERS:
        return "print"
    return "other"


def _first_call(msg):
    calls = msg.get("tool_calls") or []
    if not calls:
        return None, {}
    fn = calls[0].get("function") or {}
    raw = fn.get("arguments") or "{}"
    try:
        args = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except Exception:
        args = {}
    return fn.get("name", ""), args


def _describe(name, args):
    if name == "execute_bash":
        return str(args.get("command", ""))[:1000]
    if name == "str_replace_editor":
        extra = args.get("old_str") or args.get("file_text") or args.get("new_str") or ""
        return ("%s %s %s" % (args.get("command", ""), args.get("path", ""),
                              " ".join(str(extra).split())[:200])).strip()
    if name == "think":
        return " ".join(str(args.get("thought", "")).split())[:300]
    return (name + " " + json.dumps(args, ensure_ascii=False))[:300]


def write_workbooks(sample):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    os.makedirs(OUT_DIR, exist_ok=True)
    cols_full = ["id", "tool", "command", "obs_head", "rule_label"]
    for fname, cols in (("mapping_sample_key.xlsx", cols_full),):
        wb = Workbook()
        ws = wb.active
        ws.title = "turns"
        ws.append(cols)
        for c in ws[1]:
            c.font = Font(bold=True)
        for t in sample:
            row = {"id": t["id"], "tool": t["tool"], "command": t["command"], "obs_head": t["obs_head"],
                   "rule_label": t["label"]}
            ws.append([row.get(c, "") for c in cols])
        for col, width in zip("ABCDEFGHI", (34, 18, 70, 60, 18, 18, 18, 18, 30)):
            ws.column_dimensions[col].width = width
        for r in ws.iter_rows(min_row=2):
            for c in r:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        ws2 = wb.create_sheet("actions")
        ws2.append(["label", "meaning"])
        from llm_baseline import MEANING
        for a in common.ACTIONS:
            ws2.append([a, MEANING[a]])
        wb.save(os.path.join(OUT_DIR, fname))


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--run_fraction", type=float, default=0.02)
    args = ap.parse_args()

    model_ids = {}
    snap_path = os.path.join(common.WORK, "real", "snapshots.jsonl")
    for line in io.open(snap_path, encoding="utf-8"):
        r = json.loads(line)
        model_ids.setdefault(r["traj"], set()).add(r["turn"])

    pool, prog = [], collections.Counter()
    compound_first_last = collections.Counter()
    alt = {}
    n_bash = n_compound = 0
    pf = pq.ParquetFile(args.parquet)
    for batch in pf.iter_batches(batch_size=64, columns=["trajectory_id", "trajectory"]):
        for row in batch.to_pylist():
            msgs = row["trajectory"] or []
            _, turns = parse_trajectory(msgs)
            assistants = [m for m in msgs if m.get("role") == "assistant"]
            pick = common.unit_hash(row["trajectory_id"], "map-run") < args.run_fraction
            wanted = model_ids.get(row["trajectory_id"], set())
            obs_by_id = {m["tool_call_id"]: m.get("content") or "" for m in msgs
                         if m.get("role") == "tool" and m.get("tool_call_id")}
            for n, (m, t) in enumerate(zip(assistants, turns)):
                name, a = _first_call(m)
                cmd = str(a.get("command", "")) if name == "execute_bash" else ""
                is_comp = bool(cmd and COMPOUND.search(cmd))
                if name == "execute_bash":
                    n_bash += 1
                    if t["label"] == "run_bash":
                        prog[bash_program(cmd)] += 1
                    if is_comp:
                        n_compound += 1
                        compound_first_last[classify_bash(cmd) == classify_bash(cmd, "last")] += 1
                if (n + 1) in wanted:
                    lab = classify_bash(cmd, "last") if name == "execute_bash" else t["label"]
                    alt["%s-turn_%03d" % (row["trajectory_id"], n + 1)] = lab
                if pick and name is not None:
                    calls = m.get("tool_calls") or []
                    obs = obs_by_id.get(calls[0].get("id"), "") if calls else ""
                    pool.append({"id": "%s-turn_%03d" % (row["trajectory_id"], n + 1), "tool": name,
                                 "command": _describe(name, a),
                                 "obs_head": " ".join(BOILER.sub(" ", obs).split())[:300],
                                 "label": t["label"], "compound": is_comp})
    sample = draw_mapping_sample(pool)
    write_workbooks(sample)

    out_alt = os.path.join(common.WORK, "real", "snapshots_lastprog.jsonl")
    changed = 0
    with io.open(out_alt, "w", encoding="utf-8", newline="\n") as f:
        for line in io.open(snap_path, encoding="utf-8"):
            r = json.loads(line)
            new = alt.get(r["id"], r["label"])
            changed += int(new != r["label"])
            r["label"] = new
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total_bash_label = sum(prog.values())
    res = {
        "pool_turns": len(pool), "sample": len(sample),
        "sample_labels": dict(collections.Counter(t["label"] for t in sample).most_common()),
        "sample_compound": sum(t["compound"] for t in sample),
        "bash_calls": n_bash, "compound_share_of_bash": n_compound / max(1, n_bash),
        "compound_first_last_disagree_share": compound_first_last[False] / max(1, n_compound),
        "run_bash_programs": {k: v / total_bash_label for k, v in prog.most_common()},
        "run_bash_total": total_bash_label,
        "lastprog_changed_snapshots": changed, "lastprog_changed_share": changed / 69900,
    }
    common.save_json("mapping_profile", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

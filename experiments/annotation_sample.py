"""Draw a stratified sample of shell turns for manual annotation of the action mapping (R1.3, R2.2).

The sample comes from the modeling snapshots of both scaffolds: for each snapshot whose target turn
is a shell command, the command and its output. Within each scaffold the strata are the actions the
rules assign; run_bash, the action the reviewer questioned, gets a fixed share, and the other strata
share the rest in proportion to their size with a floor, so rare actions are seen too. Each item keeps
the weight (stratum size / items drawn) that turns the sample back into corpus-level estimates.

Annotators see only the command and the output, never the rule's label: the key goes to
experiments/results/annotation_key.json, outside the annotation folder.

    python experiments/annotation_sample.py --out <annotation folder>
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
from typing import Dict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

ACTIONS_HELP = [
    ("read_file", "Show the contents of a file or part of one (cat, head, tail, sed -n, nl)."),
    ("grep_search", "Search inside files for a text or pattern (grep, rg, git grep)."),
    ("list_directory", "List what a directory contains (ls, tree, du)."),
    ("glob_pattern", "Find files by name or path pattern (find, locate)."),
    ("web_search", "Search or download something from the web (curl or wget of a web page)."),
    ("edit_file", "Change part of an existing file (sed -i, appending with >>, an in-place script that "
                  "rewrites some lines)."),
    ("write_file", "Create a new file or replace a whole file (cat > file, echo > file, a heredoc)."),
    ("apply_patch", "Apply a diff or patch (git apply, patch)."),
    ("run_bash", "Run any other command or program: a reproduction or debugging script, python -c, "
                 "installing packages, git status or diff, moving or deleting files, and so on."),
    ("run_tests", "Run tests: a test runner, a test file, or a script whose job is to run test cases."),
    ("lint_or_typecheck", "Run a linter, formatter, or type checker (flake8, pylint, mypy, ruff, black, "
                          "pyflakes, py_compile)."),
    ("ask_user", "Ask the user a question (not expected in shell commands)."),
    ("plan_task", "Plan or think without acting (not expected in shell commands)."),
    ("respond_only", "Reply in text without a tool call (not expected in shell commands)."),
]
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def allocate(pop: Dict[str, int], total: int, focus: str, focus_n: int, floor: int) -> Dict[str, int]:
    """Items to draw from each stratum: ``focus_n`` from the focus stratum, at least ``floor`` from
    every other one (or all it holds), and the rest in proportion to stratum size."""
    a = {s: 0 for s in pop}
    a[focus] = min(focus_n, pop.get(focus, 0))
    others = [s for s in pop if s != focus]
    for s in others:
        a[s] = min(floor, pop[s])
    left = total - sum(a.values())
    room = {s: pop[s] - a[s] for s in others}
    while left > 0 and any(room.values()):
        tot = sum(room.values())
        share = {s: left * room[s] / tot for s in others if room[s]}
        add = {s: min(int(v), room[s]) for s, v in share.items()}
        given = sum(add.values())
        if given == 0:                      # hand out the remainder by the largest fractions
            for s in sorted(share, key=lambda s: share[s] - int(share[s]), reverse=True)[:left]:
                add[s] = add.get(s, 0) + 1
            given = sum(add.values())
        for s, k in add.items():
            a[s] += k
            room[s] -= k
        left -= given
    return a


def clip_output(text: str, head: int = 30, tail: int = 10, max_chars: int = 4000) -> str:
    """Tool output as an annotator sees it: the first and last lines, without control characters."""
    lines = CONTROL.sub("", text or "").splitlines()
    if len(lines) > head + tail:
        lines = lines[:head] + ["[... %d lines omitted ...]" % (len(lines) - head - tail)] + lines[-tail:]
    out = "\n".join(lines)
    return out if len(out) <= max_chars else out[:max_chars] + "\n[... output cut ...]"


def modeled_turns(corpus_dir: str):
    wanted = collections.defaultdict(set)
    for line in io.open(os.path.join(corpus_dir, "snapshots.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        wanted[r["traj"]].add(r["turn"])
    return wanted


def write_workbook(path: str, items, title: str):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "Annotate"
    head = ["item", "scaffold", "command", "output (start and end)", "label", "unsure (x)", "comment"]
    ws.append(head)
    for it in items:
        ws.append([it["item"], it["scaffold"], CONTROL.sub("", it["command"]), it["output"], "", "", ""])
    widths = [7, 11, 60, 90, 20, 10, 30]
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    bold, fill = Font(bold=True), PatternFill("solid", fgColor="FFF2CC")
    for c in ws[1]:
        c.font = bold
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        row[4].fill = fill
        row[5].fill = fill
    ws.freeze_panes = "C2"
    dv = DataValidation(type="list", formula1='"%s"' % ",".join(a for a, _ in ACTIONS_HELP), allow_blank=True,
                        showErrorMessage=True, errorTitle="Not an action", error="Pick one of the 14 actions.")
    ws.add_data_validation(dv)
    dv.add("E2:E%d" % (len(items) + 1))
    ref = wb.create_sheet("Actions")
    ref.append(["action", "use it when the command mainly does this"])
    for a, h in ACTIONS_HELP:
        ref.append([a, h])
    ref.column_dimensions["A"].width = 20
    ref.column_dimensions["B"].width = 110
    for c in ref[1]:
        c.font = bold
    wb.properties.title = title
    wb.properties.creator = ""
    wb.save(path)


def main():
    from mapping_check import obs_signature, openhands_shell_turns, swe_shell_turns
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="annotation folder (gets the workbooks, never the key)")
    ap.add_argument("--key", default=os.path.join(HERE, "results", "annotation_key.json"))
    ap.add_argument("--n_per_scaffold", type=int, default=100)
    ap.add_argument("--focus_n", type=int, default=40)
    ap.add_argument("--floor", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--second_n", type=int, default=50, help="items the optional second person labels")
    ap.add_argument("--parquet", default=os.path.join(common.WORK, "raw", "openhands", "trajectories.parquet"))
    ap.add_argument("--swe_dir", default=os.path.join(common.WORK, "raw", "sweagent", "data"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    picked = []
    for scaffold, corpus, turns in (("OpenHands", "real", lambda: openhands_shell_turns(args.parquet)),
                                    ("SWE-agent", "swe", lambda: swe_shell_turns(args.swe_dir))):
        wanted = modeled_turns(os.path.join(common.WORK, corpus))
        strata = collections.defaultdict(list)
        for tid, k, rule, obs, cmd in turns():
            if k in wanted.get(tid, ()):
                strata[rule].append({"traj": tid, "turn": k, "rule": rule, "command": cmd.strip(),
                                     "output": clip_output(obs), "signature": obs_signature(obs)})
        pop = {s: len(v) for s, v in strata.items()}
        alloc = allocate(pop, args.n_per_scaffold, "run_bash", args.focus_n, args.floor)
        print(scaffold, "population", dict(sorted(pop.items())), "drawn", dict(sorted(alloc.items())))
        for s, k in alloc.items():
            for it in rng.sample(strata[s], k):
                it.update(scaffold=scaffold, stratum_pop=pop[s], stratum_n=k, stratum_weight=pop[s] / k)
                picked.append(it)
    rng.shuffle(picked)
    for i, it in enumerate(picked, 1):
        it["item"] = i
    os.makedirs(args.out, exist_ok=True)
    ap_n = min(args.second_n, len(picked))
    write_workbook(os.path.join(args.out, "1_annotation.xlsx"), picked, "Action annotation")
    write_workbook(os.path.join(args.out, "2_optional_second_person.xlsx"), picked[:ap_n],
                   "Action annotation, optional second person")
    key = {str(it["item"]): {k: it[k] for k in ("scaffold", "traj", "turn", "rule", "signature", "stratum_pop",
                                                "stratum_n", "stratum_weight")} for it in picked}
    with io.open(args.key, "w", encoding="utf-8") as f:
        json.dump(key, f, indent=1)
    print("wrote %d items to %s; key in %s" % (len(picked), args.out, args.key))


if __name__ == "__main__":
    main()

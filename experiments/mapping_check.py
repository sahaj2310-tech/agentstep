"""Validation of the rule-based action mapping against independent evidence (R1.3, R2.2).

Structured tool calls (the editor's view, create, and str_replace commands, think,
finish, and the SWE-agent file commands) map onto the action set by their names,
which the scaffold defines. Shell commands are the only calls whose action the rules
infer, by parsing the command. Two checks test that inference against evidence the
rules never read.

1. Observation check (--obs): the output a tool returned identifies the program that
   produced it whenever it carries a recognizable signature, such as a pytest or
   unittest summary, a linter or type-checker report, or grep-style ``file:line:``
   matches. Over every shell turn of both scaffolds, we compare the rule's label with
   the label implied by the output. Turns without a signature are counted but not
   scored.
2. Independent labeler (--llm): a code language model, given the written annotation
   guide and the raw tool call with the start of its output, labels the stratified
   sample of 400 turns drawn by mapping_sample.py; we report its agreement with the
   rule (Cohen's kappa) and the disagreements.

Both write into results/mapping_check.json.

    python experiments/mapping_check.py --obs
    python experiments/mapping_check.py --llm
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import os
import re
import sys
from typing import Dict, Iterable, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

OUT = os.path.join(common.RESULTS, "mapping_check.json")
SIGNED = ("run_tests", "lint_or_typecheck", "grep_search")

TEST_SIG = [re.compile(p, re.M) for p in (
    r"=+ test session starts =+",
    r"^collected \d+ items?",
    r"=+ [^=\n]*\b\d+ (passed|failed|errors?)\b[^=\n]* in [\d.]+s",
    r"^Ran \d+ tests? in [\d.]+s",
)]
LINT_SIG = [re.compile(p, re.M) for p in (
    r"Success: no issues found in \d+ source files?",
    r"^Found \d+ errors? in \d+ files?",
    r"Your code has been rated at",
    r"^All checks passed!",
    r"^\S+\.pyi?:\d+:\d+: [A-Z]+\d{3,4}\b",
    r"^\S+\.pyi?:\d+: (error|note|warning):",
    r"\d+ files? would be reformatted|^would reformat |^All done! ",
    # pyflakes prints file:line[:col]: message, with messages from a fixed catalogue
    r"^\S+\.pyi?:\d+:(\d+:)? .*(imported but unused|undefined name|redefinition of unused|"
    r"assigned to but never used|unable to detect undefined names|f-string is missing placeholders|"
    r"may be undefined, or defined from star imports)",
)]
GREP_LINE = re.compile(r"^[\w./-]+\.\w+:\d+[:-]")
NOISE = re.compile(r"^\s*(\[The command .*\]|\[Current working directory.*\]|\[Python interpreter.*\]|"
                   r"\[Command finished.*\]|\(Open file: .*\)|\(Current directory: .*\)|bash-\$.*)\s*$")


def obs_signature(obs: str) -> Optional[str]:
    """Action implied by a tool output, or None when the output carries no clear signature."""
    lines = [ln for ln in (obs or "").splitlines() if ln.strip() and not NOISE.match(ln)]
    if not lines:
        return None
    text = "\n".join(lines)
    if any(p.search(text) for p in TEST_SIG):
        return "run_tests"
    if any(p.search(text) for p in LINT_SIG):
        return "lint_or_typecheck"
    if len(lines) >= 2 and sum(bool(GREP_LINE.match(ln)) for ln in lines) >= 0.8 * len(lines):
        return "grep_search"
    return None


# test runners that the rules of real_corpus.TEST_RUNNER do not list
UNLISTED_RUNNER = re.compile(r"(?:^|[\s/;&|(])(?:python[\d.]*\s+-m\s+)?(?:nose2|trial|stestr|green|ward|behave)\b")
# programs that run a script, module, or build target the agent names
SCRIPT_HOST = {"python", "python2", "python3", "make", "bash", "sh", "invoke"}


def primary_program(cmd: str) -> str:
    """The program the rules classify a shell command by: the first one after directory changes,
    environment settings, and wrappers such as timeout."""
    from real_corpus import ASSIGN, NAV, PREFIX
    segs = [s.strip() for s in re.split(r"\s*(?:&&|;|\|\||\n)\s*", (cmd or "").strip())]
    segs = [s for s in segs if s and not NAV.match(s) and not re.fullmatch(r"\w+=\S*", s)]
    if not segs:
        return ""
    head = ASSIGN.sub("", PREFIX.sub("", segs[0].split("|")[0].strip())).split()
    return re.sub(r"[\d.]+$", "", os.path.basename(head[0])) if head else ""


def disagreement_cause(rule: str, sig: str, cmd: str) -> str:
    """Why a rule label and an output signature differ.

    ``unlisted_test_runner``: a test runner missing from the rules' list, a rule omission.
    ``suite_run_by_script``: a test summary printed by a script, module, or build target the agent
    ran by name (a reproduction script that calls unittest, ``python run_tests.py``, ``make unit``);
    the rules classify by program and label these run_bash. ``report_like_output``: a script or
    linter printed text that resembles a linter report or search matches. ``other``: the rest.
    """
    if sig == "run_tests" and rule == "run_bash":
        if UNLISTED_RUNNER.search(cmd or ""):
            return "unlisted_test_runner"
        prog = primary_program(cmd)
        if prog in SCRIPT_HOST or prog.endswith((".py", ".sh")):
            return "suite_run_by_script"
    if rule in ("run_bash", "lint_or_typecheck") and sig in ("lint_or_typecheck", "grep_search"):
        return "report_like_output"
    return "other"


def observation_check(records: Iterable[Tuple[str, str, str]], examples: int = 3) -> Dict:
    """Compare rule labels with output signatures.

    ``records`` holds (rule label, tool output, command) for shell turns. For each
    signature, ``n_signature`` counts outputs that carry it and ``rule_agrees`` those
    the rule labels the same way; ``n_rule`` counts turns the rule gives that label and
    ``rule_with_signature`` those whose output carries the matching signature.
    """
    per: Dict[str, Dict] = {c: {"n_signature": 0, "rule_agrees": 0, "n_rule": 0, "rule_with_signature": 0} for c in SIGNED}
    dis = collections.Counter()
    causes = collections.Counter()
    ex = collections.defaultdict(list)
    n = n_sig = agree = 0
    for rule, obs, cmd in records:
        n += 1
        sig = obs_signature(obs)
        if rule in per:
            per[rule]["n_rule"] += 1
            if sig == rule:
                per[rule]["rule_with_signature"] += 1
        if sig is None:
            continue
        n_sig += 1
        per[sig]["n_signature"] += 1
        if rule == sig:
            per[sig]["rule_agrees"] += 1
            agree += 1
        else:
            dis[(rule, sig)] += 1
            causes[disagreement_cause(rule, sig, cmd)] += 1
            if len(ex[(rule, sig)]) < examples:
                ex[(rule, sig)].append(" ".join(str(cmd).split())[:160])
    for c in per.values():
        c["agreement"] = c["rule_agrees"] / c["n_signature"] if c["n_signature"] else None
        c["signature_share_of_rule"] = c["rule_with_signature"] / c["n_rule"] if c["n_rule"] else None
    return {"n_turns": n, "n_with_signature": n_sig, "agreement": agree / n_sig if n_sig else None,
            "per_signature": per, "causes": dict(causes),
            "disagreements": [{"rule": r, "signature": s, "count": k, "examples": ex[(r, s)]}
                              for (r, s), k in dis.most_common()]}


def relabel_by_output(turns, wanted) -> Dict[str, str]:
    """Snapshot ids whose target label the tool output contradicts, with the label the output implies.

    ``turns`` holds (run id, 1-based turn, rule label, output, command); only turns in ``wanted``
    (run id -> set of modeled turns) are considered.
    """
    fix = {}
    for tid, k, rule, obs, _ in turns:
        if k in wanted.get(tid, ()):
            sig = obs_signature(obs)
            if sig is not None and sig != rule:
                fix["%s-turn_%03d" % (tid, k)] = sig
    return fix


def check_and_relabel(turns, corpus_dir: str):
    """Observation check over (run id, turn, rule, output, command) shell turns, and a copy of the
    corpus's snapshots.jsonl, snapshots_obsfix.jsonl, whose labels follow the output wherever it
    contradicts the rule. Returns the check and a summary of the relabeling."""
    snap = os.path.join(corpus_dir, "snapshots.jsonl")
    wanted = collections.defaultdict(set)
    for line in io.open(snap, encoding="utf-8"):
        r = json.loads(line)
        wanted[r["traj"]].add(r["turn"])
    fix = {}

    def records():
        for t in turns:
            fix.update(relabel_by_output([t], wanted))
            yield t[2:]
    check = observation_check(records())
    changed = collections.Counter()
    n_snap = 0
    with io.open(os.path.join(corpus_dir, "snapshots_obsfix.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for line in io.open(snap, encoding="utf-8"):
            r = json.loads(line)
            n_snap += 1
            if r["id"] in fix:
                changed[(r["label"], fix[r["id"]])] += 1
                r["label"] = fix[r["id"]]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return check, {"changed": sum(changed.values()), "snapshots": n_snap,
                   "changed_share": sum(changed.values()) / n_snap,
                   "changes": [{"rule": a, "output": b, "count": c} for (a, b), c in changed.most_common()]}


def openhands_shell_turns(parquet: str):
    """(run id, 1-based turn, rule label, output, command) of every execute_bash call opening an OpenHands turn."""
    import pyarrow.parquet as pq
    from real_corpus import classify_bash
    pf = pq.ParquetFile(parquet)
    for batch in pf.iter_batches(batch_size=64, columns=["trajectory_id", "trajectory"]):
        for row in batch.to_pylist():
            msgs = row["trajectory"] or []
            obs_by_id = {m["tool_call_id"]: m.get("content") or "" for m in msgs
                         if m.get("role") == "tool" and m.get("tool_call_id")}
            k = 0
            for m in msgs:
                if m.get("role") != "assistant":
                    continue
                k += 1
                if not m.get("tool_calls"):
                    continue
                c = m["tool_calls"][0]
                fn = c.get("function") or {}
                if fn.get("name") != "execute_bash":
                    continue
                raw = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                except Exception:
                    args = {}
                cmd = str(args.get("command", ""))
                yield row["trajectory_id"], k, classify_bash(cmd), obs_by_id.get(c.get("id"), ""), cmd


def swe_turns(traj: str, msgs):
    """(run id, 1-based turn, rule label, output, command) of every shell command in one SWE-agent run.

    Turns are counted over all model messages, as swe_agent_corpus.parse_swe counts them, so the
    keys match the snapshot ids of the SWE-agent corpus.
    """
    from real_corpus import classify_bash
    from swe_agent_recovery import READ, SEARCH, command_of
    special = READ | SEARCH | {"find_file", "edit", "create", "submit"}
    turn = 0
    for k, m in enumerate(msgs):
        if m.get("role") != "ai":
            continue
        turn += 1
        cmd = command_of(m.get("text") or "")
        if cmd is None or not cmd.split() or cmd.split()[0] in special:
            continue
        obs = ""
        for nxt in msgs[k + 1:]:
            if nxt.get("role") == "user":
                obs = nxt.get("text") or ""
                break
            if nxt.get("role") == "ai":
                break
        yield traj, turn, classify_bash(cmd), obs, cmd


def swe_shell_turns(data_dir: str):
    """swe_turns over every run, with the run ids of swe_agent_corpus (file index, 1-based row)."""
    import pyarrow.parquet as pq
    for fi, path in enumerate(sorted(glob.glob(os.path.join(data_dir, "*.parquet")))):
        pf = pq.ParquetFile(path)
        ri = 0
        for batch in pf.iter_batches(batch_size=128, columns=["trajectory"]):
            for row in batch.to_pylist():
                ri += 1
                yield from swe_turns("swe_%02d_%06d" % (fi, ri), row["trajectory"] or [])


def structured_share(parquet: str) -> Dict:
    """Share of OpenHands turns with a tool call whose action follows from the tool name alone."""
    import pyarrow.parquet as pq
    cnt = collections.Counter()
    pf = pq.ParquetFile(parquet)
    for batch in pf.iter_batches(batch_size=64, columns=["trajectory"]):
        for row in batch.to_pylist():
            for m in row["trajectory"] or []:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    name = (m["tool_calls"][0].get("function") or {}).get("name", "")
                    cnt["shell" if name == "execute_bash" else "structured"] += 1
    tot = sum(cnt.values())
    return {"turns_with_call": tot, "shell": cnt["shell"], "structured_share": cnt["structured"] / tot if tot else None}


LLM_RULES = """Rules:
- Label the main intent of the turn: what the agent was trying to do.
- Compound shell commands: label what the command is for. If it creates a file and then runs it, label it by what it runs. A bare cd is run_bash.
- Python scripts that reproduce a bug or check a fix are run_bash, unless the script is itself a test runner such as pytest, python -m unittest, or tox, which is run_tests.
- Package installation (pip install) is run_bash.
- Shell readers (cat, head, sed -n) are read_file. Redirecting output into a new file is write_file. Appending (>>) or sed -i is edit_file.
- Editor tool: view of a file is read_file, view of a folder is list_directory, create is write_file, str_replace, insert and undo_edit are edit_file.
- think and task_tracker are plan_task. finish is respond_only."""


def llm_prompt(tool: str, command: str, obs_head: str):
    from llm_baseline import _options
    system = ("You label the turns of a coding agent. Given the tool it called, the arguments, and the start "
              "of what the tool returned, choose the action that best describes the turn. Options:\n"
              + _options() + "\n" + LLM_RULES + "\nAnswer with the option letter only.")
    user = "Tool: %s\nCommand: %s\nOutput (start): %s" % (tool, command[:1500], obs_head[:300])
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def llm_check(model_name: str) -> Dict:
    import torch
    from openpyxl import load_workbook
    from sklearn.metrics import cohen_kappa_score
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from llm_baseline import OPTION_LETTERS, chat_ids
    ws = load_workbook(os.path.join(common.REPO, "Paper", "Resubmission", "annotation", "mapping_sample_key.xlsx"),
                       read_only=True)["turns"]
    rows = list(ws.iter_rows(values_only=True))
    head = list(rows[0])
    sample = [dict(zip(head, r)) for r in rows[1:] if r and r[0]]
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="cuda:0",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in OPTION_LETTERS]
    rule, llm, ids = [], [], []
    for t in sample:
        x = chat_ids(tok, llm_prompt(str(t["tool"] or ""), str(t["command"] or ""),
                                     str(t["obs_head"] or ""))).to("cuda:0")
        with torch.no_grad():
            k = int(model(input_ids=x).logits[0, -1, letter_ids].float().argmax())
        ids.append(t["id"])
        rule.append(t["rule_label"])
        llm.append(common.ACTIONS[k])
    shell = [i for i, t in enumerate(sample) if t["tool"] == "execute_bash"]
    per = {}
    for lab in sorted(set(rule) | set(llm)):
        tp = sum(r == lab and m == lab for r, m in zip(rule, llm))
        per[lab] = {"rule_count": rule.count(lab), "llm_count": llm.count(lab), "both": tp}
    conf = collections.Counter((r, m) for r, m in zip(rule, llm) if r != m)
    return {"model": model_name, "n": len(sample), "n_shell": len(shell),
            "kappa": float(cohen_kappa_score(rule, llm)),
            "agreement": sum(r == m for r, m in zip(rule, llm)) / len(sample),
            "kappa_shell": float(cohen_kappa_score([rule[i] for i in shell], [llm[i] for i in shell])),
            "agreement_shell": sum(rule[i] == llm[i] for i in shell) / len(shell) if shell else None,
            "per_class": per,
            "confusions": [{"rule": r, "llm": m, "count": c} for (r, m), c in conf.most_common()],
            "ids": ids, "rule": rule, "llm": llm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", action="store_true")
    ap.add_argument("--only", choices=("openhands", "swe"), default=None)
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--parquet", default=os.path.join(common.WORK, "raw", "openhands", "trajectories.parquet"))
    ap.add_argument("--swe_dir", default=os.path.join(common.WORK, "raw", "sweagent", "data"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    args = ap.parse_args()
    res = json.load(io.open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    if args.obs:
        if args.only in (None, "openhands"):
            res["structured_openhands"] = structured_share(args.parquet)
        for corpus, key, fix_key, turns in (
                ("real", "obs_openhands", "obsfix", lambda: openhands_shell_turns(args.parquet)),
                ("swe", "obs_swe", "obsfix_swe", lambda: swe_shell_turns(args.swe_dir))):
            if args.only not in (None, corpus if corpus == "swe" else "openhands"):
                continue
            res[key], res[fix_key] = check_and_relabel(turns(), os.path.join(common.WORK, corpus))
            print(key, res[key]["n_turns"], res[key]["n_with_signature"], round(res[key]["agreement"] or 0, 4),
                  res[key]["causes"], "| relabeled", res[fix_key]["changed"], "of", res[fix_key]["snapshots"])
    if args.llm:
        res["llm_labeler"] = llm_check(args.model)
        print("llm kappa", round(res["llm_labeler"]["kappa"], 3), "agreement", round(res["llm_labeler"]["agreement"], 3))
    with io.open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

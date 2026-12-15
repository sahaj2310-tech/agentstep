"""Profile the simulated corpus to document what its generator assumes.

The organizers did not publish how the sessions were produced, so this script
measures the observable regularities instead: identifier format, history
window, prompt reuse, prompt and workspace coherence, and where text-only
replies occur. Writes experiments/results/corpus_profile.json.

    python experiments/corpus_profile.py
"""
from __future__ import annotations

import collections
import csv
import io
import json
import os
import re
import statistics

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "experiments", "results")

HANGUL = re.compile("[가-힣]")
LATIN = re.compile("[A-Za-z]")
ID_RE = re.compile(r"^sess_sim_(\d{8})_(\d{6})-step_(\d{2})$")


def load():
    path = os.path.join(REPO, "data", "train.jsonl")
    rows = [json.loads(line) for line in io.open(path, encoding="utf-8")]
    truth = {}
    with io.open(os.path.join(REPO, "data", "train_labels.csv"), encoding="utf-8") as f:
        for r in csv.reader(f):
            if r and r[0] != "id":
                truth[r[0]] = r[1]
    return rows, truth


def script_of(text):
    h = len(HANGUL.findall(text))
    l = len(LATIN.findall(text))
    if h and l:
        return "mixed"
    return "ko" if h else "en"


def main():
    rows, truth = load()
    ids = [r["id"] for r in rows]
    id_ok = sum(1 for i in ids if ID_RE.match(i))
    dates = collections.Counter(ID_RE.match(i).group(1) for i in ids if ID_RE.match(i))

    by_sess = collections.defaultdict(dict)
    for r in rows:
        s, st = r["id"].rsplit("-step_", 1)
        by_sess[s][int(st)] = r
    steps = [sorted(v) for v in by_sess.values()]
    contiguous = sum(1 for st in steps if st == list(range(st[0], st[0] + len(st))))
    starts_at_1 = sum(1 for st in steps if st[0] == 1)
    gaps = sum(1 for st in steps if st != list(range(st[0], st[0] + len(st))))

    # history window and turn structure
    n_hist = [len(r.get("history") or []) for r in rows]
    n_act = [sum(1 for e in (r.get("history") or []) if e.get("role") == "assistant_action")
             for r in rows]
    alternating = 0
    for r in rows:
        roles = [e.get("role") for e in (r.get("history") or [])]
        if all(roles[i] == ("user" if i % 2 == 0 else "assistant_action") for i in range(len(roles))):
            alternating += 1
    turn_eq_step = sum(
        1 for r in rows
        if str(r.get("session_meta", {}).get("turn_index")) == str(int(r["id"].rsplit("-step_", 1)[1])))

    # prompt reuse and how deterministic a repeated prompt is
    prompts = [r.get("current_prompt") or "" for r in rows]
    pc = collections.Counter(prompts)
    reused_rows = sum(c for c in pc.values() if c > 1)
    p2a = collections.defaultdict(collections.Counter)
    for r in rows:
        p2a[r.get("current_prompt") or ""][truth[r["id"]]] += 1
    rep = [c for c in p2a.values() if sum(c.values()) > 1]
    rep_rows = sum(sum(c.values()) for c in rep)
    rep_major = sum(max(c.values()) for c in rep)

    # history user turns: are they drawn from the same prompt bank?
    hist_user = [e.get("content") or "" for r in rows for e in (r.get("history") or [])
                 if e.get("role") == "user"]
    hist_in_bank = sum(1 for u in hist_user if u in pc)

    # prompt script versus declared language preference
    lang_pref = collections.Counter()
    for r in rows:
        lang_pref[(r.get("session_meta", {}).get("language_pref"),
                   script_of(r.get("current_prompt") or ""))] += 1
    korean_any = sum(1 for p in prompts if HANGUL.search(p))

    # position of text-only replies inside their session
    pos = collections.Counter()
    for st in by_sess.values():
        last = max(st)
        for k, r in st.items():
            if truth[r["id"]] == "respond_only":
                pos["last" if k == last else "not_last"] += 1
    last_label = collections.Counter(truth[st[max(st)]["id"]] for st in by_sess.values())
    last_is_respond = last_label.get("respond_only", 0) / len(by_sess)

    # does the prompt mention an ecosystem absent from the declared workspace?
    eco = {
        "py": ["pytest", "django", "flask", "pip ", "poetry", "pydantic", ".py", "fastapi",
               "rest_framework"],
        "js_ts": ["npm", "yarn", "react", "jest", "tsx", "webpack", "vite", "node_modules",
                  ".ts", ".js", "eslint"],
        "go": ["go mod", "go test", "goroutine", ".go ", "gofmt"],
        "rust": ["cargo", "crate", ".rs", "clippy"],
        "java": ["gradle", "maven", "pom.xml", ".java", "spring"],
    }
    lang_to_eco = {"py": "py", "ts": "js_ts", "tsx": "js_ts", "js": "js_ts", "jsx": "js_ts",
                   "go": "go", "rs": "rust", "java": "java", "kt": "java"}
    mention = conflict = 0
    for r in rows:
        p = (r.get("current_prompt") or "").lower()
        lm = r.get("session_meta", {}).get("workspace", {}).get("language_mix") or {}
        ws_eco = {lang_to_eco[k] for k in lm if k in lang_to_eco}
        hits = {e for e, kws in eco.items() if any(k in p for k in kws)}
        if hits:
            mention += 1
            if ws_eco and not (hits & ws_eco):
                conflict += 1

    tiers = collections.Counter(r.get("session_meta", {}).get("user_tier") for r in rows)
    ci = collections.Counter(r.get("session_meta", {}).get("workspace", {}).get("last_ci_status")
                             for r in rows)
    budgets = [r.get("session_meta", {}).get("budget_tokens_remaining") for r in rows]
    budgets = [b for b in budgets if isinstance(b, (int, float))]
    mixes = collections.Counter(
        tuple(sorted((r.get("session_meta", {}).get("workspace", {}).get("language_mix") or {}).items()))
        for r in rows)

    summ = collections.Counter()
    for r in rows:
        for e in (r.get("history") or []):
            if e.get("role") == "assistant_action":
                t = re.sub(r"\d+", "#", e.get("result_summary") or "")
                t = re.sub(r"[\w./-]+\.\w+", "<path>", t)
                summ[(e.get("name"), t)] += 1

    # identifier families: independent sessions and variants of shared base scenarios
    import difflib
    fam_rows = collections.Counter("au" if r["id"].startswith("sess_au_") else "sim" for r in rows)
    fam_sess = collections.Counter("au" if s.startswith("sess_au_") else "sim" for s in by_sess)
    au = collections.defaultdict(dict)
    for s, st in by_sess.items():
        if s.startswith("sess_au_"):
            _, _, base, var = s.split("_")
            au[base][var] = st
    sims, agree = [], []
    for base, variants in au.items():
        keys = sorted(variants)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = variants[keys[i]], variants[keys[j]]
                for k in set(a) & set(b):
                    pa, pb = a[k].get("current_prompt") or "", b[k].get("current_prompt") or ""
                    sims.append(difflib.SequenceMatcher(None, pa, pb).ratio())
                    agree.append(truth[a[k]["id"]] == truth[b[k]["id"]])
    label_share = collections.Counter(truth[r["id"]] for r in rows)

    res = {
        "family_rows": dict(fam_rows), "family_sessions": dict(fam_sess),
        "au_bases": len(au), "au_variant_pairs_same_step": len(sims),
        "au_variant_prompt_similarity": sum(sims) / len(sims) if sims else None,
        "au_variant_label_agreement": sum(agree) / len(agree) if agree else None,
        "split_groups": fam_sess.get("sim", 0) + len(au),
        "label_share": {a: c / len(rows) for a, c in label_share.items()},
        "rows": len(rows),
        "sessions": len(by_sess),
        "steps_per_session_mean": len(rows) / len(by_sess),
        "steps_per_session_max": max(len(v) for v in by_sess.values()),
        "id_format_share": id_ok / len(rows),
        "id_dates": dict(dates),
        "sessions_with_contiguous_steps": contiguous / len(by_sess),
        "sessions_with_step_gaps": gaps,
        "sessions_starting_at_step_1": starts_at_1 / len(by_sess),
        "history_entries_max": max(n_hist),
        "history_actions_max": max(n_act),
        "history_alternates_user_action": alternating / len(rows),
        "turn_index_equals_step": turn_eq_step / len(rows),
        "unique_prompts": len(pc),
        "unique_prompt_share": len(pc) / len(rows),
        "rows_with_repeated_prompt": reused_rows / len(rows),
        "repeated_prompt_majority_label_agreement": rep_major / rep_rows if rep_rows else None,
        "history_user_turns": len(hist_user),
        "history_user_turns_found_in_prompt_bank": hist_in_bank / len(hist_user),
        "top_prompts": pc.most_common(10),
        "prompts_containing_hangul": korean_any / len(rows),
        "language_pref_vs_prompt_script": {"%s|%s" % k: c for k, c in
                                           sorted(lang_pref.items(), key=lambda kv: -kv[1])},
        "respond_only_position": dict(pos),
        "label_of_last_step": dict(last_label.most_common()),
        "last_step_is_respond_only": last_is_respond,
        "prompt_mentions_ecosystem": mention / len(rows),
        "ecosystem_conflict_given_mention": conflict / mention if mention else None,
        "user_tier": dict(tiers),
        "ci_status": dict(ci),
        "budget_min_mean_max": [min(budgets), statistics.mean(budgets), max(budgets)],
        "distinct_language_mixes": len(mixes),
        "result_summary_templates": len(summ),
        "result_summary_top": [[a, t, c] for (a, t), c in summ.most_common(15)],
    }
    os.makedirs(OUT, exist_ok=True)
    with io.open(os.path.join(OUT, "corpus_profile.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    for k, v in res.items():
        if k not in ("top_prompts", "result_summary_top", "id_dates"):
            print(k, ":", v)


if __name__ == "__main__":
    main()

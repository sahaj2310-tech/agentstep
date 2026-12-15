"""Tests for the resubmission experiments (plan 2026-12-13-ieee-access-resubmission)."""
from __future__ import annotations

import collections
import io
import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "experiments"))

import common  # noqa: E402

REAL_SNAPSHOTS = os.path.join(common.WORK, "real", "snapshots.jsonl")


# --------------------------------------------------------------------------- #
# Task 1: the rebuilt real corpus must equal the one in the submission
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not os.path.exists(REAL_SNAPSHOTS), reason="real snapshots not built")
def test_real_corpus_matches_submission():
    rows = [json.loads(l) for l in io.open(REAL_SNAPSHOTS, encoding="utf-8")]
    assert len(rows) == 69900
    assert len({r["traj"] for r in rows}) == 5825
    assert len({r["instance"] for r in rows}) == 550
    assert len({r["repo"] for r in rows}) == 359
    assert all("resolved" in r for r in rows)
    want = common.load_json("real_split")["label_share"]
    counts = collections.Counter(r["label"] for r in rows)
    for label, share in want.items():
        assert round(counts.get(label, 0) / len(rows), 4) == round(share, 4), label


# --------------------------------------------------------------------------- #
# Task 2: shared-test-set leakage splits (R1.1) and salts (R1.7)
# --------------------------------------------------------------------------- #
CONDITIONS = ("clean", "issue", "run", "row")


def synthetic_rows(n_repo=60, n_issue=5, n_run=4, n_turn=5):
    rows = []
    for r in range(n_repo):
        for i in range(n_issue):
            for k in range(n_run):
                traj = "repo%d_i%d_run%d" % (r, i, k)
                for t in range(1, n_turn + 1):
                    rows.append({"id": "%s-turn_%03d" % (traj, t), "traj": traj,
                                 "instance": "repo%d_i%d" % (r, i), "repo": "repo%d" % r})
    return rows


@pytest.fixture(scope="module")
def leak():
    from leak_split import leak_parts
    rows = synthetic_rows()
    return rows, {c: leak_parts(rows, c) for c in CONDITIONS}


def _ids(rows, parts, side):
    return {r["id"] for r, p in zip(rows, parts) if p == side}


def test_leak_test_set_identical(leak):
    rows, parts = leak
    tests = [_ids(rows, parts[c], "test") for c in CONDITIONS]
    assert tests[0] and all(t == tests[0] for t in tests)


def test_leak_fit_sizes_equal(leak):
    rows, parts = leak
    sizes = {c: sum(p == "fit" for p in parts[c]) for c in CONDITIONS}
    assert len(set(sizes.values())) == 1, sizes


def test_leak_val_identical(leak):
    rows, parts = leak
    vals = [_ids(rows, parts[c], "val") for c in CONDITIONS]
    assert vals[0] and all(v == vals[0] for v in vals)


def _test_repos(rows, parts):
    return {r["repo"] for r, p in zip(rows, parts["clean"]) if p == "test"}


def test_leak_clean_has_no_test_repo_rows(leak):
    rows, parts = leak
    test_repos = {r["repo"] for r, p in zip(rows, parts["clean"]) if p == "test"}
    assert not any(p == "fit" and r["repo"] in test_repos for r, p in zip(rows, parts["clean"]))


def _pool(rows, parts, cond):
    clean_fit = _ids(rows, parts["clean"], "fit")
    return [r for r, p in zip(rows, parts[cond]) if p == "fit" and r["id"] not in clean_fit]


def test_leak_pools_nonempty_and_equal(leak):
    rows, parts = leak
    sizes = {c: len(_pool(rows, parts, c)) for c in ("issue", "run", "row")}
    assert min(sizes.values()) > 0 and len(set(sizes.values())) == 1, sizes


def test_leak_run_pool_only_siblings(leak):
    rows, parts = leak
    test_rows = [r for r, p in zip(rows, parts["clean"]) if p == "test"]
    probe_issues = {r["instance"] for r in test_rows}
    probe_runs = {r["traj"] for r in test_rows}
    for r in _pool(rows, parts, "run"):
        assert r["instance"] in probe_issues and r["traj"] not in probe_runs


def test_leak_issue_pool_disjoint_issues(leak):
    rows, parts = leak
    test_rows = [r for r, p in zip(rows, parts["clean"]) if p == "test"]
    probe_issues = {r["instance"] for r in test_rows}
    test_repos = {r["repo"] for r in test_rows}
    for r in _pool(rows, parts, "issue"):
        assert r["repo"] in test_repos and r["instance"] not in probe_issues


def test_leak_row_pool_same_runs(leak):
    rows, parts = leak
    test_ids = _ids(rows, parts["clean"], "test")
    probe_runs = {r["traj"] for r, p in zip(rows, parts["clean"]) if p == "test"}
    for r in _pool(rows, parts, "row"):
        assert r["traj"] in probe_runs and r["id"] not in test_ids


def test_leak_salt_changes_test_set():
    from leak_split import leak_parts
    rows = synthetic_rows()
    a = _ids(rows, leak_parts(rows, "clean", seed=42), "test")
    b = _ids(rows, leak_parts(rows, "clean", seed=7), "test")
    assert a != b


# --------------------------------------------------------------------------- #
# Task 3: training upgrades (R1.4, R1.8, R1.9, input ablation)
# --------------------------------------------------------------------------- #
def test_select_best_uses_val_only():
    from train_encoder import select_best
    curve = [{"step": 1, "val_macro_f1": 0.30}, {"step": 2, "val_macro_f1": 0.42},
             {"step": 3, "val_macro_f1": 0.35, "test_macro_f1": 0.99}]
    assert select_best(curve) == 1


def test_select_best_earliest_on_tie():
    from train_encoder import select_best
    curve = [{"val_macro_f1": 0.4}, {"val_macro_f1": 0.5}, {"val_macro_f1": 0.5}]
    assert select_best(curve) == 1


R1_TEXT = ("[TURN] 3 [REPO] a/b\n[TASK] fix the parser\n[HIST] read_file(ok) > run_tests(fail)\n"
           "[LAST] run_tests pytest -x\n[OBS] 1 failed")


def test_drop_field_task():
    from train_encoder import drop_field
    out = drop_field(R1_TEXT, "TASK")
    assert "[TASK]" not in out and "fix the parser" not in out
    assert "[HIST] read_file(ok)" in out and "[REPO] a/b" in out


def test_drop_field_repo_keeps_turn():
    from train_encoder import drop_field
    out = drop_field(R1_TEXT, "REPO")
    assert "[REPO]" not in out and "a/b" not in out and out.startswith("[TURN] 3")


def test_drop_field_lastobs():
    from train_encoder import drop_field
    out = drop_field(R1_TEXT, "LASTOBS")
    assert "[LAST]" not in out and "[OBS]" not in out and "1 failed" not in out
    assert "[HIST]" in out


def test_v4p_prompt_first():
    from agentstep.serialize import serialize
    row = {"current_prompt": "fix the login test",
           "session_meta": {"turn_index": 2, "workspace": {"open_files": ["a.py"]}},
           "history": [{"role": "user", "content": "hi"},
                       {"role": "assistant_action", "name": "read_file", "args": {"path": "a.py"},
                        "result_summary": "ok"}]}
    v4, v4p = serialize(row, "v4"), serialize(row, "v4p")
    assert v4p.startswith("[PROMPT] fix the login test")
    assert sorted(v4p.split("\n")) == sorted(v4.split("\n"))


def test_v4p_multiline_prompt_kept_whole():
    from agentstep.serialize import serialize
    row = {"current_prompt": "fix it\nthen run tests", "history": []}
    assert serialize(row, "v4p").startswith("[PROMPT] fix it\nthen run tests\n")


def test_leak_multiple_probe_runs_per_issue(leak):
    rows, parts = leak
    runs_per_issue = collections.defaultdict(set)
    for r, p in zip(rows, parts["clean"]):
        if p == "test":
            runs_per_issue[r["instance"]].add(r["traj"])
    assert max(len(v) for v in runs_per_issue.values()) > 1


# --------------------------------------------------------------------------- #
# Task 4: sequence and neighbour baselines (R1.2, R1.12)
# --------------------------------------------------------------------------- #
def test_markov_backoff_uses_higher_order():
    from seq_baselines import MarkovBackoff
    m = MarkovBackoff(2).fit([[1, 2], [3, 2]], [5, 6])
    assert list(m.predict([[1, 2], [3, 2]])) == [5, 6]


def test_markov_backoff_unseen_context():
    from seq_baselines import MarkovBackoff
    m = MarkovBackoff(2).fit([[1, 2], [3, 2], [4, 2], [7, 9]], [5, 6, 6, 8])
    # context (9, 2) unseen at order 2; order 1 context (2,) -> most frequent is 6
    assert list(m.predict([[9, 2]])) == [6]


def test_markov_backoff_empty_history_uses_majority():
    from seq_baselines import MarkovBackoff
    m = MarkovBackoff(3).fit([[1], [1], [2]], [4, 4, 5])
    assert list(m.predict([[]])) == [4]


def test_seq_tensor_left_pads_and_keeps_recent():
    from seq_baselines import encode_history
    acts, outs = encode_history(["read_file"] * 20, ["ok"] * 20, max_len=12)
    assert len(acts) == 13 and acts[0] == 1          # BOS then the 12 most recent
    short, _ = encode_history(["run_tests"], ["fail"], max_len=12)
    assert short[-1] == common.A2I["run_tests"] + 2 and short[-2] == 1 and short[0] == 0


# --------------------------------------------------------------------------- #
# Task 5: LLM forecaster (R1.2)
# --------------------------------------------------------------------------- #
def test_llm_sample_deterministic_and_stratified():
    from llm_baseline import llm_sample
    ids = ["s%d" % i for i in range(3000)]
    labels = [i % 7 if i < 2900 else 13 for i in range(3000)]   # label 13 is rare (100 rows)
    a = llm_sample(ids, labels, 500)
    assert a == llm_sample(ids, labels, 500) and len(a) == 500 and len(set(a)) == 500
    chosen = {labels[ids.index(i)] for i in a}
    assert chosen == set(labels)
    assert sum(labels[ids.index(i)] == 13 for i in a) >= 20


def test_build_prompt_lists_all_actions():
    from llm_baseline import OPTION_LETTERS, build_prompt
    msgs = build_prompt("[TURN] 3 [REPO] a/b", [("[TURN] 1 [REPO] c/d", "read_file")])
    text = " ".join(m["content"] for m in msgs)
    for a in common.ACTIONS:
        assert a in text
    assert len(OPTION_LETTERS) == 14 and "[TURN] 3 [REPO] a/b" in msgs[-1]["content"]


# --------------------------------------------------------------------------- #
# Task 6: revision analyses (R1.5, R2.3, R1.11, R2.4)
# --------------------------------------------------------------------------- #
import numpy as np  # noqa: E402


def _onehot(labels, k=14, conf=1.0):
    p = np.full((len(labels), k), (1.0 - conf) / (k - 1))
    p[np.arange(len(labels)), labels] = conf
    return p


def test_risk_coverage_perfect_model():
    from revision_analysis import risk_coverage
    y = np.array([0, 3, 5, 7, 7, 1])
    rc = risk_coverage(_onehot(y), y)
    assert all(abs(p - 1.0) < 1e-12 for p in rc["precision"]) and rc["aurc"] == 0.0


def test_risk_coverage_ranks_by_confidence():
    from revision_analysis import risk_coverage
    y = np.array([0, 0])
    probs = np.vstack([_onehot([0], conf=0.9), _onehot([1], conf=0.6)])   # confident right, unsure wrong
    rc = risk_coverage(probs, y)
    assert rc["precision"][0] == 1.0 and abs(rc["precision"][-1] - 0.5) < 1e-12


def test_topk_k14_is_one():
    from revision_analysis import topk_accuracy
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(14), size=50)
    assert topk_accuracy(p, rng.integers(0, 14, 50), 14) == 1.0


def test_replay_counts():
    from revision_analysis import replay
    A = common.A2I
    probs = np.vstack([_onehot([A["read_file"]], conf=0.9), _onehot([A["read_file"]], conf=0.8),
                       _onehot([A["read_file"]], conf=0.3), _onehot([A["edit_file"]], conf=0.95)])
    y = np.array([A["read_file"], A["grep_search"], A["read_file"], A["edit_file"]])
    r = replay(probs, y, {"read_file", "grep_search"}, 0.5)
    assert r["triggered"] == 2 and r["hits"] == 1 and r["wasted"] == 1
    assert abs(r["triggered_per_100"] - 50.0) < 1e-9


def test_gate_recall():
    from revision_analysis import gate
    A = common.A2I
    probs = np.vstack([_onehot([A["edit_file"]], conf=0.9), _onehot([A["read_file"]], conf=0.9)])
    y = np.array([A["edit_file"], A["edit_file"]])
    g = gate(probs, y, {"edit_file", "run_bash"}, 0.5)
    assert g["recall"] == 0.5 and g["flag_rate"] == 0.5 and g["precision"] == 1.0


# --------------------------------------------------------------------------- #
# Task 7: validating the action mapping (R1.3, R2.2)
# --------------------------------------------------------------------------- #
def _turn_pool():
    labels = (["run_bash"] * 3000 + ["read_file"] * 2500 + ["run_tests"] * 1200 + ["edit_file"] * 800
              + ["lint_or_typecheck"] * 15 + ["apply_patch"] * 1 + ["plan_task"] * 400)
    return [{"id": "t%05d" % i, "label": a, "compound": (i % 17 == 0)} for i, a in enumerate(labels)]


def test_mapping_sample_quotas():
    from mapping_sample import draw_mapping_sample
    pool = _turn_pool()
    s = draw_mapping_sample(pool, n=400)
    assert len(s) == 400 and len({t["id"] for t in s}) == 400
    assert s == draw_mapping_sample(pool, n=400)
    c = collections.Counter(t["label"] for t in s)
    assert c["run_bash"] >= 120 and sum(t["compound"] for t in s) >= 60
    assert c["lint_or_typecheck"] >= 10 and c["apply_patch"] == 1 and c["plan_task"] >= 10


def test_classify_bash_last_program():
    from real_corpus import classify_bash
    cmd = "cd /repo && python reproduce.py && python -m pytest tests/test_x.py"
    assert classify_bash(cmd) == "run_bash"
    assert classify_bash(cmd, pick="last") == "run_tests"


def test_bash_program_categories():
    from mapping_sample import bash_program
    assert bash_program("cd /w && python reproduce_issue.py") == "python_script"
    assert bash_program("python -c 'import x; print(x)'") == "python_inline"
    assert bash_program("pip install -e .") == "install"
    assert bash_program("git diff HEAD") == "git"
    assert bash_program("cd /workspace") == "navigation_only"
    assert bash_program("mkdir -p out && cp a b") == "file_ops"


# --------------------------------------------------------------------------- #
# Task 8: second scaffold forecasting corpus (R2.1)
# --------------------------------------------------------------------------- #
def test_swe_repo_and_issue_parsing():
    from swe_agent_corpus import issue_of, parse_swe, repo_of
    assert repo_of("AnalogJ__lexicon-336") == "AnalogJ__lexicon"
    msgs = [{"role": "system", "text": ""},
            {"role": "user", "text": "Here's the issue text:\nISSUE:\nCrash on start\nINSTRUCTIONS:\nfix it"},
            {"role": "ai", "text": "Look.\n```\nopen setup.py\n```"},
            {"role": "user", "text": "[File: setup.py]"},
            {"role": "ai", "text": "thinking only"},
            {"role": "user", "text": "invalid"},
            {"role": "ai", "text": "```\npytest -x tests\n```"},
            {"role": "user", "text": "1 failed"}]
    assert issue_of(msgs) == "Crash on start"
    turns = parse_swe(msgs)
    assert [t["label"] for t in turns] == ["read_file", "respond_only", "run_tests"]
    assert turns[2]["obs"] == "1 failed" and turns[2]["outs"] == ["fail"]


# --------------------------------------------------------------------------- #
# Task 13: highlighted PDF (every change, grammar included)
# --------------------------------------------------------------------------- #
def test_changed_words_marks_insertions_and_replacements():
    from make_highlighted import changed_word_indices
    old = "the model reads the state and predicts the action".split()
    new = "the encoder reads the full state and predicts the next action".split()
    idx = changed_word_indices(old, new)
    assert {new[i] for i in idx} == {"encoder", "full", "next"}


def test_changed_words_punctuation_change_counts():
    from make_highlighted import changed_word_indices
    assert changed_word_indices(["fails", "silently."], ["fails", "silently;"]) == {1}


def test_changed_words_identical_is_empty():
    from make_highlighted import changed_word_indices
    assert changed_word_indices(["a", "b"], ["a", "b"]) == set()


def test_paired_reports_point_difference_inside_interval():
    from revision_analysis import paired
    import numpy as np
    rng = np.random.default_rng(0)
    y = rng.integers(0, 14, 600)
    a = np.where(rng.random(600) < 0.7, y, rng.integers(0, 14, 600))
    b = np.where(rng.random(600) < 0.4, y, rng.integers(0, 14, 600))
    cl = [i // 10 for i in range(600)]
    d = paired(y, a, b, cl)
    assert d["accuracy_delta"] == pytest.approx((a == y).mean() - (b == y).mean())
    lo, hi = d["macro_f1_delta_ci"]
    assert lo <= d["macro_f1_delta"] <= hi and lo > 0


def test_response_parse_fields_and_paragraphs():
    from make_response import parse
    src = ("@@ Dear Editor.\n# Reviewer 1\n## R1.1 | Same test set\n> first line\n> second line\n"
           "RESPONSE: We agree.\n\nSecond paragraph.\nACTION: Section \\ref{sec:x}.\n")
    opening, revs = parse(src)
    assert opening == ["Dear Editor."]
    it = revs[0][1][0]
    assert revs[0][0] == "Reviewer 1" and it["id"] == "R1.1" and it["title"] == "Same test set"
    assert it["concern"] == ["first line second line"]
    assert it["response"] == ["We agree.", "Second paragraph."]
    assert it["action"] == ["Section \\ref{sec:x}."]


def test_response_render_resolves_macros_and_flags_missing():
    from make_response import render
    missing = []
    out = render(r"F1 \NA{} on \NB, see \ref{sec:a} and \ref{sec:z}; 5\%",
                 {"NA": "0.412", "NB": "1{,}824"}, {"sec:a": "IV-C"}, missing)
    assert out == "F1 0.412 on 1,824, see IV-C and ??; 5%"
    assert missing == ["ref:sec:z"]
    missing = []
    render(r"\NC", {"NC": "XX"}, {}, missing)
    assert missing == ["NC"]


def test_response_labels_unwrap_mbox(tmp_path):
    from make_response import load_labels
    aux = tmp_path / "main.aux"
    aux.write_text("\\newlabel{sec:encoder}{{\\mbox  {IV-B}}{5}{}{subsection.4.2}{}}\n"
                   "\\newlabel{tab:main}{{4}{9}{}{table.4}{}}\n", encoding="utf-8")
    assert load_labels(str(aux)) == {"sec:encoder": "IV-B", "tab:main": "4"}


# --------------------------------------------------------------------------- #
# Mapping validation without annotators: the tool's output as independent evidence
# --------------------------------------------------------------------------- #
def test_obs_signature_recognizes_test_lint_and_grep_outputs():
    from mapping_check import obs_signature
    pytest_out = "============ test session starts ============\ncollected 3 items\n\ntests/test_a.py ...\n=== 3 passed in 0.12s ==="
    assert obs_signature(pytest_out) == "run_tests"
    assert obs_signature("..\n----------------------------------------------------------------------\nRan 2 tests in 0.003s\n\nOK") == "run_tests"
    assert obs_signature("Success: no issues found in 4 source files") == "lint_or_typecheck"
    assert obs_signature("src/a.py:10:1: E302 expected 2 blank lines, found 1\nsrc/a.py:12:80: E501 line too long") == "lint_or_typecheck"
    assert obs_signature("src/a.py:10:def foo():\nsrc/b.py:3:    foo()\nsrc/c.py:44:import foo") == "grep_search"
    assert obs_signature("Traceback (most recent call last):\n  File \"repro.py\", line 3\nValueError: x") is None
    assert obs_signature("") is None


def test_observation_check_counts_agreement_per_signature():
    from mapping_check import observation_check
    recs = [("run_tests", "=== 3 passed in 0.1s ===", "pytest -q"),
            ("run_tests", "=== 1 failed, 2 passed in 0.3s ===", "cd /w && pytest"),
            ("run_bash", "=== 2 passed in 0.2s ===", "python run_all.py"),
            ("run_tests", "Traceback ... ImportError", "pytest"),
            ("run_bash", "hello", "python repro.py")]
    out = observation_check(recs)
    rt = out["per_signature"]["run_tests"]
    assert rt["n_signature"] == 3 and rt["rule_agrees"] == 2
    assert rt["n_rule"] == 3 and rt["rule_with_signature"] == 2
    assert out["n_turns"] == 5 and out["n_with_signature"] == 3
    assert abs(out["agreement"] - 2 / 3) < 1e-9
    assert out["disagreements"][0]["rule"] == "run_bash" and out["disagreements"][0]["signature"] == "run_tests"


def test_chat_ids_returns_token_tensor():
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("tokenizer not cached")
    from llm_baseline import chat_ids
    ids = chat_ids(tok, [{"role": "user", "content": "hi"}])
    assert ids.dim() == 2 and ids.shape[0] == 1 and ids.shape[1] > 3


def test_latex_escape_handles_shell_characters():
    from make_supplement import latex_escape
    assert latex_escape("cd /w && pytest -k a_b | grep $X # 100%") == \
        r"cd /w \&\& pytest -k a\_b | grep \$X \# 100\%"
    assert latex_escape("a\\b{c}~^") == r"a\textbackslash{}b\{c\}\textasciitilde{}\textasciicircum{}"


def test_response_letter_follows_ieee_template(tmp_path):
    import docx
    from make_response import TEMPLATE, parse, write_docx
    if not os.path.exists(TEMPLATE):
        pytest.skip("template missing")
    src = ("@@ Opening paragraph.\n# Reviewer 1\n## R1.1 | First\n> Concern one.\nRESPONSE: Answer one.\n\nSecond para.\n"
           "ACTION: Section \\ref{sec:a}.\n## R1 Q2 | Question\n> Concern q.\nRESPONSE: Answer q.\nACTION: None.\n"
           "# Reviewer 2\n## R2.1 | Other\n> Concern two.\nRESPONSE: Answer two.\nACTION: Done.\n")
    opening, reviewers = parse(src)
    out = str(tmp_path / "r.docx")
    missing = []
    write_docx(opening, reviewers, {}, {"sec:a": "IV"}, missing, out)
    text = "\n".join(p.text for p in docx.Document(out).paragraphs)
    assert "Access-2026-57542" in text and "Label Recovery, Vocabulary Pruning" in text
    assert "Reviewer#1, Concern # 1" in text and "Reviewer#1, Question # 2" in text and "Reviewer#2, Concern # 1" in text
    assert "Author response: Answer one." in text and "Second para." in text and "Author action: Section IV." in text
    assert "Opening paragraph." in text and "Sahaj Sinha et al." in text
    for gone in ("please list here", "<author name>", "References suggested by reviewers", "20xx"):
        assert gone not in text
    assert not missing


def test_bundle_supplement_puts_files_at_zip_root(tmp_path):
    import zipfile
    from package_resubmission import bundle_supplement
    a = tmp_path / "S.pdf"
    a.write_bytes(b"%PDF-1.4")
    b = tmp_path / "Code.zip"
    b.write_bytes(b"PK")
    out = tmp_path / "Supplementary.zip"
    assert bundle_supplement([str(a), str(b)], str(out)) == ["S.pdf", "Code.zip"]
    assert zipfile.ZipFile(out).namelist() == ["S.pdf", "Code.zip"]


def test_placeholder_tokens_finds_xx_and_brackets():
    from package_resubmission import placeholder_tokens
    assert placeholder_tokens("macro-F1 of XX and [[verify]] but XXL and TeX") == ["XX", "[[verify]]"]
    assert placeholder_tokens("clean text 0.399") == []


def test_obs_signature_reads_pyflakes_as_lint_not_grep():
    from mapping_check import obs_signature
    out = "reproduce.py:1:1: 'os' imported but unused\nreproduce.py:4: undefined name 'foo'"
    assert obs_signature(out) == "lint_or_typecheck"


def test_relabel_by_output_only_changes_contradicted_model_turns():
    from mapping_check import relabel_by_output
    turns = [("t1", 3, "run_bash", "=== 2 passed in 0.1s ===", "python run_tests.py"),
             ("t1", 4, "run_bash", "=== 2 passed in 0.1s ===", "make test"),
             ("t2", 1, "run_tests", "=== 1 passed in 0.1s ===", "pytest"),
             ("t2", 2, "run_bash", "hello", "python repro.py")]
    wanted = {"t1": {3}, "t2": {1, 2}}
    assert relabel_by_output(turns, wanted) == {"t1-turn_003": "run_tests"}


def test_disagreement_cause_separates_renamed_suites_from_ambiguous_outputs():
    from mapping_check import disagreement_cause
    s = "suite_run_by_script"
    assert disagreement_cause("run_bash", "run_tests", "python test_parse_vdj_paths.py") == s
    assert disagreement_cause("run_bash", "run_tests", "cd /w && python run_tests.py --help") == s
    assert disagreement_cause("run_bash", "run_tests", "cd /w && make unit | head -20") == s
    assert disagreement_cause("run_bash", "run_tests", "python reproduce.py") == s
    assert disagreement_cause("run_bash", "run_tests", "PYTHONPATH=. python3 -m mypkg.check") == s
    assert disagreement_cause("run_bash", "run_tests", "nose2 test_mock.TestMock.test_foo") == "unlisted_test_runner"
    assert disagreement_cause("run_bash", "run_tests", "cd /w && python -m nose2 -v") == "unlisted_test_runner"
    assert disagreement_cause("run_bash", "lint_or_typecheck", "cd /w && python reproduce_issue.py") == \
        "report_like_output"
    assert disagreement_cause("lint_or_typecheck", "grep_search", "pyflakes reproduce.py") == "report_like_output"
    assert disagreement_cause("list_directory", "run_tests", "ls tests") == "other"
    assert disagreement_cause("read_file", "run_tests", "cat log.txt") == "other"


def test_observation_check_counts_disagreement_causes():
    from mapping_check import observation_check
    recs = [("run_bash", "Ran 2 tests in 0.1s\n\nOK", "python test_a.py"),
            ("run_bash", "Ran 1 test in 0.1s\n\nOK", "nose2 -v"),
            ("list_directory", "Ran 1 test in 0.1s\n\nOK", "ls tests"),
            ("run_tests", "Ran 1 test in 0.1s\n\nOK", "pytest")]
    res = observation_check(recs)
    assert res["causes"] == {"suite_run_by_script": 1, "unlisted_test_runner": 1, "other": 1}


def test_swe_turns_number_runs_and_turns_like_the_corpus():
    from mapping_check import swe_turns
    msgs = [{"role": "system", "text": "s"},
            {"role": "ai", "text": "Let me look.\n```\nopen a.py\n```"},
            {"role": "user", "text": "1: import os"},
            {"role": "ai", "text": "Run it.\n```\npython test_a.py\n```"},
            {"role": "user", "text": "Ran 2 tests in 0.1s\n\nOK"},
            {"role": "ai", "text": "Done."}]
    out = list(swe_turns("swe_00_000007", msgs))
    assert out == [("swe_00_000007", 2, "run_bash", "Ran 2 tests in 0.1s\n\nOK", "python test_a.py")]


def test_cause_shares_are_shares_of_signed_turns():
    import make_numbers
    check = {"n_with_signature": 200, "agreement": 0.9,
             "causes": {"suite_run_by_script": 12, "report_like_output": 4, "unlisted_test_runner": 2, "other": 2}}
    s = make_numbers.cause_shares(check)
    assert s["suite_run_by_script"] == 0.06 and s["other"] == 0.01
    assert abs(s["consistent"] - 0.98) < 1e-12   # agree, or a suite run by a script, or report-like output


def test_allocate_fills_the_focus_stratum_and_spreads_the_rest_with_a_floor():
    from annotation_sample import allocate
    pop = {"run_bash": 5000, "run_tests": 3000, "read_file": 1500, "grep_search": 400, "apply_patch": 2}
    a = allocate(pop, total=100, focus="run_bash", focus_n=40, floor=5)
    assert a["run_bash"] == 40 and sum(a.values()) == 100
    assert a["apply_patch"] == 2                  # never more than the stratum holds
    assert a["grep_search"] >= 5 and a["run_tests"] > a["read_file"] > a["grep_search"]


def test_clip_output_keeps_head_and_tail_and_drops_control_characters():
    from annotation_sample import clip_output
    text = "\n".join("line %d" % i for i in range(100)) + "\x1b[0m\x00"
    out = clip_output(text, head=3, tail=2)
    assert out.startswith("line 0\nline 1\nline 2\n") and out.rstrip().endswith("line 99[0m")
    assert "[... 95 lines omitted ...]" in out and "\x00" not in out and "\x1b" not in out


def test_score_annotation_compares_rules_with_people_and_people_with_each_other():
    from score_annotation import score
    key = {"1": {"scaffold": "OpenHands", "rule": "run_bash", "stratum_weight": 1.0},
           "2": {"scaffold": "OpenHands", "rule": "run_tests", "stratum_weight": 1.0},
           "3": {"scaffold": "SWE-agent", "rule": "read_file", "stratum_weight": 1.0},
           "4": {"scaffold": "SWE-agent", "rule": "run_bash", "stratum_weight": 1.0}}
    a = {"1": "run_bash", "2": "run_tests", "3": "read_file", "4": "run_tests"}
    b = {"1": "run_bash", "2": "run_tests", "3": "read_file", "4": "run_bash"}
    res = score(key, a, b)                        # the second annotator only checks agreement
    assert res["n"] == 4 and res["annotator_agreement"] == 0.75
    assert res["rules_vs_final"]["all"]["agreement"] == 0.75
    assert res["rules_vs_final"]["SWE-agent"]["agreement"] == 0.5
    assert res["disagreements"] == [{"item": "4", "scaffold": "SWE-agent", "rule": "run_bash", "final": "run_tests"}]


def test_nn_bin_extremes_skips_empty_bins():
    import make_numbers
    bins = [{"n": 0, "gbm_acc": None}, {"n": 372, "gbm_acc": 0.47},
            {"n": 737, "gbm_acc": 0.51}, {"n": 715, "gbm_acc": 0.59}]
    low, high = make_numbers.nn_bin_extremes(bins, "gbm_acc")
    assert low == {"n": 372, "gbm_acc": 0.47}
    assert high == {"n": 715, "gbm_acc": 0.59}


def test_macro_text_uses_a_true_minus_sign():
    import make_numbers
    assert make_numbers.macro_text("-2.1") == "\u22122.1"
    assert make_numbers.macro_text("-0.017") == "\u22120.017"
    assert make_numbers.macro_text("0.4") == "0.4"
    assert make_numbers.macro_text("run-level") == "run-level"


def test_abstract_words_expands_macros_before_counting():
    import build_paper
    defs = {"NRows": "70{,}000", "LeakAbstract": r"leaks inflate trees by \NGain{} points."}
    defs["NGain"] = "7.0"
    text = r"We use \NRows{} rows: \LeakAbstract{} Done."
    assert build_paper.abstract_words(text, defs) == 11


def test_flatten_expands_sentence_macros_defined_in_main_tex():
    # the Word converter sees only the flat source: a sentence macro left in it prints as nothing
    import build_paper
    tex = ("\\documentclass{x}\n\\newcommand{\\LeakAbstract}{the leak lifts trees by \\NGain{} points.}\n"
           "\\newcommand{\\actn}[1]{\\texttt{#1}}\n\\begin{document}\nSplit: \\LeakAbstract{} Third.\n"
           "\\end{document}\n")
    flat = build_paper.expand_text_macros(tex, {"NGain": "7.0"})
    assert "Split: the leak lifts trees by 7.0 points. Third." in flat
    assert "\\LeakAbstract" not in flat
    assert "\\newcommand{\\actn}[1]" in flat


def test_max_label_delta_compares_matching_baselines():
    import make_numbers
    ref = {"baselines": [{"index": 4, "macro_f1_mean": 0.331}, {"index": 5, "macro_f1_mean": 0.465},
                         {"key": "gru", "macro_f1_mean": 0.382}]}
    alt = {"baselines": [{"index": 4, "macro_f1_mean": 0.330}, {"index": 5, "macro_f1_mean": 0.459}]}
    assert make_numbers.max_label_delta([(ref, alt)], [(4, None), (5, None), (None, "gru")]) == "0.006"


def test_seed_spread_gives_mean_and_population_sd_of_test_scores():
    import make_numbers
    sums = [{"test": {"macro_f1": 0.40, "accuracy": 0.52}}, {"test": {"macro_f1": 0.39, "accuracy": 0.51}},
            {"test": {"macro_f1": 0.41, "accuracy": 0.53}}]
    sp = make_numbers.seed_spread(sums)
    assert sp["n"] == 3
    assert abs(sp["macro_f1_mean"] - 0.40) < 1e-9
    assert abs(sp["macro_f1_sd"] - 0.0081650) < 1e-6


def test_repo_of_finds_swe_agent_snapshots(tmp_path, monkeypatch):
    import analyze
    for corpus, sid, repo in (("real", "oh_1-turn_001", "a/b"), ("swe", "swe_00_1-turn_001", "c/d")):
        (tmp_path / corpus).mkdir()
        (tmp_path / corpus / "snapshots.jsonl").write_text(
            json.dumps({"id": sid, "repo": repo}) + "\n", encoding="utf-8")
    monkeypatch.setattr(common, "WORK", str(tmp_path))
    monkeypatch.setattr(analyze, "_REPO_OF", {})
    assert analyze.repo_of("swe_00_1-turn_001") == "c/d"
    assert analyze.repo_of("oh_1-turn_001") == "a/b"


def test_paired_over_seeds_averages_the_per_seed_differences():
    import revision_analysis as ra
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 300)
    clusters = rng.integers(0, 30, 300).tolist()
    a1, a2, b = (np.where(rng.random(300) < q, y, rng.integers(0, 4, 300)) for q in (0.7, 0.5, 0.6))
    one = [ra.paired(y, a, b, clusters)["macro_f1_delta"] for a in (a1, a2)]
    both = ra.paired_seeds(y, [a1, a2], [b], clusters)
    assert both["macro_f1_delta"] == pytest.approx(np.mean(one))
    lo, hi = both["macro_f1_delta_ci"]
    assert lo <= both["macro_f1_delta"] <= hi
    assert ra.paired_seeds(y, [a1], [b], clusters)["macro_f1_delta_ci"] == \
        ra.paired(y, a1, b, clusters)["macro_f1_delta_ci"]


def test_highlight_marks_changed_words_in_a_real_pdf(tmp_path):
    import pymupdf
    from make_highlighted import highlight
    paths = []
    for name, text in (("old", "the encoder leads the trees"), ("new", "the encoder matches the trees")):
        doc = pymupdf.open()
        for _ in range(3):
            doc.new_page().insert_text((72, 72), text)
        path = str(tmp_path / (name + ".pdf"))
        doc.save(path)
        paths.append(path)
    out = str(tmp_path / "hl.pdf")
    res = highlight(paths[0], paths[1], out)
    assert res["words_highlighted"] == 3
    kinds = [a.type[1] for page in pymupdf.open(out) for a in page.annots()]
    assert kinds == ["Highlight"] * 3


_DOCX_TEX = r"""\begin{document}
\title{T}
\author{\uppercase{A One}\authorrefmark{1}, AND \uppercase{B Two}\authorrefmark{2}}
\address[1]{First University (e-mail: a@x.org)}
\address[2]{Second Institute (e-mail: b@y.org)}
\corresp{Corresponding author: A One.}
\begin{abstract}Short abstract.\end{abstract}
\begin{keywords}k\end{keywords}
\maketitle
\section{Intro}
Text.
\begin{IEEEbiography}[{\includegraphics[width=1in,height=1.25in,clip,keepaspectratio]{figures/authors/one.jpg}}]{A ONE}
is a researcher.
\end{IEEEbiography}
\end{document}
"""


def test_docx_transform_keeps_every_affiliation(tmp_path):
    from make_docx import transform
    src = transform(_DOCX_TEX, {}, str(tmp_path))[0]
    assert "§AFF§ \\textsuperscript{1}First University" in src
    assert "§AFF§ \\textsuperscript{2}Second Institute" in src


def test_docx_transform_marks_biography_photos(tmp_path):
    from make_docx import transform
    src = transform(_DOCX_TEX, {}, str(tmp_path))[0]
    assert "§BIO§ §PHOTO:one.jpg§ \\textbf{A ONE} is a researcher." in src


def test_docx_float_picture_wraps_text_around_the_photo(tmp_path):
    import docx as _docx
    from PIL import Image
    from make_docx import float_picture
    img = str(tmp_path / "p.png")
    Image.new("RGB", (100, 125), "gray").save(img)
    d = _docx.Document()
    p = d.add_paragraph("Biography text.")
    float_picture(p, img, width_in=1.0)
    xml = p._p.xml
    assert "wp:anchor" in xml and "wp:wrapSquare" in xml and "wp:inline" not in xml
    d.save(str(tmp_path / "out.docx"))
    assert _docx.Document(str(tmp_path / "out.docx")).inline_shapes is not None


def test_docx_clear_floats_ends_the_paragraph_below_its_photo():
    import docx as _docx
    from make_docx import clear_floats
    d = _docx.Document()
    p = d.add_paragraph("Short biography.")
    clear_floats(p)
    last = p._p.findall(qn_w("r"))[-1]
    br = last.find(qn_w("br"))
    assert br is not None and br.get(qn_w("type")) == "textWrapping" and br.get(qn_w("clear")) == "all"
    # Word must not stretch the justified line that ends in that break
    assert d.settings.element.find(".//" + qn_w("doNotExpandShiftReturn")) is not None


def qn_w(tag):
    from docx.oxml.ns import qn
    return qn("w:" + tag)

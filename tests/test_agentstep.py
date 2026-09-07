"""Test suite for AgentStep.

Tests that need the encoder weights are marked `needs_weights` and skip cleanly
when the checkpoint is absent, so the suite is useful without a 626 MB download.

    pytest tests/ -v                 # everything available
    pytest tests/ -v -m "not slow"   # skip real model inference
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentstep import ALL_ACTIONS, AgentStep, Prediction, serialize  # noqa: E402
from agentstep.autolabel import autolabel, coverage, parse_id  # noqa: E402
from agentstep.predictor import DEFAULT_MODEL_DIR, ModelNotFound  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(DEFAULT_MODEL_DIR, "encoder", "model.safetensors")
needs_weights = pytest.mark.skipif(not os.path.exists(WEIGHTS),
                                   reason="encoder weights not present")


@pytest.fixture(scope="session")
def model():
    return AgentStep()


@pytest.fixture
def sample_session():
    with io.open(os.path.join(REPO, "examples", "session.json"),
                 encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# serialize
# --------------------------------------------------------------------------- #
class TestSerialize:
    def test_empty_dict_does_not_crash(self):
        out = serialize({})
        assert "[PROMPT]" in out

    @pytest.mark.parametrize("bad", [
        {"history": None},
        {"history": "not a list"},
        {"history": [None, 42, "junk"]},
        {"session_meta": None},
        {"session_meta": {"workspace": None}},
        {"current_prompt": None},
        {"session_meta": {"workspace": {"language_mix": "not a dict"}}},
        {"session_meta": {"workspace": {"open_files": "not a list"}}},
        {"session_meta": {"budget_tokens_remaining": "abc"}},
    ])
    def test_malformed_input_is_tolerated(self, bad):
        assert isinstance(serialize(bad), str)

    def test_prompt_is_included(self):
        assert "find the bug" in serialize({"current_prompt": "find the bug"})

    def test_buckets_numbers(self):
        low = serialize({"session_meta": {"budget_tokens_remaining": 100}})
        high = serialize({"session_meta": {"budget_tokens_remaining": 999_999}})
        assert "[BUDGET] low" in low
        assert "[BUDGET] high" in high

    def test_history_becomes_chain(self, sample_session):
        out = serialize(sample_session)
        assert "[HIST]" in out
        assert "run_tests" in out and "grep_search" in out

    def test_unicode_survives(self):
        assert "테스트" in serialize({"current_prompt": "테스트 좀 돌려줘"})

    def test_deterministic(self, sample_session):
        assert serialize(sample_session) == serialize(sample_session)

    def test_scheme_is_pinned_to_v1(self):
        """A stray AGENTSTEP_SER in the environment must not silently change the
        input format the shipped v1-trained encoder sees.

        Set in a subprocess, because the module reads its scheme at import time --
        monkeypatching after import would pass for the wrong reason.
        """
        env = dict(os.environ, AGENTSTEP_SER="v3", PYTHONIOENCODING="utf-8")
        code = (
            "import json, sys;"
            "sys.path.insert(0, %r);"
            "from agentstep import serialize;"
            "print(serialize({'current_prompt': 'x',"
            " 'history': [{'role': 'user', 'content': 'hello'}]}))" % REPO
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, encoding="utf-8", env=env, cwd=REPO)
        assert r.returncode == 0, r.stderr
        assert "[HIST]" in r.stdout, \
            "v1 layout expected regardless of environment, got:\n" + r.stdout
        assert "[CTX]" not in r.stdout


# --------------------------------------------------------------------------- #
# autolabel
# --------------------------------------------------------------------------- #
class TestAutolabel:
    def test_parse_id(self):
        assert parse_id("sess_abc-step_07") == ("sess_abc", 7)
        assert parse_id("sess-with-dashes-step_12") == ("sess-with-dashes", 12)

    @pytest.mark.parametrize("bad", ["no_step_marker", "sess-step_xx", "", None, 42])
    def test_parse_id_rejects_malformed(self, bad):
        assert parse_id(bad) is None

    def test_recovers_label_from_next_step(self):
        snaps = [
            {"id": "s-step_01", "history": []},
            {"id": "s-step_02", "history": [
                {"role": "assistant_action", "name": "read_file"}]},
        ]
        assert autolabel(snaps) == {"s-step_01": "read_file"}

    def test_recovers_across_a_gap(self):
        snaps = [
            {"id": "s-step_01", "history": []},
            {"id": "s-step_03", "history": [
                {"role": "assistant_action", "name": "grep_search"},
                {"role": "assistant_action", "name": "edit_file"}]},
        ]
        # step_03 is d=2 later, so the answer is 2nd-from-last.
        assert autolabel(snaps) == {"s-step_01": "grep_search"}

    def test_final_step_is_unresolvable(self):
        snaps = [{"id": "s-step_09", "history": []}]
        assert autolabel(snaps) == {}

    def test_sessions_do_not_bleed_into_each_other(self):
        snaps = [
            {"id": "a-step_01", "history": []},
            {"id": "b-step_02", "history": [
                {"role": "assistant_action", "name": "run_bash"}]},
        ]
        assert autolabel(snaps) == {}

    def test_rejects_invalid_action_names(self):
        snaps = [
            {"id": "s-step_01", "history": []},
            {"id": "s-step_02", "history": [
                {"role": "assistant_action", "name": "not_a_real_action"}]},
        ]
        assert autolabel(snaps) == {}

    def test_empty_input(self):
        assert autolabel([]) == {}
        assert coverage([]) == (0, 0)

    def test_coverage_counts(self):
        snaps = [
            {"id": "s-step_01", "history": []},
            {"id": "s-step_02", "history": [
                {"role": "assistant_action", "name": "read_file"}]},
        ]
        assert coverage(snaps) == (1, 2)

    def test_precision_on_real_data(self):
        """Derived labels must match ground truth exactly, or the premise is wrong."""
        path = os.path.join(REPO, "data", "train.jsonl")
        labels_path = os.path.join(REPO, "data", "train_labels.csv")
        if not (os.path.exists(path) and os.path.exists(labels_path)):
            pytest.skip("reference dataset not present")

        snaps = []
        with io.open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 3000:
                    break
                snaps.append(json.loads(line))

        truth = {}
        with io.open(labels_path, encoding="utf-8") as f:
            for row in csv.reader(f):
                if row and row[0] != "id":
                    truth[row[0]] = row[1]

        derived = autolabel(snaps)
        checked = [(k, v) for k, v in derived.items() if k in truth]
        assert checked, "no overlap between derived labels and ground truth"
        wrong = [(k, v, truth[k]) for k, v in checked if truth[k] != v]
        assert not wrong, "autolabel returned %d incorrect labels: %s" % (
            len(wrong), wrong[:5])


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
class TestPrediction:
    def make(self):
        probs = {a: 0.0 for a in ALL_ACTIONS}
        probs["edit_file"] = 0.7
        probs["read_file"] = 0.3
        return Prediction(probs)

    def test_action_and_confidence(self):
        p = self.make()
        assert p.action == "edit_file"
        assert p.confidence == pytest.approx(0.7)

    def test_top_is_sorted_and_truncated(self):
        p = self.make()
        assert p.top(2) == [("edit_file", 0.7), ("read_file", 0.3)]
        assert len(p.top(3)) == 3

    def test_top_handles_n_larger_than_actions(self):
        assert len(self.make().top(999)) == len(ALL_ACTIONS)

    def test_getitem(self):
        assert self.make()["read_file"] == pytest.approx(0.3)

    def test_compares_as_string(self):
        p = self.make()
        assert p == "edit_file"
        assert p != "read_file"
        assert str(p) == "edit_file"

    def test_to_dict_roundtrips(self):
        d = self.make().to_dict()
        assert d["action"] == "edit_file"
        assert set(d["probabilities"]) == set(ALL_ACTIONS)
        json.dumps(d)   # must be JSON-serialisable

    def test_to_dict_does_not_alias_internal_state(self):
        p = self.make()
        p.to_dict()["probabilities"]["edit_file"] = 999
        assert p["edit_file"] == pytest.approx(0.7)


# --------------------------------------------------------------------------- #
# AgentStep
# --------------------------------------------------------------------------- #
class TestAgentStep:
    def test_construction_is_lazy(self):
        assert AgentStep().is_loaded is False

    def test_missing_weights_raise_model_not_found(self, tmp_path):
        m = AgentStep(model_dir=str(tmp_path))
        with pytest.raises(ModelNotFound):
            m.predict({"current_prompt": "x"})

    def test_mismatched_label_order_is_rejected(self, tmp_path):
        (tmp_path / "model_config.json").write_text(
            json.dumps({"label_order": ["only_one"]}), encoding="utf-8")
        with pytest.raises(ValueError, match="label_order"):
            AgentStep(model_dir=str(tmp_path))

    def test_explain_matches_serialize(self, sample_session):
        assert AgentStep().explain(sample_session) == serialize(sample_session)

    def test_empty_batch_short_circuits(self):
        """Must not touch the weights at all for an empty batch."""
        m = AgentStep(model_dir="/definitely/not/a/path")
        assert m.predict_proba_batch([]) == []

    def test_repr_does_not_load(self):
        m = AgentStep()
        repr(m)
        assert not m.is_loaded

    @needs_weights
    @pytest.mark.slow
    def test_predict_returns_valid_action(self, model, sample_session):
        assert model.predict(sample_session) in ALL_ACTIONS

    @needs_weights
    @pytest.mark.slow
    def test_probabilities_are_a_distribution(self, model, sample_session):
        p = model.predict_proba(sample_session)
        assert set(p.probabilities) == set(ALL_ACTIONS)
        assert sum(p.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
        assert all(0.0 <= v <= 1.0 for v in p.probabilities.values())

    @needs_weights
    @pytest.mark.slow
    def test_batch_matches_single(self, model, sample_session):
        """Order restoration after length-sorting must be exact."""
        sessions = [
            {"current_prompt": "run the tests"},
            sample_session,
            {"current_prompt": "a much longer prompt " * 30},
            {"current_prompt": "hi"},
        ]
        batched = model.predict_batch(sessions)
        singles = [model.predict(s) for s in sessions]
        assert batched == singles

    @needs_weights
    @pytest.mark.slow
    def test_empty_session_still_predicts(self, model):
        assert model.predict({}) in ALL_ACTIONS


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run_cli(*args, stdin=None):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-m", "agentstep.cli", *args],
                          cwd=REPO, capture_output=True, text=True,
                          encoding="utf-8", input=stdin, env=env)


class TestCLI:
    def test_no_args_shows_help(self):
        r = run_cli()
        assert r.returncode == 1
        assert "usage" in r.stdout.lower()

    def test_actions_lists_all_14(self):
        r = run_cli("actions")
        assert r.returncode == 0
        assert r.stdout.split() == ALL_ACTIONS

    def test_info_runs(self):
        r = run_cli("info")
        assert r.returncode == 0
        assert "AgentStep" in r.stdout

    def test_missing_file_is_a_clean_error(self):
        r = run_cli("predict", "no_such_file.json")
        assert r.returncode != 0
        assert "Traceback" not in r.stderr
        assert "no such file" in (r.stdout + r.stderr).lower()

    def test_malformed_json_is_a_clean_error(self, tmp_path):
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"current_prompt": "ok"}\n{broken\n', encoding="utf-8")
        r = run_cli("predict", str(bad))
        assert r.returncode != 0
        assert "Traceback" not in r.stderr

    def test_missing_weights_is_a_clean_error(self, tmp_path):
        r = run_cli("predict", "-p", "hello", "--model-dir", str(tmp_path))
        assert r.returncode != 0
        assert "Traceback" not in r.stderr, \
            "missing weights should be a friendly message, not a traceback"

    def test_autolabel_to_stdout(self, tmp_path):
        f = tmp_path / "s.jsonl"
        f.write_text(
            json.dumps({"id": "s-step_01", "history": []}) + "\n" +
            json.dumps({"id": "s-step_02", "history": [
                {"role": "assistant_action", "name": "read_file"}]}) + "\n",
            encoding="utf-8")
        r = run_cli("autolabel", str(f))
        assert r.returncode == 0
        assert "s-step_01,read_file" in r.stdout

    def test_autolabel_to_csv(self, tmp_path):
        f = tmp_path / "s.jsonl"
        out = tmp_path / "labels.csv"
        f.write_text(
            json.dumps({"id": "s-step_01", "history": []}) + "\n" +
            json.dumps({"id": "s-step_02", "history": [
                {"role": "assistant_action", "name": "edit_file"}]}) + "\n",
            encoding="utf-8")
        r = run_cli("autolabel", str(f), "-o", str(out))
        assert r.returncode == 0
        rows = list(csv.reader(io.open(out, encoding="utf-8")))
        assert rows[0] == ["id", "action"]
        assert ["s-step_01", "edit_file"] in rows

    @needs_weights
    @pytest.mark.slow
    def test_predict_json_output_is_always_a_list(self, tmp_path):
        """Scripts must not have to special-case a single-row file."""
        f = tmp_path / "one.jsonl"
        f.write_text(json.dumps({"current_prompt": "run tests"}) + "\n",
                     encoding="utf-8")
        r = run_cli("predict", str(f), "--json")
        assert r.returncode == 0
        payload = json.loads(r.stdout)
        assert isinstance(payload, list), "single-row --json should still be a list"
        assert payload[0]["action"] in ALL_ACTIONS

    @needs_weights
    @pytest.mark.slow
    def test_predict_from_stdin_jsonl(self):
        r = run_cli("predict", "-", "--no-color",
                    stdin='{"current_prompt": "run the tests"}\n')
        assert r.returncode == 0, r.stderr

    @needs_weights
    @pytest.mark.slow
    def test_top_zero_does_not_crash(self):
        r = run_cli("predict", "-p", "hello", "--top", "0", "--no-color")
        assert "Traceback" not in r.stderr

    @needs_weights
    @pytest.mark.slow
    def test_score_writes_csv(self, tmp_path):
        f = tmp_path / "s.jsonl"
        out = tmp_path / "p.csv"
        f.write_text(json.dumps({"id": "a-step_01",
                                 "current_prompt": "run the tests"}) + "\n",
                     encoding="utf-8")
        r = run_cli("score", str(f), "-o", str(out))
        assert r.returncode == 0, r.stderr
        rows = list(csv.reader(io.open(out, encoding="utf-8")))
        assert rows[0] == ["id", "action"]
        assert rows[1][1] in ALL_ACTIONS

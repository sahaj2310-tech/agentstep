"""Canonical serialization of a session snapshot into a single text string.

THIS FILE IS THE SINGLE SOURCE OF TRUTH for how a session snapshot is turned
into text. The exact same function ran during training, so if you change anything
here the input distribution drifts away from what the encoder was fitted on and
accuracy degrades silently -- no error, just worse predictions. Treat it as
frozen unless you are retraining.

The 14 target actions (case-sensitive, order fixed):
"""

from __future__ import annotations

from typing import Any, Dict, List

# Fixed action order — the encoder head, the config, and every label map all
# index into this list. Never reorder it.
ALL_ACTIONS: List[str] = [
    "read_file",
    "grep_search",
    "list_directory",
    "glob_pattern",
    "edit_file",
    "write_file",
    "apply_patch",
    "run_bash",
    "run_tests",
    "lint_or_typecheck",
    "ask_user",
    "plan_task",
    "web_search",
    "respond_only",
]

# The 13 action names that can appear in history (respond_only never does).
HISTORY_ACTIONS: List[str] = [c for c in ALL_ACTIONS if c != "respond_only"]

# How many trailing history entries / user turns to keep verbatim.
MAX_HIST_ACTIONS = 8
MAX_USER_TURNS = 2
MAX_OPEN_FILES = 4
MAX_LANG_MIX = 4
MAX_TRANSCRIPT = 12  # v3: last N interleaved user/action turns


# --------------------------------------------------------------------------- #
# Small helpers — all defensive against missing / null / wrong-typed fields.
# --------------------------------------------------------------------------- #
def _s(x: Any) -> str:
    """Coerce anything to a stripped string; None -> ''."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x.strip()
    return str(x)


def _bucket_budget(v: Any) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "unk"
    if v < 40_000:
        return "low"
    if v < 120_000:
        return "mid"
    return "high"


def _bucket_loc(v: Any) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "unk"
    if v < 2_000:
        return "small"
    if v < 30_000:
        return "mid"
    return "large"


def _bucket_elapsed(v: Any) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "unk"
    if v < 120:
        return "short"
    if v < 900:
        return "mid"
    return "long"


def _outcome_tag(result_summary: Any) -> str:
    """Compress a result_summary string down to a short outcome token."""
    r = _s(result_summary).lower()
    if not r:
        return ""
    if r.startswith("pass") or "pass:" in r or " passed" in r or "passed" in r:
        if "fail" in r:
            return "mixed"
        return "pass"
    if "fail" in r or "error" in r or "err" in r:
        return "fail"
    if "no match" in r or "0 match" in r or "not found" in r:
        return "none"
    if "match" in r:
        return "hit"
    if r.startswith("ok"):
        return "ok"
    return "ok"


# Serialization schemes. v1 is a compact action chain plus the last user turns.
# v2 enriches each history entry with its key args (paths/patterns/commands),
# which helps disambiguate the exploration cluster (read_file vs grep_search vs
# list_directory vs glob_pattern). v3 interleaves a chronological transcript;
# v4 keeps everything untruncated.
#
# A model is only valid for the scheme it was trained on, so the scheme travels
# with the model (models/model_config.json "serialization") rather than living in
# the environment -- an env var here would silently reshape the input to a model
# trained on something else, degrading accuracy with no error.
SCHEMES = ("v1", "v2", "v3", "v4", "v4p")
# v4p is v4 with the current prompt moved to the front, so that truncation at
# the subword limit cuts the oldest context rather than the request.
DEFAULT_SCHEME = "v1"

# which arg carries the most signal for each action name
_ARG_KEY = {
    "read_file": "path", "edit_file": "path", "write_file": "path",
    "list_directory": "path", "lint_or_typecheck": "target",
    "run_tests": "target", "run_bash": "cmd", "grep_search": "pattern",
    "glob_pattern": "pattern", "web_search": "query", "plan_task": "goal",
}


def _short(v: Any, n: int = 40) -> str:
    s = _s(v)
    return s[:n]


def _compress_action(entry: Dict[str, Any], scheme: str = DEFAULT_SCHEME) -> str:
    """`name(outcome)` (+ key arg under v2/v3) for one assistant_action entry."""
    name = _s(entry.get("name")) or "action"
    tag = _outcome_tag(entry.get("result_summary"))
    base = f"{name}({tag})" if tag else name
    if scheme not in ("v2", "v3"):
        return base
    args = entry.get("args") or {}
    if not isinstance(args, dict):
        return base
    if name == "grep_search":
        arg = _short(args.get("pattern"))
        scope = _short(args.get("scope"), 24)
        detail = f"{arg}@{scope}" if scope else arg
    elif name == "apply_patch":
        nf = args.get("n_files")
        detail = f"{nf}f" if nf is not None else ""
    elif name == "edit_file":
        detail = _short(args.get("path"))
        sym = _short(args.get("target_symbol"), 24)
        if sym:
            detail = f"{detail}:{sym}"
    else:
        key = _ARG_KEY.get(name)
        detail = _short(args.get(key)) if key else ""
    return f"{base}[{detail}]" if detail else base


# --------------------------------------------------------------------------- #
# Main entry point.
# --------------------------------------------------------------------------- #
def serialize(sample: Dict[str, Any], scheme: str = DEFAULT_SCHEME) -> str:
    """Turn one session snapshot into the canonical text string.

    Args:
        sample: the snapshot. Every field is optional; missing or wrongly-typed
            values are tolerated rather than raising.
        scheme: one of `SCHEMES`. Must match what the model was trained on --
            callers get this from the model's own config, not the environment.
    """
    if scheme not in SCHEMES:
        raise ValueError("unknown serialization scheme %r; expected one of %s"
                         % (scheme, ", ".join(SCHEMES)))
    if scheme == "v4p":
        text = serialize(sample, "v4")
        k = text.rfind("\n[PROMPT] ")
        return text[k + 1:] + "\n" + text[:k]
    meta = sample.get("session_meta") or {}
    ws = meta.get("workspace") or {}
    history = sample.get("history") or []
    if not isinstance(history, list):
        history = []

    parts: List[str] = []

    # --- meta tokens -------------------------------------------------------- #
    tier = _s(meta.get("user_tier")) or "unk"
    lang = _s(meta.get("language_pref")) or "unk"
    turn = _s(meta.get("turn_index")) or "0"
    ci = _s(ws.get("last_ci_status")) or "none"
    git = "dirty" if ws.get("git_dirty") else "clean"
    budget = _bucket_budget(meta.get("budget_tokens_remaining"))
    loc = _bucket_loc(ws.get("loc"))
    elapsed = _bucket_elapsed(meta.get("elapsed_session_sec"))

    parts.append(
        f"[TIER] {tier} [LANG] {lang} [TURN] {turn} [CI] {ci} "
        f"[GIT] {git} [BUDGET] {budget} [LOC] {loc} [ELAPSED] {elapsed}"
    )

    # --- workspace language mix -------------------------------------------- #
    lm = ws.get("language_mix") or {}
    if isinstance(lm, dict) and lm:
        top = sorted(lm.items(), key=lambda kv: -(kv[1] if isinstance(kv[1], (int, float)) else 0))
        lm_str = " ".join(f"{k}:{float(v):.2f}" for k, v in top[:MAX_LANG_MIX]
                          if isinstance(v, (int, float)))
        if lm_str:
            parts.append(f"[LM] {lm_str}")

    # --- open files --------------------------------------------------------- #
    of = ws.get("open_files") or []
    if isinstance(of, list) and of:
        files = " ".join(_s(f) for f in of[:MAX_OPEN_FILES] if _s(f))
        if files:
            parts.append(f"[FILES] {files}")

    if scheme == "v4":
        # v4: FULL-INFORMATION transcript. Nothing dropped: every history entry in
        # chronological order with role, ALL args (key=value) and the FULL
        # result_summary, plus raw numeric meta appended after the bucketed tokens
        # so the v1-style anchors still line up. Intended for retraining a
        # long-context model (max_length >= 1024) with
        # tokenizer.truncation_side='left' so the [PROMPT] tail survives.
        parts.append(
            f"[RAW] budget={_s(meta.get('budget_tokens_remaining'))} "
            f"loc={_s(ws.get('loc'))} elapsed={_s(meta.get('elapsed_session_sec'))}"
        )
        turns = []
        for entry in history:
            if not isinstance(entry, dict):
                continue
            role = entry.get("role")
            if role == "assistant_action":
                name = _s(entry.get("name")) or "action"
                args = entry.get("args") or {}
                if isinstance(args, dict) and args:
                    astr = ", ".join(f"{k}={_short(v, 60)}" for k, v in args.items())
                else:
                    astr = ""
                rs = _short(entry.get("result_summary"), 160)
                line = f"A: {name}({astr})"
                if rs:
                    line += f" -> {rs}"
                turns.append(line)
            elif role == "user":
                c = _s(entry.get("content"))
                if c:
                    turns.append("U: " + c)
        parts.append("[CTX]\n" + ("\n".join(turns) if turns else "none"))
    elif scheme == "v3":
        # v3: chronological transcript (user <-> action interleaved, with args) so
        # coreference like "그 파일"(that file) can resolve against prior turns —
        # targets the exploration-cluster ambiguity. Keep the last MAX_TRANSCRIPT turns.
        turns = []
        for entry in history:
            if not isinstance(entry, dict):
                continue
            role = entry.get("role")
            if role == "assistant_action":
                turns.append("A: " + _compress_action(entry, scheme))
            elif role == "user":
                c = _s(entry.get("content"))
                if c:
                    turns.append("U: " + c)
        if turns:
            parts.append("[CTX]\n" + "\n".join(turns[-MAX_TRANSCRIPT:]))
        else:
            parts.append("[CTX] none")
    else:
        # v1/v2: action chain + last user turns (separated).
        actions: List[str] = []
        user_turns: List[str] = []
        for entry in history:
            if not isinstance(entry, dict):
                continue
            role = entry.get("role")
            if role == "assistant_action":
                actions.append(_compress_action(entry, scheme))
            elif role == "user":
                c = _s(entry.get("content"))
                if c:
                    user_turns.append(c)

        if actions:
            chain = " > ".join(actions[-MAX_HIST_ACTIONS:])
            parts.append(f"[HIST] {chain}")
        else:
            parts.append("[HIST] none")

        if user_turns:
            last_users = user_turns[-MAX_USER_TURNS:]
            parts.append("[LAST_USER] " + " || ".join(last_users))

    # --- current prompt (the single most important feature) ---------------- #
    prompt = _s(sample.get("current_prompt"))
    parts.append(f"[PROMPT] {prompt}")

    return "\n".join(parts)


if __name__ == "__main__":
    # tiny self-test on edge cases
    tests = [
        {},  # totally empty
        {"current_prompt": "run the tests"},  # no meta/history
        {
            "id": "x-step_00",
            "session_meta": {"user_tier": "pro", "language_pref": "ko",
                             "workspace": {"language_mix": {"py": 0.8},
                                           "open_files": ["a.py"], "git_dirty": True,
                                           "last_ci_status": "failed", "loc": 42},
                             "budget_tokens_remaining": 5000, "turn_index": 0,
                             "elapsed_session_sec": 10},
            "history": [],
            "current_prompt": "단계 좀 쪼개줘 ㅎ",
        },
    ]
    for t in tests:
        print(serialize(t))
        print("-" * 60)

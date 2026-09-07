"""Hand-engineered features for the GBM (Model B).

Everything here is computable in milliseconds and must NOT depend on any label
information. `build_dense_features` returns a numpy matrix + column names from raw
samples, and `TextVectorizer` wraps TF-IDF -> SVD so it can be fit once and reused.

The bundled model is encoder-only, so nothing here runs unless you train a GBM and
enable it in models/model_config.json. Kept so that path needs no new code.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import numpy as np

from .serialize import ALL_ACTIONS, HISTORY_ACTIONS, serialize

# --------------------------------------------------------------------------- #
# Lexical cues
# --------------------------------------------------------------------------- #
_KOREAN_RE = re.compile(r"[가-힣]")
_URL_RE = re.compile(r"https?://|www\.|\.com|\.io|\.org", re.I)
_PATH_RE = re.compile(r"[\w./\-]+\.\w{1,5}\b")
_NUM_RE = re.compile(r"\d")

_IMPERATIVE_EN = [
    "run", "test", "fix", "add", "open", "read", "check", "find", "search",
    "write", "edit", "patch", "make", "show", "list", "grep", "look", "build",
    "install", "update", "remove", "delete", "create", "rename", "refactor",
]
_IMPERATIVE_KO = [
    "찾아", "고쳐", "실행", "열어", "해줘", "만들어", "수정", "확인", "보여",
    "추가", "삭제", "바꿔", "테스트", "돌려", "쪼개", "정리",
]
_SHELL_TOKENS = [
    "npm", "pytest", "git", "docker", "pip", "yarn", "cargo", "go ", "make",
    "bash", "sh ", "curl", "wget", "kubectl", "python", "node", "./",
]
_QUESTION_TOKENS = ["?", "어떻게", "왜", "뭐", "which", "what", "how", "should i", "할까"]


def _txt(x: Any) -> str:
    if x is None:
        return ""
    return x if isinstance(x, str) else str(x)


def _parse_result_summary(r: str) -> Dict[str, float]:
    """Pull numeric / outcome signal out of a result_summary string."""
    r_low = r.lower()
    out = {
        "rs_pass": 0.0, "rs_fail": 0.0, "rs_matches": 0.0,
        "rs_files": 0.0, "rs_added": 0.0, "rs_removed": 0.0,
    }
    if not r_low:
        return out
    if "pass" in r_low and "fail" not in r_low:
        out["rs_pass"] = 1.0
    if "fail" in r_low or "error" in r_low:
        out["rs_fail"] = 1.0
    m = re.search(r"(\d+)\s*match", r_low)
    if m:
        out["rs_matches"] = float(m.group(1))
    m = re.search(r"patched\s+(\d+)\s*file", r_low)
    if m:
        out["rs_files"] = float(m.group(1))
    m = re.search(r"\((\d+)\+/(\d+)-\)", r_low)
    if m:
        out["rs_added"] = float(m.group(1))
        out["rs_removed"] = float(m.group(2))
    return out


def _dense_feature_names() -> List[str]:
    names = [
        "turn_index", "hist_len", "n_actions", "n_user_turns",
        "budget", "budget_low", "budget_high",
        "loc", "elapsed", "elapsed_per_turn",
        "git_dirty", "ci_failed", "ci_passed", "ci_none",
        "tier_free", "tier_pro", "tier_enterprise",
        "lang_ko", "lang_en", "lang_mixed",
        "n_open_files",
        "prompt_len_char", "prompt_len_word", "prompt_has_q",
        "prompt_korean_ratio", "prompt_has_url", "prompt_n_paths",
        "prompt_has_num", "prompt_imperative_en", "prompt_imperative_ko",
        "prompt_shell_tokens",
        "top_lang_py", "top_lang_js_ts", "top_lang_other",
    ]
    # last-action one-hot + per-action counts in history
    names += [f"last_{a}" for a in HISTORY_ACTIONS]
    names += [f"prev_{a}" for a in HISTORY_ACTIONS]          # second to last
    names += [f"cnt_{a}" for a in HISTORY_ACTIONS]
    names += list(_parse_result_summary("").keys())          # last result summary
    return names


DENSE_FEATURE_NAMES = _dense_feature_names()


def _row_features(sample: Dict[str, Any]) -> List[float]:
    meta = sample.get("session_meta") or {}
    ws = meta.get("workspace") or {}
    history = sample.get("history") or []
    if not isinstance(history, list):
        history = []
    prompt = _txt(sample.get("current_prompt"))
    p_low = prompt.lower()

    def num(v, default=0.0):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    actions = [e for e in history if isinstance(e, dict) and e.get("role") == "assistant_action"]
    users = [e for e in history if isinstance(e, dict) and e.get("role") == "user"]

    turn_index = num(meta.get("turn_index"))
    budget = num(meta.get("budget_tokens_remaining"))
    loc = num(ws.get("loc"))
    elapsed = num(meta.get("elapsed_session_sec"))
    tier = _txt(meta.get("user_tier"))
    lang = _txt(meta.get("language_pref"))
    ci = _txt(ws.get("last_ci_status"))
    lm = ws.get("language_mix") or {}
    top_lang = ""
    if isinstance(lm, dict) and lm:
        top_lang = max(lm.items(), key=lambda kv: kv[1] if isinstance(kv[1], (int, float)) else -1)[0]

    korean = _KOREAN_RE.findall(prompt)
    korean_ratio = len(korean) / max(len(prompt), 1)

    feats = [
        turn_index,
        float(len(history)),
        float(len(actions)),
        float(len(users)),
        budget,
        1.0 if budget < 40_000 else 0.0,
        1.0 if budget >= 120_000 else 0.0,
        loc,
        elapsed,
        elapsed / max(turn_index, 1.0),
        1.0 if ws.get("git_dirty") else 0.0,
        1.0 if ci == "failed" else 0.0,
        1.0 if ci == "passed" else 0.0,
        1.0 if ci in ("none", "") else 0.0,
        1.0 if tier == "free" else 0.0,
        1.0 if tier == "pro" else 0.0,
        1.0 if tier == "enterprise" else 0.0,
        1.0 if lang == "ko" else 0.0,
        1.0 if lang == "en" else 0.0,
        1.0 if lang == "mixed" else 0.0,
        float(len(ws.get("open_files") or []) if isinstance(ws.get("open_files"), list) else 0),
        float(len(prompt)),
        float(len(prompt.split())),
        1.0 if any(t in p_low for t in _QUESTION_TOKENS) else 0.0,
        korean_ratio,
        1.0 if _URL_RE.search(prompt) else 0.0,
        float(len(_PATH_RE.findall(prompt))),
        1.0 if _NUM_RE.search(prompt) else 0.0,
        float(sum(1 for w in _IMPERATIVE_EN if w in p_low)),
        float(sum(1 for w in _IMPERATIVE_KO if w in prompt)),
        float(sum(1 for w in _SHELL_TOKENS if w in p_low)),
        1.0 if top_lang == "py" else 0.0,
        1.0 if top_lang in ("js", "ts", "tsx", "jsx") else 0.0,
        1.0 if top_lang not in ("py", "js", "ts", "tsx", "jsx", "") else 0.0,
    ]

    # last / prev action one-hot
    last_name = _txt(actions[-1].get("name")) if actions else ""
    prev_name = _txt(actions[-2].get("name")) if len(actions) >= 2 else ""
    feats += [1.0 if last_name == a else 0.0 for a in HISTORY_ACTIONS]
    feats += [1.0 if prev_name == a else 0.0 for a in HISTORY_ACTIONS]

    # per-action counts
    counts = {a: 0.0 for a in HISTORY_ACTIONS}
    for e in actions:
        n = _txt(e.get("name"))
        if n in counts:
            counts[n] += 1.0
    feats += [counts[a] for a in HISTORY_ACTIONS]

    # last result summary parse
    last_rs = _txt(actions[-1].get("result_summary")) if actions else ""
    rs = _parse_result_summary(last_rs)
    feats += list(rs.values())

    return feats


def build_dense_features(samples: List[Dict[str, Any]]) -> np.ndarray:
    """Return an (N, D) float32 matrix of engineered features."""
    return np.asarray([_row_features(s) for s in samples], dtype=np.float32)


# --------------------------------------------------------------------------- #
# TF-IDF -> SVD over the serialized text (dense, fittable, picklable).
# --------------------------------------------------------------------------- #
class TextVectorizer:
    """word(1-2) + char(3-5) TF-IDF concatenated, reduced to `n_components` via SVD."""

    def __init__(self, n_components: int = 256, random_state: int = 42):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD

        self.word = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=60_000,
            sublinear_tf=True, lowercase=True,
        )
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3,
            max_features=60_000, sublinear_tf=True, lowercase=True,
        )
        self.svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self._fitted = False

    def _concat(self, texts: List[str]):
        from scipy.sparse import hstack
        Xw = self.word.transform(texts)
        Xc = self.char.transform(texts)
        return hstack([Xw, Xc]).tocsr()

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        self.word.fit(texts)
        self.char.fit(texts)
        X = self._concat(texts)
        out = self.svd.fit_transform(X)
        self._fitted = True
        return out.astype(np.float32)

    def transform(self, texts: List[str]) -> np.ndarray:
        X = self._concat(texts)
        return self.svd.transform(X).astype(np.float32)


def build_matrix(samples: List[Dict[str, Any]],
                 vectorizer: "TextVectorizer",
                 fit: bool = False) -> Tuple[np.ndarray, List[str]]:
    """Full GBM design matrix: [dense engineered | text SVD]."""
    dense = build_dense_features(samples)
    texts = [serialize(s) for s in samples]
    if fit:
        svd = vectorizer.fit_transform(texts)
    else:
        svd = vectorizer.transform(texts)
    X = np.hstack([dense, svd]).astype(np.float32)
    names = DENSE_FEATURE_NAMES + [f"svd_{i}" for i in range(svd.shape[1])]
    return X, names


LABEL_TO_IDX = {c: i for i, c in enumerate(ALL_ACTIONS)}
IDX_TO_LABEL = {i: c for i, c in enumerate(ALL_ACTIONS)}

"""Shared data loading, splitting, grouping and metrics for all experiments.

Every number in the paper is produced by a script in this folder that imports
this module, so the split, the action grouping and the metric definitions are
defined exactly once.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "experiments", "results")
WORK = os.environ.get("AGENTSTEP_WORK",
                      os.path.join(os.path.expanduser("~"), ".agentstep_work"))

SEED = 42
TEST_FRACTION = 0.2
VAL_FRACTION = 0.1          # share of the training groups held out for model selection

# Fixed label order; the encoder head and every table index into it.
ACTIONS: List[str] = [
    "read_file", "grep_search", "list_directory", "glob_pattern",
    "edit_file", "write_file", "apply_patch",
    "run_bash", "run_tests", "lint_or_typecheck",
    "ask_user", "plan_task", "web_search", "respond_only",
]
A2I = {a: i for i, a in enumerate(ACTIONS)}

# One exhaustive, mutually exclusive grouping, fixed before any model was run.
# Each group is a phase of the observe, change, verify loop of a coding agent.
GROUPS: Dict[str, List[str]] = {
    "gather": ["read_file", "grep_search", "list_directory", "glob_pattern", "web_search"],
    "modify": ["edit_file", "write_file", "apply_patch"],
    "execute": ["run_bash", "run_tests", "lint_or_typecheck"],
    "dialogue": ["ask_user", "plan_task", "respond_only"],
}
ACTION_GROUP: Dict[str, str] = {a: g for g, acts in GROUPS.items() for a in acts}
assert sorted(ACTION_GROUP) == sorted(ACTIONS), "grouping must cover every action exactly once"


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def save_json(name: str, obj) -> str:
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name + ".json")
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    return path


def load_json(name: str):
    with io.open(os.path.join(RESULTS, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def load_sim() -> Tuple[List[dict], Dict[str, str]]:
    """The 70,000 labeled snapshots of the simulated competition corpus."""
    rows = []
    with io.open(os.path.join(REPO, "data", "train.jsonl"), encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    truth = {}
    with io.open(os.path.join(REPO, "data", "train_labels.csv"), encoding="utf-8") as f:
        for r in csv.reader(f):
            if r and r[0] != "id":
                truth[r[0]] = r[1]
    return rows, truth


# --------------------------------------------------------------------------- #
# Grouping keys and splits
# --------------------------------------------------------------------------- #
def session_of(row_id: str) -> str:
    return row_id.rsplit("-step_", 1)[0]


def step_of(row_id: str) -> int:
    return int(row_id.rsplit("-step_", 1)[1])


def sim_group(row_id: str) -> str:
    """Split unit for the simulated corpus.

    Sessions named sess_sim_<date>_<n> are independent. Sessions named
    sess_au_<base>_<variant> share a project scenario across variants, so all
    variants of one base go to the same side of the split.
    """
    s = session_of(row_id)
    if s.startswith("sess_au_"):
        return "_".join(s.split("_")[:3])
    return s


def unit_hash(key: str, salt: str, seed: int = SEED) -> float:
    h = hashlib.sha256(("%d:%s:%s" % (seed, salt, key)).encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def three_way_split(keys: Sequence[str], seed: int = SEED,
                    test_fraction: float = TEST_FRACTION,
                    val_fraction: float = VAL_FRACTION) -> List[str]:
    """Assign each row to fit, val or test from a stable hash of its group key.

    The assignment depends only on the key and the seed, so it does not change
    with row order, Python version, or which rows happen to be loaded.
    """
    out = []
    for k in keys:
        if unit_hash(k, "test", seed) < test_fraction:
            out.append("test")
        elif unit_hash(k, "val", seed) < val_fraction:
            out.append("val")
        else:
            out.append("fit")
    return out


def row_level_split(n: int, seed: int = SEED, test_fraction: float = TEST_FRACTION,
                    val_fraction: float = VAL_FRACTION) -> List[str]:
    """The leaky alternative: rows are assigned independently of their session."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        u = rng.random()
        if u < test_fraction:
            out.append("test")
        elif rng.random() < val_fraction:
            out.append("val")
        else:
            out.append("fit")
    return out


def assert_disjoint(keys: Sequence[str], parts: Sequence[str]) -> None:
    sides: Dict[str, set] = {}
    for k, p in zip(keys, parts):
        sides.setdefault(p, set()).add(k)
    names = list(sides)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = sides[names[i]] & sides[names[j]]
            assert not inter, "group keys shared by %s and %s: %d" % (names[i], names[j], len(inter))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def confusion(y_true: Sequence[int], y_pred: Sequence[int], k: int = len(ACTIONS)) -> np.ndarray:
    m = np.zeros((k, k), dtype=np.int64)
    np.add.at(m, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return m


def scores_from_confusion(m: np.ndarray) -> Dict[str, Any]:
    """Accuracy, macro-F1 and per-class scores.

    Macro-F1 averages over every class that occurs in the truth or in the
    predictions, so a class the model invents still costs it.
    """
    tp = np.diag(m).astype(float)
    support = m.sum(axis=1).astype(float)
    predicted = m.sum(axis=0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(predicted > 0, tp / predicted, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    active = (support > 0) | (predicted > 0)
    total = m.sum()
    return {
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "macro_f1": float(f1[active].mean()) if active.any() else 0.0,
        "precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(),
        "support": support.astype(int).tolist(), "n": int(total),
    }


def evaluate(y_true: Sequence[int], y_pred: Sequence[int], k: int = len(ACTIONS)) -> Dict[str, Any]:
    return scores_from_confusion(confusion(y_true, y_pred, k))


def cluster_bootstrap(y_true: Sequence[int], y_pred: Sequence[int], clusters: Sequence[str],
                      n_boot: int = 1000, seed: int = SEED, k: int = len(ACTIONS)) -> Dict[str, List[float]]:
    """95% percentile intervals for accuracy and macro-F1, resampling whole sessions.

    Snapshots of one session are correlated, so rows are not independent draws;
    resampling sessions keeps that dependence inside every replicate.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ids = {}
    cl = np.array([ids.setdefault(c, len(ids)) for c in clusters])
    n_cl = len(ids)
    per_cluster = np.zeros((n_cl, k, k), dtype=np.int64)
    np.add.at(per_cluster, (cl, y_true, y_pred), 1)
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, n_cl, size=n_cl)
        m = per_cluster[pick].sum(axis=0)
        s = scores_from_confusion(m)
        accs.append(s["accuracy"])
        f1s.append(s["macro_f1"])
    return {"accuracy_ci": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
            "macro_f1_ci": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]}


def paired_bootstrap_delta(y_true, pred_a, pred_b, clusters, n_boot: int = 1000,
                           seed: int = SEED, k: int = len(ACTIONS)) -> Dict[str, object]:
    """Session-level paired bootstrap of the macro-F1 and accuracy difference (a minus b).

    pred_a and pred_b may also be lists of prediction vectors, one per training seed: each
    resample then scores the mean over seeds, so the interval covers both the test sample
    and the variation between seeds."""
    y_true = np.asarray(y_true)
    pa = np.atleast_2d(np.asarray(pred_a))
    pb = np.atleast_2d(np.asarray(pred_b))
    ids = {}
    cl = np.array([ids.setdefault(c, len(ids)) for c in clusters])
    n_cl = len(ids)

    def confusions(preds):
        out = np.zeros((len(preds), n_cl, k, k), dtype=np.int64)
        for s, p in enumerate(preds):
            np.add.at(out[s], (cl, y_true, p), 1)
        return out

    ca, cb = confusions(pa), confusions(pb)

    def mean_scores(c, pick):
        sc = [scores_from_confusion(c[s][pick].sum(axis=0)) for s in range(len(c))]
        return np.mean([x["macro_f1"] for x in sc]), np.mean([x["accuracy"] for x in sc])

    rng = np.random.default_rng(seed)
    d_f1, d_acc = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, n_cl, size=n_cl)
        fa, aa = mean_scores(ca, pick)
        fb, ab = mean_scores(cb, pick)
        d_f1.append(fa - fb)
        d_acc.append(aa - ab)
    d_f1 = np.asarray(d_f1)
    d_acc = np.asarray(d_acc)
    return {
        "macro_f1_delta_ci": [float(np.percentile(d_f1, 2.5)), float(np.percentile(d_f1, 97.5))],
        "accuracy_delta_ci": [float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5))],
        "p_macro_f1_le_0": float((d_f1 <= 0).mean()),
    }


def to_groups(labels: Iterable[int]) -> List[int]:
    names = list(GROUPS)
    return [names.index(ACTION_GROUP[ACTIONS[i]]) for i in labels]


def wilson(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def ece(probs: np.ndarray, y_true: Sequence[int], n_bins: int = 15) -> float:
    """Expected calibration error with equal-width confidence bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == np.asarray(y_true)).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            e += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(e)

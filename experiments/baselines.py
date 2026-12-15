"""Six baselines on either corpus, under a grouped or a leaky row-level split.

All baselines are fitted on the fitting rows only and scored on the test rows,
the same rows the encoders are scored on, so every number is comparable.

    python experiments/baselines.py --corpus sim --split group
    python experiments/baselines.py --corpus sim --split row
    python experiments/baselines.py --corpus real --split repo      # also instance, traj, row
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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common  # noqa: E402
from common import ACTIONS, A2I  # noqa: E402

HIST_ITEM = re.compile(r"([a-z_]+)\(([a-z]*)\)")


# --------------------------------------------------------------------------- #
# Corpus adapters: every example becomes (id, cluster, key, label, request, text, hist, outs, turn)
# --------------------------------------------------------------------------- #
def load_examples(corpus: str, split: str, real_path: str, salt: int = common.SEED):
    ex = []
    if corpus == "sim":
        from agentstep.serialize import _outcome_tag, serialize
        rows, truth = common.load_sim()
        for r in rows:
            acts = [e for e in (r.get("history") or []) if e.get("role") == "assistant_action"]
            ex.append({
                "id": r["id"], "cluster": common.session_of(r["id"]),
                "key": common.sim_group(r["id"]), "label": A2I[truth[r["id"]]],
                "request": r.get("current_prompt") or "", "text": serialize(r, "v1"),
                "hist": [a.get("name") for a in acts],
                "outs": [_outcome_tag(a.get("result_summary")) for a in acts],
                "turn": int(r.get("session_meta", {}).get("turn_index") or 0), "raw": r,
            })
    else:
        key_name = {"group": "repo", "repo": "repo", "instance": "instance", "traj": "traj"}.get(split, "repo")
        with io.open(real_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                text = r["text"]
                m = re.search(r"^\[HIST\] (.*)$", text, re.M)
                items = HIST_ITEM.findall(m.group(1)) if m else []
                t = re.search(r"^\[TASK\] (.*)$", text, re.M)
                ex.append({
                    "id": r["id"], "cluster": r["traj"], "key": r[key_name], "label": A2I[r["label"]],
                    "request": t.group(1) if t else "", "text": text,
                    "hist": [a for a, _ in items], "outs": [o for _, o in items],
                    "turn": r["turn"], "raw": None,
                    "traj": r["traj"], "instance": r["instance"], "repo": r["repo"],
                    "resolved": r.get("resolved"), "n_turns": r.get("n_turns"),
                })
    keys = [e["key"] for e in ex]
    if split == "row":
        parts = common.row_level_split(len(ex), seed=salt)
    elif split.startswith("leak_"):
        from leak_split import leak_parts
        parts = leak_parts(ex, split[len("leak_"):], seed=salt)
    else:
        parts = common.three_way_split(keys, seed=salt)
        common.assert_disjoint(keys, parts)
    for e, p in zip(ex, parts):
        e["part"] = p
    return ex


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def b_majority(fit, test, seed):
    top = collections.Counter(e["label"] for e in fit).most_common(1)[0][0]
    return [top] * len(test)


def b_prior(fit, test, seed):
    rng = random.Random(seed)
    c = collections.Counter(e["label"] for e in fit)
    labels, weights = zip(*sorted(c.items()))
    return rng.choices(labels, weights=weights, k=len(test))


def b_markov(fit, test, seed):
    table = collections.defaultdict(collections.Counter)
    for e in fit:
        table[e["hist"][-1] if e["hist"] else "<none>"][e["label"]] += 1
    fallback = collections.Counter(e["label"] for e in fit).most_common(1)[0][0]
    out = []
    for e in test:
        c = table.get(e["hist"][-1] if e["hist"] else "<none>")
        out.append(c.most_common(1)[0][0] if c else fallback)
    return out


def _tfidf_lr(fit, test, field, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                          max_features=200_000, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform([e[field] for e in fit])
    clf = LogisticRegression(max_iter=1000, C=4.0, random_state=seed)
    clf.fit(X, [e["label"] for e in fit])
    return list(clf.predict(vec.transform([e[field] for e in test])))


def b_tfidf_request(fit, test, seed):
    return _tfidf_lr(fit, test, "request", seed)


def b_tfidf_full(fit, test, seed):
    return _tfidf_lr(fit, test, "text", seed)


HIST_NAMES = [a for a in ACTIONS]
OUT_TAGS = ["pass", "fail", "mixed", "none", "hit", "ok", ""]


def history_features(e):
    """Corpus-independent features of the action history."""
    h, o = e["hist"], e["outs"]
    f = [float(e["turn"]), float(len(h))]
    last = h[-1] if h else ""
    prev = h[-2] if len(h) > 1 else ""
    f += [1.0 if last == a else 0.0 for a in HIST_NAMES]
    f += [1.0 if prev == a else 0.0 for a in HIST_NAMES]
    cnt = collections.Counter(h)
    f += [float(cnt.get(a, 0)) for a in HIST_NAMES]
    lo = o[-1] if o else ""
    f += [1.0 if lo == t else 0.0 for t in OUT_TAGS]
    return f


def b_gbm(fit, test, seed):
    import xgboost as xgb
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60_000, sublinear_tf=True,
                          dtype=np.float32)
    svd = TruncatedSVD(n_components=128, random_state=seed)
    Xf_t = svd.fit_transform(vec.fit_transform([e["text"] for e in fit]))
    Xt_t = svd.transform(vec.transform([e["text"] for e in test]))

    def dense(rows):
        H = np.asarray([history_features(e) for e in rows], dtype=np.float32)
        if rows and rows[0]["raw"] is not None:
            from agentstep.features import build_dense_features
            H = np.hstack([H, build_dense_features([e["raw"] for e in rows])])
        return H

    Xf = np.hstack([dense(fit), Xf_t]).astype(np.float32)
    Xt = np.hstack([dense(test), Xt_t]).astype(np.float32)
    present = sorted({e["label"] for e in fit})
    enc = {c: i for i, c in enumerate(present)}
    clf = xgb.XGBClassifier(
        n_estimators=400, max_depth=7, learning_rate=0.12, subsample=0.85,
        colsample_bytree=0.75, reg_lambda=1.5, objective="multi:softprob",
        num_class=len(present), tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)
    clf.fit(Xf, np.array([enc[e["label"]] for e in fit]))
    return [present[i] for i in clf.predict_proba(Xt).argmax(1)]


BASELINES = [
    ("Majority class", b_majority, False),
    ("Class-prior sampling", b_prior, True),
    ("First-order Markov on last action", b_markov, False),
    ("TF-IDF on request text + logistic regression", b_tfidf_request, False),
    ("TF-IDF on full state + logistic regression", b_tfidf_full, False),
    ("History features + text SVD + gradient boosting", b_gbm, True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["sim", "real"], default="sim")
    ap.add_argument("--split", default="group")
    ap.add_argument("--real_path", default=os.path.join(common.WORK, "real", "snapshots.jsonl"))
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--only", default="", help="comma list of baseline indices to run")
    ap.add_argument("--label", default="", help="name used in output files (default: corpus)")
    ap.add_argument("--salt", type=int, default=common.SEED, help="seed of the split hash (R1.7)")
    args = ap.parse_args()
    split_tag = args.split if args.salt == common.SEED else "%s_salt%d" % (args.split, args.salt)
    seeds = [int(s) for s in args.seeds.split(",")]

    ex = load_examples(args.corpus, args.split, args.real_path, args.salt)
    fit = [e for e in ex if e["part"] == "fit"]
    test = [e for e in ex if e["part"] == "test"]
    y = [e["label"] for e in test]
    clusters = [e["cluster"] for e in test]
    print("%s/%s: fit %d, test %d (val %d unused by baselines)"
          % (args.corpus, args.split, len(fit), len(test), sum(e["part"] == "val" for e in ex)), flush=True)

    out = {"corpus": args.corpus, "split": args.split, "salt": args.salt, "rows": {"fit": len(fit), "test": len(test)},
           "fit_clusters": len({e["cluster"] for e in fit}), "test_clusters": len(set(clusters)),
           "baselines": []}
    pred_dir = os.path.join(common.WORK, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    only = {int(i) for i in args.only.split(",") if i}
    for k, (name, fn, stochastic) in enumerate(BASELINES):
        if only and k not in only:
            continue
        runs = []
        for s in (seeds if stochastic else seeds[:1]):
            t0 = time.time()
            pred = fn(fit, test, s)
            dt = time.time() - t0
            sc = common.evaluate(y, pred)
            ci = common.cluster_bootstrap(y, pred, clusters, n_boot=1000)
            runs.append({"seed": s, "accuracy": sc["accuracy"], "macro_f1": sc["macro_f1"],
                         "f1": sc["f1"], "seconds": dt, **ci})
            np.save(os.path.join(pred_dir, "%s_%s_b%d_s%d.npy" % (args.label or args.corpus, split_tag, k, s)),
                    np.asarray(pred, dtype=np.int16))
            print("  %-50s seed %d  acc %.4f  macroF1 %.4f  (%.0f s)"
                  % (name, s, sc["accuracy"], sc["macro_f1"], dt), flush=True)
        acc = [r["accuracy"] for r in runs]
        f1 = [r["macro_f1"] for r in runs]
        out["baselines"].append({
            "name": name, "index": k, "runs": runs,
            "accuracy_mean": float(np.mean(acc)), "accuracy_std": float(np.std(acc)),
            "macro_f1_mean": float(np.mean(f1)), "macro_f1_std": float(np.std(f1)),
        })
    with io.open(os.path.join(pred_dir, "%s_%s_test_ids.json" % (args.label or args.corpus, split_tag)), "w",
                 encoding="utf-8") as f:
        json.dump({"ids": [e["id"] for e in test], "labels": y, "clusters": clusters}, f)
    tag = "baselines_%s_%s" % (args.label or args.corpus, split_tag)
    if only:
        tag += "_only" + "_".join(str(i) for i in sorted(only))
    common.save_json(tag, out)


if __name__ == "__main__":
    main()

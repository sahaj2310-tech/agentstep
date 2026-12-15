"""Analyses added for the resubmission.

    risk_coverage, topk     precision at each coverage level and top-k accuracy (R1.5)
    replay, gate            offline trace replay of pre-warming and risky-action gating (R1.5, R2.3)
    class support           per-class support, F1 with cluster bootstrap intervals,
                            macro-F1 over well-supported classes (R1.11, R2.4)
    resolved split          scores on resolved and unresolved runs; minimum run length (R1.10)
    leak on shared test     every leakage condition scored on one fixed test set (R1.1)
    nearest neighbours      sibling share and accuracy by similarity to the fitting data (R1.12)
    salts                   repository split under further hash salts (R1.7)
    learning curves, sweep, ablation, frozen embeddings (R1.4, R1.8)

Sections whose inputs do not exist yet are skipped, so the script can run at any time.

    python experiments/revision_analysis.py
"""
from __future__ import annotations

import collections
import glob
import io
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from common import A2I, ACTIONS  # noqa: E402

RUNS = os.path.join(common.WORK, "runs")
PREDS = os.path.join(common.WORK, "preds")
PREWARM = {"read_file", "grep_search", "list_directory", "glob_pattern", "run_tests", "lint_or_typecheck"}
RISKY = {"edit_file", "write_file", "apply_patch", "run_bash"}
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
MIN_SUPPORT = 30


# --------------------------------------------------------------------------- #
# Pure functions
# --------------------------------------------------------------------------- #
def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = z / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def risk_coverage(probs: np.ndarray, y: np.ndarray, n_points: int = 100) -> Dict:
    """Precision among the most confident predictions at each coverage level.

    Predictions are ranked by confidence; coverage c keeps the top c share. AURC is
    the mean selective risk over all coverage levels (0 for a perfect ranking of a
    perfect model).
    """
    y = np.asarray(y)
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum = np.cumsum(correct[order]) / np.arange(1, len(y) + 1)
    cover = np.linspace(1.0 / n_points, 1.0, n_points)
    idx = np.clip(np.ceil(cover * len(y)).astype(int) - 1, 0, len(y) - 1)
    return {"coverage": cover.tolist(), "precision": cum[idx].tolist(),
            "threshold": conf[order][idx].tolist(), "aurc": float(np.mean(1.0 - cum))}


def topk_accuracy(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    top = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([yy in row for yy, row in zip(np.asarray(y), top)]))


def replay(probs: np.ndarray, y: np.ndarray, actions: set, tau: float) -> Dict:
    """Pre-execute the forecast action when it is in ``actions`` and confidence >= tau."""
    y = np.asarray(y)
    pred = probs.argmax(1)
    allowed = np.array([ACTIONS[p] in actions for p in pred])
    trig = allowed & (probs.max(1) >= tau)
    hits = int((trig & (pred == y)).sum())
    n, t = len(y), int(trig.sum())
    return {"tau": tau, "triggered": t, "hits": hits, "wasted": t - hits,
            "triggered_per_100": 100.0 * t / n, "hits_per_100": 100.0 * hits / n,
            "wasted_per_100": 100.0 * (t - hits) / n,
            "hit_rate": hits / t if t else 0.0}


def gate(probs: np.ndarray, y: np.ndarray, risky: set, tau: float) -> Dict:
    """Flag a turn for review when the forecast probability of a risky action is >= tau."""
    y = np.asarray(y)
    idx = [A2I[a] for a in sorted(risky)]
    flag = probs[:, idx].sum(1) >= tau
    is_risky = np.isin(y, idx)
    tp = int((flag & is_risky).sum())
    return {"tau": tau, "flag_rate": float(flag.mean()),
            "recall": tp / int(is_risky.sum()) if is_risky.any() else 0.0,
            "precision": tp / int(flag.sum()) if flag.any() else 0.0}


def per_class_bootstrap(y, pred, clusters, n_boot=1000, seed=common.SEED, k=len(ACTIONS)):
    """Per-class F1 with 95% cluster bootstrap intervals."""
    y, pred = np.asarray(y), np.asarray(pred)
    ids = {}
    cl = np.array([ids.setdefault(c, len(ids)) for c in clusters])
    per = np.zeros((len(ids), k, k), dtype=np.int64)
    np.add.at(per, (cl, y, pred), 1)
    rng = np.random.default_rng(seed)
    f1s = np.array([common.scores_from_confusion(per[rng.integers(0, len(ids), len(ids))].sum(0))["f1"]
                    for _ in range(n_boot)])
    lo, hi = np.percentile(f1s, 2.5, axis=0), np.percentile(f1s, 97.5, axis=0)
    sc = common.evaluate(y, pred)
    return [{"action": a, "support": sc["support"][i], "f1": sc["f1"][i],
             "precision": sc["precision"][i], "recall": sc["recall"][i],
             "f1_ci": [float(lo[i]), float(hi[i])]} for i, a in enumerate(ACTIONS)]


def macro_f1_supported(y, pred, min_support=MIN_SUPPORT) -> float:
    sc = common.evaluate(y, pred)
    keep = [i for i, s in enumerate(sc["support"]) if s >= min_support]
    return float(np.mean([sc["f1"][i] for i in keep]))


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def paired(y, a, b, clusters) -> Dict:
    """Paired cluster bootstrap of a minus b, with the point differences."""
    out = common.paired_bootstrap_delta(y, a, b, clusters)
    sa, sb = common.evaluate(y, a), common.evaluate(y, b)
    out["macro_f1_delta"] = sa["macro_f1"] - sb["macro_f1"]
    out["accuracy_delta"] = sa["accuracy"] - sb["accuracy"]
    return out


def paired_seeds(y, a_seeds, b_seeds, clusters) -> Dict:
    """Paired cluster bootstrap of a minus b, each side the mean over its training seeds."""
    out = common.paired_bootstrap_delta(y, list(a_seeds), list(b_seeds), clusters)

    def mean(preds, key):
        return float(np.mean([common.evaluate(y, p)[key] for p in preds]))

    out["macro_f1_delta"] = mean(a_seeds, "macro_f1") - mean(b_seeds, "macro_f1")
    out["accuracy_delta"] = mean(a_seeds, "accuracy") - mean(b_seeds, "accuracy")
    return out


def load_run(tag: str):
    d = os.path.join(RUNS, tag)
    if not os.path.exists(os.path.join(d, "summary.json")):
        return None
    s = json.load(io.open(os.path.join(d, "summary.json"), encoding="utf-8"))
    ids = json.load(io.open(os.path.join(d, "ids.json"), encoding="utf-8"))
    return {"summary": s, "ids": ids, "test_logits": np.load(os.path.join(d, "test_logits.npy")),
            "val_logits": np.load(os.path.join(d, "val_logits.npy"))}


def calibrated_probs(run):
    from analyze import fit_temperature
    t = fit_temperature(run["val_logits"], run["ids"]["val_labels"])
    return softmax(run["test_logits"], t), t


def real_meta(path=None):
    path = path or os.path.join(common.WORK, "real", "snapshots.jsonl")
    meta = {}
    for line in io.open(path, encoding="utf-8"):
        r = json.loads(line)
        meta[r["id"]] = {k: r[k] for k in ("repo", "instance", "traj", "resolved", "n_turns", "turn", "label")}
    return meta


def baseline_preds(label, split, key):
    """Predictions and ids of one baseline (index for baselines.py, name for seq_baselines.py)."""
    if isinstance(key, int):
        p = os.path.join(PREDS, "%s_%s_b%d_s42.npy" % (label, split, key))
        ids = os.path.join(PREDS, "%s_%s_test_ids.json" % (label, split))
    else:
        p = os.path.join(PREDS, "%s_%s_%s_s42.npy" % (label, split, key))
        ids = os.path.join(PREDS, "%s_%s_seq_test_ids.json" % (label, split))
    if not (os.path.exists(p) and os.path.exists(ids)):
        return None
    j = json.load(io.open(ids, encoding="utf-8"))
    return dict(zip(j["ids"], np.load(p).astype(int)))


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def section_operating(res, tag, cluster_fn):
    run = load_run(tag)
    if run is None:
        return
    y = np.asarray(run["ids"]["test_labels"])
    raw = softmax(run["test_logits"])
    cal, t = calibrated_probs(run)
    pred = raw.argmax(1)
    clusters = [cluster_fn(i, c) for i, c in zip(run["ids"]["test"], run["ids"]["test_clusters"])]
    res["operating"][tag] = {
        "temperature": t,
        "risk_coverage_raw": risk_coverage(raw, y), "risk_coverage_cal": risk_coverage(cal, y),
        "topk": {k: topk_accuracy(cal, y, k) for k in (1, 2, 3)},
        "ece_raw": common.ece(raw, y), "ece_cal": common.ece(cal, y),
        "prewarm": [replay(cal, y, PREWARM, tau) for tau in TAUS],
        "gate": [gate(cal, y, RISKY, tau) for tau in TAUS],
        "per_class": per_class_bootstrap(y, pred, clusters),
        "macro_f1": common.evaluate(y, pred)["macro_f1"],
        "macro_f1_supported": macro_f1_supported(y, pred),
        "classes_supported": int(sum(s >= MIN_SUPPORT for s in common.evaluate(y, pred)["support"])),
    }


def section_resolved(res, meta):
    run = load_run("real_large_repo_long_s42") or load_run("real_base_repo_long_s42")
    lengths = [m["n_turns"] for m in meta.values()]
    res["real_runs"] = {"min_turns": int(min(lengths)), "runs_lt_12": int(sum(
        1 for t in {m["traj"]: m["n_turns"] for m in meta.values()}.values() if t < 12))}
    if run is None:
        return
    y = np.asarray(run["ids"]["test_labels"])
    pred = run["test_logits"].argmax(1)
    flag = np.array([meta[i]["resolved"] for i in run["ids"]["test"]])
    out = {"tag": run["summary"]["tag"]}
    for name, sel in (("resolved", flag), ("unresolved", ~flag)):
        sc = common.evaluate(y[sel], pred[sel])
        out[name] = {"n": int(sel.sum()), "runs": len({meta[i]["traj"] for i, s in zip(run["ids"]["test"], sel) if s}),
                     "accuracy": sc["accuracy"], "macro_f1": sc["macro_f1"]}
    gbm = baseline_preds("real", "repo", 5)
    if gbm:
        gp = np.array([gbm[i] for i in run["ids"]["test"]])
        for name, sel in (("resolved", flag), ("unresolved", ~flag)):
            sc = common.evaluate(y[sel], gp[sel])
            out[name]["gbm_accuracy"], out[name]["gbm_macro_f1"] = sc["accuracy"], sc["macro_f1"]
    res["resolved_split"] = out


def section_leak(res, meta, label="real", prefix="real", key="leak_shared_test"):
    """Every leakage condition on the same test set T (R1.1), for one corpus."""
    out = {"encoder": {}, "baselines": {}}
    t_ids = None
    tj = os.path.join(PREDS, "%s_leak_clean_test_ids.json" % label)
    if os.path.exists(tj):
        t_ids = json.load(io.open(tj, encoding="utf-8"))["ids"]
    for seed in (42, 43, 44):
        for cond in ("clean", "issue", "run", "row"):
            tag = ("%s_base_repo_long_s%d" % (prefix, seed) if cond == "clean"
                   else "%s_base_leak_%s_s%d" % (prefix, cond, seed))
            run = load_run(tag)
            if run is None:
                continue
            idx = {i: k for k, i in enumerate(run["ids"]["test"])}
            ids = t_ids or run["ids"]["test"]
            if any(i not in idx for i in ids):
                continue
            sel = [idx[i] for i in ids]
            y = np.asarray(run["ids"]["test_labels"])[sel]
            pred = run["test_logits"][sel].argmax(1)
            sc = common.evaluate(y, pred)
            out["encoder"].setdefault(cond, []).append(
                {"seed": seed, "accuracy": sc["accuracy"], "macro_f1": sc["macro_f1"], "pred": pred.tolist()})
    if t_ids:
        y = np.array([A2I[meta[i]["label"]] for i in t_ids])
        clusters = [meta[i]["repo"] for i in t_ids]
        out["n_test"], out["test_repos"] = len(t_ids), len(set(clusters))
        out["test_issues"] = len({meta[i]["instance"] for i in t_ids})
        out["test_runs"] = len({meta[i]["traj"] for i in t_ids})
        for cond in ("clean", "issue", "run", "row"):
            for bkey, name in ((5, "gbm"), (4, "tfidf_full"), (2, "markov"), ("knn_tfidf", "knn"), ("gru", "gru")):
                bp = baseline_preds(label, "leak_" + cond, bkey)
                if bp is None:
                    continue
                pred = np.array([bp[i] for i in t_ids])
                sc = common.evaluate(y, pred)
                out["baselines"].setdefault(name, {})[cond] = {"accuracy": sc["accuracy"],
                                                               "macro_f1": sc["macro_f1"],
                                                               "pred": pred.tolist()}
        # paired cluster bootstrap of each leak condition against clean: encoder over its seeds, and the trees
        deltas = {}
        # the encoder side pairs each seed with the same seed trained clean (seeds both have)
        for model, table in [("encoder", {c: {r_["seed"]: r_["pred"] for r_ in v} for c, v in out["encoder"].items() if v})] + [
                (m, {c: {0: v["pred"]} for c, v in out["baselines"].get(m, {}).items()}) for m in ("gbm", "gru")]:
            if "clean" not in table:
                continue
            for cond in ("issue", "run", "row"):
                seeds = sorted(set(table.get(cond, {})) & set(table["clean"]))
                if seeds:
                    deltas.setdefault(model, {})[cond] = paired_seeds(
                        y, [table[cond][s_] for s_ in seeds], [table["clean"][s_] for s_ in seeds], clusters)
                    deltas[model][cond]["seeds"] = seeds
        out["deltas_vs_clean"] = deltas
        # does the leak change the ranking? encoder minus trees, per condition
        for m in ("gbm", "gru"):
            rank = {}
            for cond in ("clean", "issue", "run", "row"):
                e = out["encoder"].get(cond)
                g = out["baselines"].get(m, {}).get(cond)
                if e and g:
                    rank[cond] = paired_seeds(y, [r_["pred"] for r_ in e], [g["pred"]], clusters)
                    rank[cond]["encoder_f1_mean"] = float(np.mean([r_["macro_f1"] for r_ in e]))
                    rank[cond]["baseline_f1"] = g["macro_f1"]
            out["encoder_minus_" + m] = rank
    for d in list(out["encoder"].values()) + [v for m in out["baselines"].values() for v in m.values()]:
        for r_ in (d if isinstance(d, list) else [d]):
            r_.pop("pred", None)
    res[key] = out


_LABELS = {}


def _labels(ids):
    if not _LABELS:
        for line in io.open(os.path.join(common.WORK, "real", "snapshots.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            _LABELS[r["id"]] = r["label"]
    return [_LABELS[i] for i in ids]


def section_nn(res):
    """Nearest-neighbour similarity and sibling share under each leak condition (R1.12)."""
    out = {}
    tj = os.path.join(PREDS, "real_leak_clean_seq_test_ids.json")
    if not os.path.exists(tj):
        return
    t_ids = json.load(io.open(tj, encoding="utf-8"))["ids"]
    y = np.array([A2I[l] for l in _labels(t_ids)])
    sims_all = []
    for cond in ("clean", "issue", "run", "row"):
        sp = os.path.join(PREDS, "real_leak_%s_knn_topsim.npy" % cond)
        if os.path.exists(sp):
            sims_all.append(np.load(sp))
    if not sims_all:
        return
    edges = np.quantile(np.concatenate(sims_all), [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for cond in ("clean", "issue", "run", "row"):
        sp = os.path.join(PREDS, "real_leak_%s_knn_topsim.npy" % cond)
        if not os.path.exists(sp):
            continue
        sim = np.load(sp)
        sib = np.load(os.path.join(PREDS, "real_leak_%s_knn_sibling.npy" % cond))
        entry = {"sibling_share": float(sib.mean()), "sim_mean": float(sim.mean()), "bins": []}
        preds = {name: baseline_preds("real", "leak_" + cond, key)
                 for name, key in (("gbm", 5), ("knn", "knn_tfidf"))}
        run = load_run("real_base_repo_long_s42" if cond == "clean" else "real_base_leak_%s_s42" % cond)
        if run is not None:
            idx = {i: k for k, i in enumerate(run["ids"]["test"])}
            preds["encoder"] = {i: int(run["test_logits"][idx[i]].argmax()) for i in t_ids if i in idx}
        bins = np.clip(np.searchsorted(edges, sim, side="right") - 1, 0, 4)
        for b in range(5):
            sel = bins == b
            row = {"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(sel.sum())}
            for name, p in preds.items():
                if p and all(i in p for i in t_ids):
                    pr = np.array([p[i] for i in t_ids])
                    row[name + "_acc"] = float((pr[sel] == y[sel]).mean()) if sel.any() else None
            entry["bins"].append(row)
        out[cond] = entry
    res["nn_analysis"] = out


def section_salts(res):
    out = []
    meta = real_meta()
    repos = sorted({m["repo"] for m in meta.values()})
    for salt in (42, 7, 11, 13, 17):
        tag = "real_base_repo_long_s42" if salt == 42 else "real_base_repo_long_salt%d" % salt
        run = load_run(tag)
        split = "repo" if salt == 42 else "repo_salt%d" % salt
        bj = os.path.join(common.RESULTS, "baselines_real_%s.json" % split)
        side = dict(zip(repos, common.three_way_split(repos, seed=salt)))
        row = {"salt": salt, "test_repos": sum(1 for r in repos if side[r] == "test"),
               "test_snapshots": sum(1 for m in meta.values() if side[m["repo"]] == "test")}
        if run is not None:
            row.update(encoder_accuracy=run["summary"]["test"]["accuracy"],
                       encoder_macro_f1=run["summary"]["test"]["macro_f1"],
                       test_rows=run["summary"]["rows"]["test"])
        if os.path.exists(bj):
            b = json.load(io.open(bj, encoding="utf-8"))
            g = [x for x in b["baselines"] if x["index"] == 5][0]
            row.update(gbm_accuracy=g["accuracy_mean"], gbm_macro_f1=g["macro_f1_mean"])
        sj = os.path.join(common.RESULTS, "seqbase_real_%s.json" % split)
        if os.path.exists(sj):
            q = json.load(io.open(sj, encoding="utf-8"))
            g = [x for x in q["baselines"] if x.get("key") == "gru"]
            if g:
                row.update(gru_accuracy=g[0]["accuracy_mean"], gru_macro_f1=g[0]["macro_f1_mean"])
        if len(row) > 3:
            out.append(row)
    res["salts"] = out


def section_summaries(res):
    """Learning curves, sweep, ablation, frozen embeddings, all from run summaries."""
    curves, table = {}, {}
    for p in sorted(glob.glob(os.path.join(RUNS, "*", "summary.json"))) + \
            sorted(glob.glob(os.path.join(common.RESULTS, "runs", "*", "summary.json"))):
        s = json.load(io.open(p, encoding="utf-8"))
        tag = s["tag"]
        if tag.startswith("smoke") or tag in table:
            continue
        table[tag] = {"test": s["test"], "best": s["best"], "peak_gpu_gib": s.get("peak_gpu_gib"),
                      "params": s.get("params"), "stopped_early": s.get("stopped_early"),
                      "args": {k: s["args"].get(k) for k in ("lr", "epochs", "split", "salt",
                                                               "freeze_emb", "drop_field", "prune")}}
        curves[tag] = s.get("val_curve") or [{"epoch_frac": h["epoch"], "val_macro_f1": h["val_macro_f1"],
                                              "val_accuracy": h["val_accuracy"]} for h in s["history"]]
    res["learning_curves"] = curves
    res["run_table"] = table


def section_leak_protocol(res):
    """Sizes of the shared test set T and of the leak pools, for the methods text."""
    from leak_split import leak_parts
    path = os.path.join(common.WORK, "real", "snapshots.jsonl")
    rows = [json.loads(l) for l in io.open(path, encoding="utf-8")]
    out = {}
    for cond in ("clean", "issue", "run", "row"):
        parts = leak_parts(rows, cond)
        test = [r for r, p in zip(rows, parts) if p == "test"]
        out[cond] = {"fit": parts.count("fit"), "val": parts.count("val"), "test": len(test),
                     "test_runs": len({r["traj"] for r in test}),
                     "test_issues": len({r["instance"] for r in test}),
                     "test_repos": len({r["repo"] for r in test})}
    # the pool is the set of fit rows that come from test-side repositories
    side = common.three_way_split([r["repo"] for r in rows])
    for cond in ("issue", "run", "row"):
        parts = leak_parts(rows, cond)
        out[cond]["pool"] = sum(1 for p, sd in zip(parts, side) if p == "fit" and sd == "test")
    res["leak_protocol"] = out


def section_llm(res):
    """LLM forecaster against the large encoder on the same stratified sample (paired)."""
    out = {}
    for name, tag, cluster in (("real", "real_large_repo_long_s42", "repo"),
                               ("sim", "sim_large_long_s42", "session")):
        try:
            llm = common.load_json("llm_" + name)
        except FileNotFoundError:
            continue
        run = load_run(tag)
        row = {"n": llm["n"], "settings": {k: {m: v[m] for m in v if m != "probs"}
                                           for k, v in llm["settings"].items()}}
        if run is not None:
            idx = {i: k for k, i in enumerate(run["ids"]["test"])}
            sel = [idx[i] for i in llm["ids"]]
            y = np.asarray(llm["labels"])
            assert (np.asarray(run["ids"]["test_labels"])[sel] == y).all(), "labels of the LLM sample differ"
            enc = run["test_logits"][sel].argmax(1)
            sc = common.evaluate(y, enc)
            row["encoder"] = {"accuracy": sc["accuracy"], "macro_f1": sc["macro_f1"]}
            if cluster == "repo":
                meta = real_meta()
                units = [meta[i]["repo"] for i in llm["ids"]]
            else:
                units = [common.session_of(i) for i in llm["ids"]]
            for k, v in llm["settings"].items():
                pred = np.asarray(v["probs"]).argmax(1)
                row["settings"][k]["encoder_minus_llm"] = paired(y, enc, pred, units)
        out[name] = row
    res["llm"] = out


def section_swe_split(res):
    """Sizes of the repository-disjoint split of the SWE-agent corpus."""
    path = os.path.join(common.WORK, "swe", "snapshots.jsonl")
    if not os.path.exists(path):
        return
    rows = [json.loads(l) for l in io.open(path, encoding="utf-8")]
    side = common.three_way_split([r["repo"] for r in rows])
    out = {}
    for part in ("fit", "val", "test"):
        rs = [r for r, p in zip(rows, side) if p == part]
        out[part] = {"rows": len(rs), "repos": len({r["repo"] for r in rs}),
                     "issues": len({r["instance"] for r in rs}), "runs": len({r["traj"] for r in rs})}
    import re
    hangul = re.compile("[\uac00-\ud7a3]")
    out["hangul_share"] = float(np.mean([bool(hangul.search(r["text"])) for r in rows]))
    res["swe_split"] = out


def section_gains(res, meta):
    """Paired bootstrap of the large encoder (seed 42) against the strongest baselines on each test side."""
    out = {}
    for name, tag, label, split, unit in (("real", "real_large_repo_long_s42", "real", "repo", "repo"),
                                          ("sim", "sim_large_long_s42", "sim", "group", "session"),
                                          ("swe", "swe_base_repo_long_s42", "swe", "repo", "repo")):
        run = load_run(tag)
        if run is None:
            continue
        ids = run["ids"]["test"]
        y = np.asarray(run["ids"]["test_labels"])
        enc = run["test_logits"].argmax(1)
        if unit == "repo":
            m = meta if name == "real" else real_meta(os.path.join(common.WORK, "swe", "snapshots.jsonl"))
            units = [m[i]["repo"] for i in ids]
        else:
            units = [common.session_of(i) for i in ids]
        row = {}
        for bname, key in (("gbm", 5), ("gru", "gru"), ("tfidf_full", 4)):
            bp = baseline_preds(label, split, key)
            if bp is None or any(i not in bp for i in ids):
                continue
            row[bname] = paired(y, enc, np.array([bp[i] for i in ids]), units)
        out[name] = row
    res["gains"] = out


def main():
    res = {"operating": {}}
    section_summaries(res)
    section_leak_protocol(res)
    meta = real_meta()
    real_cluster = lambda i, c: meta[i]["repo"]  # noqa: E731
    sim_cluster = lambda i, c: c                 # noqa: E731
    for tag in ("real_large_repo_long_s42", "real_base_repo_long_s42"):
        section_operating(res, tag, real_cluster)
    for tag in ("sim_large_long_s42", "sim_base_long_s42"):
        section_operating(res, tag, sim_cluster)
    section_resolved(res, meta)
    section_gains(res, meta)
    section_leak(res, meta)
    swe_path = os.path.join(common.WORK, "swe", "snapshots.jsonl")
    if os.path.exists(swe_path):
        section_leak(res, real_meta(swe_path), "swe", "swe", "leak_shared_test_swe")
    section_nn(res)
    section_salts(res)
    section_llm(res)
    section_swe_split(res)
    common.save_json("revision_analysis", res)
    print("sections:", {k: (len(v) if hasattr(v, "__len__") else v) for k, v in res.items()})


if __name__ == "__main__":
    main()

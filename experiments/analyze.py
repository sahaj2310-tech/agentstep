"""Turn saved predictions into every number, table and figure input of the paper.

Reads the baseline result files in experiments/results/ and the encoder runs in
$AGENTSTEP_WORK/runs/, and writes experiments/results/paper_numbers.json.
Missing runs are reported and skipped, so the script can be rerun as runs finish.

    python experiments/analyze.py
"""
from __future__ import annotations

import collections
import glob
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common  # noqa: E402
from common import ACTIONS, A2I, GROUPS, ACTION_GROUP  # noqa: E402

RUNS = os.path.join(common.WORK, "runs")
PREDS = os.path.join(common.WORK, "preds")
GNAMES = list(GROUPS)


# Runs of the revision: the long recipe, selected on validation twice per epoch.
SIM_LARGE = ["sim_large_long_s%d" % s for s in (42, 43, 44)]
SIM_BASE = ["sim_base_long_s%d" % s for s in (42, 43, 44)]
REAL_LARGE = ["real_large_repo_long_s%d" % s for s in (42, 43, 44)]
REAL_BASE = ["real_base_repo_long_s%d" % s for s in (42, 43, 44)]
SWE_BASE = ["swe_base_repo_long_s%d" % s for s in (42, 43, 44)]


def summary(tag):
    """summary.json of a run, from the work folder or from the copy shipped in results/runs."""
    for d in (os.path.join(RUNS, tag), os.path.join(common.RESULTS, "runs", tag)):
        p = os.path.join(d, "summary.json")
        if os.path.exists(p):
            with io.open(p, encoding="utf-8") as f:
                return json.load(f)
    return None


def archived(*keys):
    """A value measured for the first submission from logits that are no longer kept."""
    try:
        v = common.load_json("paper_numbers_submission1")
    except FileNotFoundError:
        return None
    for k in keys:
        if not isinstance(v, dict) or k not in v:
            return None
        v = v[k]
    return v


def run(tag):
    d = os.path.join(RUNS, tag)
    if not os.path.exists(os.path.join(d, "summary.json")):
        return None
    with io.open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
        s = json.load(f)
    with io.open(os.path.join(d, "ids.json"), encoding="utf-8") as f:
        ids = json.load(f)
    out = {"summary": s, "ids": ids, "dir": d,
           "test_logits": np.load(os.path.join(d, "test_logits.npy")),
           "val_logits": np.load(os.path.join(d, "val_logits.npy"))}
    for sch in ("v1", "v2", "v3", "v4"):
        p = os.path.join(d, "test_logits_%s.npy" % sch)
        if os.path.exists(p):
            out["test_logits_" + sch] = np.load(p)
    return out


def softmax(z, t=1.0):
    z = z / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits, y):
    """Temperature that minimizes validation negative log-likelihood (grid then refine)."""
    y = np.asarray(y)

    def nll(t):
        p = softmax(logits, t)
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()

    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 200))
    t0 = grid[int(np.argmin([nll(t) for t in grid]))]
    fine = np.linspace(t0 * 0.9, t0 * 1.1, 101)
    return float(fine[int(np.argmin([nll(t) for t in fine]))])


def reliability(probs, y, n_bins=10):
    conf = probs.max(1)
    pred = probs.argmax(1)
    corr = (pred == np.asarray(y))
    bins = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.sum():
            out.append({"lo": float(lo), "hi": float(hi), "n": int(sel.sum()),
                        "accuracy": float(corr[sel].mean()), "confidence": float(conf[sel].mean())})
    return out


def error_structure(y, pred):
    """Within-group and cross-group shares of all errors, and group-level scores."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    err = y != pred
    gy = np.array(common.to_groups(y))
    gp = np.array(common.to_groups(pred))
    within = collections.Counter()
    cross = collections.Counter()
    for t, p in zip(y[err], pred[err]):
        gt, gq = ACTION_GROUP[ACTIONS[t]], ACTION_GROUP[ACTIONS[p]]
        if gt == gq:
            within[gt] += 1
        else:
            cross[(gt, gq)] += 1
    pairs = collections.Counter((ACTIONS[t], ACTIONS[p]) for t, p in zip(y[err], pred[err]))
    flat = common.evaluate(y, pred)
    grp = common.evaluate(gy, gp, k=len(GNAMES))
    n_err = int(err.sum())
    return {
        "errors": n_err, "error_rate": n_err / len(y),
        "within": {g: within.get(g, 0) for g in GNAMES},
        "within_total": int(sum(within.values())),
        "cross_total": int(sum(cross.values())),
        "within_share": sum(within.values()) / n_err if n_err else 0.0,
        "cross_pairs": [[a, b, c] for (a, b), c in cross.most_common(10)],
        "top_pairs": [[a, b, c] for (a, b), c in pairs.most_common(12)],
        "flat": {"accuracy": flat["accuracy"], "macro_f1": flat["macro_f1"], "classes": int(sum(
            1 for s, q in zip(flat["support"], np.bincount(pred, minlength=len(ACTIONS))) if s or q))},
        "grouped": {"accuracy": grp["accuracy"], "macro_f1": grp["macro_f1"], "classes": len(GNAMES)},
        "group_f1": dict(zip(GNAMES, grp["f1"])),
    }


def data_driven_groups(val_y, val_pred, k=4, present=None):
    """Agglomerative grouping of actions from the symmetric validation confusion.

    Two actions are close when the model confuses them often relative to their
    frequency. Average linkage on the distance 1 - similarity.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    m = common.confusion(val_y, val_pred).astype(float)
    idx = [i for i in range(len(ACTIONS)) if (present is None or i in present) and m[i].sum() > 0]
    sub = m[np.ix_(idx, idx)]
    rows = sub.sum(1, keepdims=True)
    rate = sub / np.clip(rows, 1, None)
    sim = (rate + rate.T) / 2
    np.fill_diagonal(sim, 0)
    dist = 1 - sim / max(sim.max(), 1e-9)
    np.fill_diagonal(dist, 0)
    z = linkage(squareform(dist, checks=False), method="average")
    lab = fcluster(z, t=k, criterion="maxclust")
    groups = collections.defaultdict(list)
    for i, l in zip(idx, lab):
        groups[int(l)].append(ACTIONS[i])
    return sorted(groups.values(), key=lambda g: -len(g))


def rand_agreement(groups_a, groups_b, actions):
    """Share of action pairs on which two groupings agree (same group or not)."""
    ga = {a: i for i, g in enumerate(groups_a) for a in g}
    gb = {a: i for i, g in enumerate(groups_b) for a in g}
    acts = [a for a in actions if a in ga and a in gb]
    agree = tot = 0
    for i in range(len(acts)):
        for j in range(i + 1, len(acts)):
            tot += 1
            agree += int((ga[acts[i]] == ga[acts[j]]) == (gb[acts[i]] == gb[acts[j]]))
    return agree / tot if tot else 0.0


def last_actions(ids, corpus):
    """Previous action of each snapshot, or None at the start of a session or run."""
    out = {}
    if corpus == "sim":
        rows, _ = common.load_sim()
        for r in rows:
            acts = [h.get("name") for h in (r.get("history") or []) if h.get("role") == "assistant_action"]
            out[r["id"]] = acts[-1] if acts else None
    else:
        import re
        path = os.path.join(common.WORK, "real", "snapshots.jsonl")
        with io.open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                m = re.search(r"\[HIST\]([^\n\[]*)", r["text"])
                acts = re.findall(r"([a-z_]+)\(", m.group(1)) if m else []
                out[r["id"]] = acts[-1] if acts else None
    return [out.get(i) for i in ids]


def transition_errors(ids, y, pred, corpus):
    """Accuracy on steps that stay in the phase of the previous action and on steps that switch phase."""
    prev = last_actions(ids, corpus)
    y, pred = np.asarray(y), np.asarray(pred)
    gt = np.array([ACTION_GROUP[ACTIONS[t]] for t in y])
    gp = np.array([ACTION_GROUP[ACTIONS[p]] for p in pred])
    gprev = np.array([ACTION_GROUP.get(a, "start") if a else "start" for a in prev])
    known = gprev != "start"
    stay = known & (gt == gprev)
    switch = known & (gt != gprev)
    res: dict = {"known": int(known.sum()), "stay_share": float(stay.sum() / max(1, known.sum()))}
    for name, sel in (("stay", stay), ("switch", switch)):
        res[name] = {"n": int(sel.sum()),
                     "accuracy": float((pred[sel] == y[sel]).mean()) if sel.any() else None,
                     "phase_accuracy": float((gp[sel] == gt[sel]).mean()) if sel.any() else None,
                     # how often the forecast keeps the phase of the previous action
                     "predicts_previous_phase": float((gp[sel] == gprev[sel]).mean()) if sel.any() else None}
    return res


def group_scores_with(groups, y, pred):
    m = {a: i for i, g in enumerate(groups) for a in g}
    gy = [m.get(ACTIONS[t], len(groups)) for t in y]
    gp = [m.get(ACTIONS[p], len(groups)) for p in pred]
    s = common.evaluate(gy, gp, k=len(groups) + 1)
    return {"accuracy": s["accuracy"], "macro_f1": s["macro_f1"]}


_REPO_OF = {}


def repo_of(snapshot_id):
    """Repository of a real snapshot (OpenHands or SWE-agent); the bootstrap unit of the
    repository-disjoint split."""
    if not _REPO_OF:
        for corpus in ("real", "swe"):
            path = os.path.join(common.WORK, corpus, "snapshots.jsonl")
            if not os.path.exists(path):
                continue
            with io.open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    _REPO_OF[r["id"]] = r["repo"]
    return _REPO_OF[snapshot_id]


def units(ids, corpus):
    return [repo_of(i) for i in ids] if corpus == "real" else [common.session_of(i) for i in ids]


def real_baseline_cis():
    """Repository-level bootstrap intervals for the real baselines, from their saved predictions."""
    p = os.path.join(PREDS, "real_repo_test_ids.json")
    if not os.path.exists(p):
        return None
    with io.open(p, encoding="utf-8") as f:
        t = json.load(f)
    y = t["labels"]
    cl = units(t["ids"], "real")
    out = {}
    for k in range(6):
        b = baseline_preds("real", "repo", k)
        if b is not None:
            out[k] = common.cluster_bootstrap(y, b, cl)
            out[k]["macro_f1"] = common.evaluate(y, b)["macro_f1"]
    return out


def seed_table(tags, corpus="sim"):
    rs = [run(t) for t in tags]
    rs = [r for r in rs if r is not None]
    if not rs:
        return None
    accs, f1s = [], []
    for r in rs:
        y = r["ids"]["test_labels"]
        p = r["test_logits"].argmax(1)
        s = common.evaluate(y, p)
        accs.append(s["accuracy"])
        f1s.append(s["macro_f1"])
    r0 = rs[0]
    y = r0["ids"]["test_labels"]
    p0 = r0["test_logits"].argmax(1)
    ci = common.cluster_bootstrap(y, p0, units(r0["ids"]["test"], corpus))
    return {"runs": [r["summary"]["tag"] for r in rs], "n_seeds": len(rs),
            "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)),
            "accuracies": accs, "macro_f1s": f1s, "seed42_ci": ci,
            "params": r0["summary"]["params"], "params_full": r0["summary"]["params_full"],
            "vocab": r0["summary"]["vocab"], "oov": r0["summary"]["oov"],
            "best_epochs": [r["summary"]["best"].get("epoch_frac", r["summary"]["best"]["epoch"]) for r in rs],
            "stopped_early": [r["summary"].get("stopped_early") for r in rs],
            "wall_minutes": [r["summary"]["wall_seconds"] / 60 for r in rs],
            "peak_gpu_gib": r0["summary"]["peak_gpu_gib"],
            "rows": r0["summary"]["rows"], "tokens_mean": r0["summary"]["tokens_mean"],
            "tokens_max": r0["summary"]["tokens_max"], "truncated_share": r0["summary"]["truncated_share"]}


def baseline_preds(corpus, split, index, seed=42):
    p = os.path.join(PREDS, "%s_%s_b%d_s%d.npy" % (corpus, split, index, seed))
    return np.load(p) if os.path.exists(p) else None


RARE_REAL = ("apply_patch", "lint_or_typecheck")   # each under 0.1% of the real turns


def macro_f1_without(y, p, drop):
    """Macro-F1 over the actions present in labels or predictions, leaving out the actions in drop."""
    s = common.evaluate(y, p)
    p = np.asarray(p)
    keep = [i for i in range(len(ACTIONS)) if ACTIONS[i] not in drop and (s["support"][i] > 0 or (p == i).any())]
    return float(np.mean([s["f1"][i] for i in keep]))


def real_split_robustness():
    """Leakage comparison on real splits with two measures that rare actions cannot move much.

    Accuracy, and macro-F1 without the actions that make up less than 0.1% of the
    real turns, whose handful of test snapshots can shift full macro-F1 by several
    points on their own.
    """
    out = {}
    for split in ("repo", "instance", "traj", "row"):
        p = os.path.join(PREDS, "real_%s_test_ids.json" % split)
        if not os.path.exists(p):
            continue
        with io.open(p, encoding="utf-8") as f:
            t = json.load(f)
        y = np.array(t["labels"])
        row: dict = {"test_rows": int(len(y)), "rare_rows": {a: int((y == A2I[a]).sum()) for a in RARE_REAL}}
        for k, name in ((2, "markov"), (4, "tfidf_full"), (5, "gbm")):
            vals = []
            for seed in (42, 43, 44):
                b = baseline_preds("real", split, k, seed)
                if b is not None:
                    vals.append((float((b == y).mean()), macro_f1_without(y, b, RARE_REAL),
                                 common.evaluate(y, b)["f1"][A2I["lint_or_typecheck"]]))
            if vals:
                row[name] = {"accuracy": float(np.mean([v[0] for v in vals])),
                             "macro_f1_frequent": float(np.mean([v[1] for v in vals])),
                             "lint_f1": float(np.mean([v[2] for v in vals])), "seeds": len(vals)}
        r = run("real_base_%s_s42" % split)
        if r is not None:
            y2 = np.array(r["ids"]["test_labels"])
            p2 = r["test_logits"].argmax(1)
            row["encoder_base"] = {"accuracy": float((p2 == y2).mean()),
                                   "macro_f1_frequent": macro_f1_without(y2, p2, RARE_REAL)}
        elif archived("real_split_robustness", split, "encoder_base"):
            row["encoder_base"] = dict(archived("real_split_robustness", split, "encoder_base"), source="submission1")
        out[split] = row
    return out


def vocab_transfer():
    """Out-of-vocabulary rates of each pruned vocabulary on each corpus's test text."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-large")
    special = set(tok.all_special_ids)

    def vocab_of(tag):
        p = os.path.join(RUNS, tag, "vocab_old_ids.json")
        if not os.path.exists(p):
            return None
        with io.open(p, encoding="utf-8") as f:
            return set(json.load(f))

    def test_texts(corpus):
        if corpus == "sim":
            from agentstep.serialize import serialize
            rows, _ = common.load_sim()
            parts = common.three_way_split([common.sim_group(r["id"]) for r in rows])
            return [serialize(r, "v1") for r, p in zip(rows, parts) if p == "test"]
        path = os.path.join(common.WORK, "real", "snapshots.jsonl")
        rows = [json.loads(line) for line in io.open(path, encoding="utf-8")]
        parts = common.three_way_split([r["repo"] for r in rows])
        return [r["text"] for r, p in zip(rows, parts) if p == "test"]

    def oov(vocab, texts, max_len):
        # serialization tags such as [TASK] or [PROMPT] differ between the two schemes, so
        # they are removed: the rates measure the content of the snapshots only
        import re
        texts = [re.sub(r"\[[A-Z_]+\]\s?", "", t) for t in texts]
        ids = tok(texts, truncation=True, max_length=max_len)["input_ids"]
        tot = sum(len(s) for s in ids)
        miss = sum(1 for s in ids for t in s if t not in vocab and t not in special)
        types = {t for s in ids for t in s}
        return {"token_oov": miss / tot, "type_oov": len(types - vocab - special) / len(types),
                "tokens": tot, "types": len(types)}

    vs = vocab_of(SIM_LARGE[0]) or vocab_of(SIM_BASE[0])
    vr = vocab_of(REAL_LARGE[0]) or vocab_of(REAL_BASE[0])
    if vs is None or vr is None:
        return archived("vocab")
    res = {"sim_vocab": len(vs) if vs else None, "real_vocab": len(vr) if vr else None}
    ts, tr = test_texts("sim"), test_texts("real")
    if vs:
        res["sim_on_sim"] = oov(vs, ts, 384)
        res["sim_on_real"] = oov(vs, tr, 512)
        res["cross_sim_to_real"] = res["sim_on_real"]["token_oov"]
    if vr:
        res["real_on_real"] = oov(vr, tr, 512)
        res["real_on_sim"] = oov(vr, ts, 384)
        # which simulated subwords does the real vocabulary miss? mostly Korean ones
        import re
        hangul = re.compile("[가-힣ㄱ-ㆎ]")
        clean = [re.sub(r"\[[A-Z_]+\]\s?", "", t) for t in ts]
        miss = [t for s in tok(clean, truncation=True, max_length=384)["input_ids"] for t in s
                if t not in vr and t not in special]
        res["real_on_sim_hangul_share"] = (sum(1 for t in miss if hangul.search(tok.convert_ids_to_tokens(t)))
                                           / max(1, len(miss)))
    if vs and vr:
        res["overlap_types"] = len(vs & vr)
    return res


def main():
    out: dict = {"missing": []}

    def need(name, val):
        if val is None:
            out["missing"].append(name)
        return val

    # ------------------------------------------------------------------ simulated
    sim: dict = {}
    try:
        sim["baselines"] = common.load_json("baselines_sim_group")
    except FileNotFoundError:
        need("baselines_sim_group", None)
    sim["large"] = need("sim_large", seed_table(SIM_LARGE))
    sim["base"] = need("sim_base", seed_table(SIM_BASE))

    L = run(SIM_LARGE[0])
    if L is not None:
        y = np.array(L["ids"]["test_labels"])
        logits = L["test_logits"]
        pred = logits.argmax(1)
        clusters = L["ids"]["test_clusters"]
        sim["per_class_f1"] = dict(zip(ACTIONS, common.evaluate(y, pred)["f1"]))
        sim["support"] = dict(zip(ACTIONS, common.evaluate(y, pred)["support"]))
        sim["errors"] = error_structure(y, pred)
        sim["transitions"] = transition_errors(L["ids"]["test"], y, pred, "sim")
        vy = np.array(L["ids"]["val_labels"])
        vpred = L["val_logits"].argmax(1)
        dd = data_driven_groups(vy, vpred, k=4)
        sem = [GROUPS[g] for g in GNAMES]
        sim["data_driven_groups"] = {"groups": dd, "agreement_with_semantic": rand_agreement(dd, sem, ACTIONS),
                                     "test_scores": group_scores_with(dd, y, pred)}
        # calibration
        t = fit_temperature(L["val_logits"], vy)
        p_raw = softmax(logits)
        p_cal = softmax(logits, t)
        sim["calibration"] = {"temperature": t,
                              "ece_raw": common.ece(p_raw, y), "ece_scaled": common.ece(p_cal, y),
                              "nll_raw": float(-np.log(np.clip(p_raw[np.arange(len(y)), y], 1e-12, None)).mean()),
                              "nll_scaled": float(-np.log(np.clip(p_cal[np.arange(len(y)), y], 1e-12, None)).mean()),
                              "reliability_raw": reliability(p_raw, y), "reliability_scaled": reliability(p_cal, y),
                              "mean_confidence": float(p_raw.max(1).mean()), "accuracy": float((pred == y).mean())}
        # serialization coupling on the same weights
        coup = {"v1": common.evaluate(y, pred)}
        for sch in ("v2", "v3", "v4"):
            if "test_logits_" + sch in L:
                coup[sch] = common.evaluate(y, L["test_logits_" + sch].argmax(1))
        sim["coupling_large"] = {k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]} for k, v in coup.items()}
        # paired comparison with the strongest baseline
        b = baseline_preds("sim", "group", 5)
        if b is not None:
            with io.open(os.path.join(PREDS, "sim_group_test_ids.json"), encoding="utf-8") as f:
                bid = json.load(f)
            assert bid["ids"] == L["ids"]["test"], "baseline and encoder test rows differ"
            sim["large_vs_gbm"] = common.paired_bootstrap_delta(y, pred, b, clusters)
            sim["gbm_errors"] = error_structure(y, b)
        # does the request text alone announce a change of phase?
        b3 = baseline_preds("sim", "group", 3)
        if b3 is not None:
            sim["transitions_request_only"] = transition_errors(L["ids"]["test"], y, b3, "sim")
        # hybrid: recovered labels from the test inputs, model elsewhere
        rec = common.load_json("label_recovery_sim_test_labels")
        hyb = np.array([A2I[rec[i]] if i in rec else p for i, p in zip(L["ids"]["test"], pred)])
        hs = common.evaluate(y, hyb)
        sim["hybrid"] = {"accuracy": hs["accuracy"], "macro_f1": hs["macro_f1"],
                         "recovered_share": float(np.mean([i in rec for i in L["ids"]["test"]]))}
        # prompts seen verbatim in the fitting rows
        rows, truth = common.load_sim()
        parts = common.three_way_split([common.sim_group(r["id"]) for r in rows])
        fit_prompts = {r.get("current_prompt") or "" for r, p in zip(rows, parts) if p == "fit"}
        prompt_of = {r["id"]: r.get("current_prompt") or "" for r in rows}
        seen = np.array([prompt_of[i] in fit_prompts for i in L["ids"]["test"]])
        sim["seen_prompt"] = {"share": float(seen.mean()),
                              "acc_seen": float((pred[seen] == y[seen]).mean()),
                              "acc_unseen": float((pred[~seen] == y[~seen]).mean())}
        if b is not None:
            sim["seen_prompt"]["gbm_acc_seen"] = float((b[seen] == y[seen]).mean())
            sim["seen_prompt"]["gbm_acc_unseen"] = float((b[~seen] == y[~seen]).mean())
        # family breakdown (sess_sim and sess_au)
        fam = np.array([i.startswith("sess_au_") for i in L["ids"]["test"]])
        sim["family"] = {"au_share": float(fam.mean()),
                         "acc_au": float((pred[fam] == y[fam]).mean()) if fam.any() else None,
                         "acc_sim": float((pred[~fam] == y[~fam]).mean())}
        sim["confusion"] = common.confusion(y, pred).tolist()
    sim["coupling_matrix"] = {}
    # the coupling runs use the three-epoch recipe of the first submission; their scores
    # on every scheme are stored in summary.json, so the matrix needs no logits
    for tr in ("v1", "v2", "v3", "v4", "v4p"):
        s = summary("sim_base_%s_s42" % tr)
        if s is None:
            continue
        row = {tr: s["test"]["macro_f1"]}
        for te, v in s.get("test_other_schemes", {}).items():
            row[te] = v["macro_f1"]
        sim["coupling_matrix"][tr] = row
        # input length, truncation, and unknown subwords of each trained model
        sim.setdefault("coupling_inputs", {})[tr] = {
            "max_len": s["args"]["max_len"], "truncated_share": s["truncated_share"],
            "unknown": {te: s["oov"]["test" if te == tr else "test_" + te]
                        for te in ("v1", "v2", "v3", "v4", "v4p") if ("test" if te == tr else "test_" + te) in s["oov"]}}
    # pruning equivalence: same seed, pruned against full vocabulary
    P, F = run("sim_base_v1_s42"), run("sim_base_v1_s42_full")
    if P is not None and F is not None:
        y = np.array(P["ids"]["test_labels"])
        pp, pf = P["test_logits"].argmax(1), F["test_logits"].argmax(1)
        sim["pruning_equivalence"] = {
            "agreement": float((pp == pf).mean()),
            "pruned": common.evaluate(y, pp)["macro_f1"], "full": common.evaluate(y, pf)["macro_f1"],
            "pruned_acc": float((pp == y).mean()), "full_acc": float((pf == y).mean()),
            "params_pruned": P["summary"]["params"], "params_full": F["summary"]["params"],
            "peak_gib_pruned": P["summary"]["peak_gpu_gib"], "peak_gib_full": F["summary"]["peak_gpu_gib"],
            "max_abs_logit_diff": float(np.abs(P["test_logits"] - F["test_logits"]).max()),
        }
    elif archived("sim", "pruning_equivalence"):
        sim["pruning_equivalence"] = dict(archived("sim", "pruning_equivalence"), source="submission1")
    # freezing the full embedding matrix against pruning it: same three-epoch recipe, seed, and split
    fz, pr = summary("real_base_repo_freeze_s42"), summary("real_base_repo_s42")
    if fz and pr:
        sim["freeze_vs_prune"] = {"frozen": fz["test"], "pruned": pr["test"],
                                  "params_frozen": fz["params"], "params_pruned": pr["params"],
                                  "peak_gib_frozen": fz["peak_gpu_gib"], "peak_gib_pruned": pr["peak_gpu_gib"],
                                  "wall_min_frozen": fz["wall_seconds"] / 60, "wall_min_pruned": pr["wall_seconds"] / 60}
    # leakage: row-level split against grouped split
    sim["leakage"] = {}
    for split in ("group", "row"):
        try:
            b = common.load_json("baselines_sim_%s" % split)
            sim["leakage"][split] = {x["name"]: x["macro_f1_mean"] for x in b["baselines"]}
            sim["leakage"][split + "_acc"] = {x["name"]: x["accuracy_mean"] for x in b["baselines"]}
        except FileNotFoundError:
            out["missing"].append("baselines_sim_%s" % split)
    for split, tag in (("group", "sim_base_v1_s42"), ("row", "sim_base_row_s42")):
        s = summary(tag)
        if s is not None:
            sim["leakage"].setdefault("encoder_base", {})[split] = {"accuracy": s["test"]["accuracy"],
                                                                     "macro_f1": s["test"]["macro_f1"]}
    out["sim"] = sim

    # ------------------------------------------------------------------ real
    real: dict = {}
    for split in ("repo", "instance", "traj", "row"):
        try:
            b = common.load_json("baselines_real_%s" % split)
            real.setdefault("baselines", {})[split] = b
        except FileNotFoundError:
            out["missing"].append("baselines_real_%s" % split)
    real["large"] = need("real_large", seed_table(REAL_LARGE, "real"))
    real["base_long"] = need("real_base_long", seed_table(REAL_BASE, "real"))
    real["swe_base"] = seed_table(SWE_BASE, "real") if summary(SWE_BASE[0]) else None
    real["baseline_cis"] = real_baseline_cis()
    real["base"] = {}
    # the four-split comparison of the first submission (three-epoch recipe), from summaries
    for split in ("repo", "instance", "traj", "row"):
        s = summary("real_base_%s_s42" % split)
        if s is not None:
            real["base"][split] = {"accuracy": s["test"]["accuracy"], "macro_f1": s["test"]["macro_f1"],
                                   "rows": s["rows"]}
    # the base encoder on the repository and run splits is also trained with seeds 43 and 44
    real["base_seeds"] = {}
    for split in ("repo", "traj"):
        ss = [summary("real_base_%s_s%d" % (split, k)) for k in (42, 43, 44)]
        ss = [x for x in ss if x]
        if ss:
            real["base_seeds"][split] = {
                "n_seeds": len(ss), "macro_f1s": [x["test"]["macro_f1"] for x in ss],
                "accuracies": [x["test"]["accuracy"] for x in ss],
                "macro_f1_mean": float(np.mean([x["test"]["macro_f1"] for x in ss])),
                "macro_f1_std": float(np.std([x["test"]["macro_f1"] for x in ss])),
                "accuracy_mean": float(np.mean([x["test"]["accuracy"] for x in ss]))}
    R = run(REAL_LARGE[0])
    if R is not None:
        y = np.array(R["ids"]["test_labels"])
        logits = R["test_logits"]
        pred = logits.argmax(1)
        real["per_class_f1"] = dict(zip(ACTIONS, common.evaluate(y, pred)["f1"]))
        real["support"] = dict(zip(ACTIONS, common.evaluate(y, pred)["support"]))
        real["errors"] = error_structure(y, pred)
        real["transitions"] = transition_errors(R["ids"]["test"], y, pred, "real")
        vy = np.array(R["ids"]["val_labels"])
        present = set(np.unique(np.concatenate([vy, y])).tolist())
        dd = data_driven_groups(vy, R["val_logits"].argmax(1), k=4, present=present)
        sem = [[a for a in GROUPS[g] if A2I[a] in present] for g in GNAMES]
        sem = [g for g in sem if g]
        real["data_driven_groups"] = {"groups": dd, "agreement_with_semantic": rand_agreement(
            dd, sem, [a for a in ACTIONS if A2I[a] in present]), "test_scores": group_scores_with(dd, y, pred)}
        t = fit_temperature(R["val_logits"], vy)
        p_raw, p_cal = softmax(logits), softmax(logits, t)
        real["calibration"] = {"temperature": t, "ece_raw": common.ece(p_raw, y), "ece_scaled": common.ece(p_cal, y),
                               "reliability_raw": reliability(p_raw, y), "reliability_scaled": reliability(p_cal, y)}
        b = baseline_preds("real", "repo", 5)
        if b is not None:
            with io.open(os.path.join(PREDS, "real_repo_test_ids.json"), encoding="utf-8") as f:
                bid = json.load(f)
            if bid["ids"] == R["ids"]["test"]:
                real["large_vs_gbm"] = common.paired_bootstrap_delta(y, pred, b, units(R["ids"]["test"], "real"))
                real["gbm_errors"] = error_structure(y, b)
                b3 = baseline_preds("real", "repo", 3)
                if b3 is not None:
                    real["transitions_request_only"] = transition_errors(R["ids"]["test"], y, b3, "real")
        real["confusion"] = common.confusion(y, pred).tolist()
    out["real"] = real

    # ------------------------------------------------------------------ vocabulary transfer
    out["vocab"] = vocab_transfer()

    # ------------------------------------------------------------------ split inflation
    infl = []
    for name in sim.get("leakage", {}).get("row", {}):
        g = sim["leakage"].get("group", {}).get(name)
        r = sim["leakage"]["row"][name]
        if g is not None:
            infl.append(("sim", name, "row", 100 * (r - g)))
    enc = sim.get("leakage", {}).get("encoder_base", {})
    if "group" in enc and "row" in enc:
        infl.append(("sim", "encoder_base", "row", 100 * (enc["row"]["macro_f1"] - enc["group"]["macro_f1"])))
    rb = real.get("baselines", {})
    if "repo" in rb:
        base_f = {x["name"]: x["macro_f1_mean"] for x in rb["repo"]["baselines"]}
        for split in ("instance", "traj", "row"):
            if split in rb:
                for x in rb[split]["baselines"]:
                    infl.append(("real", x["name"], split, 100 * (x["macro_f1_mean"] - base_f[x["name"]])))
    re_ = real.get("base", {})
    for split in ("instance", "traj", "row"):
        if "repo" in re_ and split in re_:
            infl.append(("real", "encoder_base", split, 100 * (re_[split]["macro_f1"] - re_["repo"]["macro_f1"])))
    # the same comparison in accuracy points, which rare actions barely move
    infl_acc = []
    if "repo" in rb:
        base_a = {x["name"]: x["accuracy_mean"] for x in rb["repo"]["baselines"]}
        for split in ("instance", "traj", "row"):
            if split in rb:
                for x in rb[split]["baselines"]:
                    infl_acc.append(("real", x["name"], split, 100 * (x["accuracy_mean"] - base_a[x["name"]])))
    for split in ("instance", "traj", "row"):
        if "repo" in re_ and split in re_:
            infl_acc.append(("real", "encoder_base", split, 100 * (re_[split]["accuracy"] - re_["repo"]["accuracy"])))
    out["inflation"] = {"rows": [list(x) for x in infl],
                        "max_points": max((x[3] for x in infl), default=None),
                        "rows_accuracy": [list(x) for x in infl_acc],
                        # baselines only: the text quotes this as the largest gain of a baseline
                        "max_points_accuracy": max((x[3] for x in infl_acc if x[1] != "encoder_base"), default=None)}
    out["real_split_robustness"] = real_split_robustness()
    # epoch chosen on validation for every finished run (the text states that each chose its last)
    out["best_epochs"] = {}
    tags = {os.path.basename(os.path.dirname(p)) for d in (RUNS, os.path.join(common.RESULTS, "runs"))
            for p in glob.glob(os.path.join(d, "*", "summary.json"))}
    for tag in sorted(t for t in tags if not t.startswith("smoke")):
        s = summary(tag)
        out["best_epochs"][tag] = [s["best"].get("epoch_frac", s["best"]["epoch"]), s["args"]["epochs"],
                                   s.get("stopped_early")]

    common.save_json("paper_numbers", out)
    print("missing:", out["missing"])
    for k in ("large", "base"):
        if sim.get(k):
            print("sim %s: acc %.4f+-%.4f  macroF1 %.4f+-%.4f  (n=%d)" % (
                k, sim[k]["accuracy_mean"], sim[k]["accuracy_std"], sim[k]["macro_f1_mean"],
                sim[k]["macro_f1_std"], sim[k]["n_seeds"]))
    if real.get("large"):
        print("real large: acc %.4f  macroF1 %.4f" % (real["large"]["accuracy_mean"], real["large"]["macro_f1_mean"]))


if __name__ == "__main__":
    main()

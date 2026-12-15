"""Write Paper/IEEE_Access/numbers.tex: one LaTeX macro per number quoted in the paper.

Every value is read from experiments/results/*.json, so the manuscript cannot
quote a number that the experiments did not produce. A value that is not yet
available is written as XX, which makes it easy to spot in a draft.

    python experiments/make_numbers.py
"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

OUT = os.path.join(common.REPO, "Paper", "IEEE_Access", "numbers.tex")
macros: dict = {}


def J(name):
    try:
        return common.load_json(name)
    except FileNotFoundError:
        return None


def put(name, value):
    macros[name] = value


def fmt_int(x):
    return "{:,}".format(int(round(x))).replace(",", "{,}")


def pct(x, nd=1):
    return ("%." + str(nd) + "f") % (100 * x)


def f3(x):
    return "%.3f" % x


def safe(fn):
    try:
        return fn()
    except (TypeError, KeyError, IndexError, AttributeError, ValueError, ZeroDivisionError, OSError, StopIteration):
        return "XX"


# Differences quoted in the text are taken between the values as printed (three
# decimals for macro-F1 and for accuracy as a fraction), so that a reader who
# subtracts two table entries gets the number in the text.
def _nz(s):
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def dpt(a, b):
    """a - b in points (one decimal), from the printed values."""
    return _nz("%.1f" % (100 * (round(a, 3) - round(b, 3))))


def df3(a, b):
    """a - b in macro-F1 units (three decimals), from the printed values."""
    return _nz("%.3f" % (round(a, 3) - round(b, 3)))


def share_text(count, total):
    """Percentage with one decimal, two for very rare actions, 0 when absent."""
    if not count:
        return "0"
    x = count / total
    return pct(x, 1) if x >= 0.001 else pct(x, 2) if x >= 0.0001 else "<0.01"


def camel(action):
    return "".join(w.capitalize() for w in action.split("_"))


TAB = os.path.join(common.REPO, "Paper", "IEEE_Access")
BASELINE_ROWS = [
    (0, "Majority class"), (1, "Class-prior sampling"), (2, "First-order Markov on last action"),
    (3, "TF-IDF on request text, logistic regression"), (4, "TF-IDF on full state, logistic regression"),
    (5, "History features and text, boosted trees"),
]


def cell_mean_sd(mean, sd, scale, nd, seeds):
    if mean is None:
        return "XX"
    v = ("%." + str(nd) + "f") % (scale * mean)
    if seeds > 1:
        v += r" $\pm$ " + ("%." + str(nd) + "f") % (scale * sd)
    return v


def macro_text(v):
    """A negative number gets a true minus sign (U+2212), not a hyphen."""
    v = str(v)
    if v.startswith("-") and v[1:2].isdigit():
        return "\u2212" + v[1:]
    return v


CAUSES = ("suite_run_by_script", "report_like_output", "unlisted_test_runner", "other")


def cause_shares(check):
    """Share of the signed shell turns in each disagreement cause (mapping_check.disagreement_cause),
    and ``consistent``: the share where the rule agrees with the output or the disagreement is a
    suite run by a script or report-like output, that is, not a rule omission or unexplained."""
    n = check["n_with_signature"]
    s = {c: check.get("causes", {}).get(c, 0) / n for c in CAUSES}
    s["consistent"] = check["agreement"] + s["suite_run_by_script"] + s["report_like_output"]
    return s


def max_label_delta(pairs, models):
    """Largest absolute macro-F1 change of matching baselines between two labelings."""
    def get(j, idx, key):
        x = next((x for x in j["baselines"] if (x.get("index") == idx if idx is not None
                                                 else x.get("key") == key)), None)
        return None if x is None else round(x["macro_f1_mean"], 3)
    d = [abs(get(a, i, k) - get(r, i, k)) for r, a in pairs for i, k in models
         if get(r, i, k) is not None and get(a, i, k) is not None]
    return "%.3f" % max(d)


def seed_spread(summaries):
    """Mean and population standard deviation of the test scores of several seeds."""
    f = np.array([x["test"]["macro_f1"] for x in summaries])
    a = np.array([x["test"]["accuracy"] for x in summaries])
    return {"n": len(f), "macro_f1_mean": float(f.mean()), "macro_f1_sd": float(f.std()),
            "accuracy_mean": float(a.mean()), "accuracy_sd": float(a.std())}


def orig_runs(prefix):
    """Test summaries of the three seeds trained with the original fixed schedule."""
    return [J(os.path.join("runs", "%s_s%d" % (prefix, s), "summary")) for s in (42, 43, 44)]


def nn_bin_extremes(bins, key):
    """First and last similarity bins that hold any test snapshot."""
    full = [b for b in bins if b["n"] and b.get(key) is not None]
    return full[0], full[-1]


def write_snippet(name, text):
    with io.open(os.path.join(TAB, name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
        # the closing rule lives in the snippet: \hline right after \input in a tabular is misplaced
        f.write("%% Generated by experiments/make_numbers.py; do not edit by hand.\n" + text + "\\hline\n")


SEQ_ROWS = [("markov2", "Second-order Markov, backoff"), ("markov3", "Third-order Markov, backoff"),
            ("lstm_tax", "LSTM next-activity model"), ("gru", "GRU over action history"),
            ("transformer", "Transformer over action history"), ("knn_tfidf", "Nearest neighbors, TF-IDF")]
NA = "N/A"


def _cells(b):
    """Accuracy and macro-F1 cells of one baseline entry (mean and SD over its seeds)."""
    if b is None:
        return ["XX", "XX"]
    n = len(b["runs"])
    return [cell_mean_sd(b["accuracy_mean"], b["accuracy_std"], 100, 1, n),
            cell_mean_sd(b["macro_f1_mean"], b["macro_f1_std"], 1, 3, n)]


def leak_table(ra):
    """Rows of Table tab:leakshared: macro-F1 and accuracy on the shared test set T per training condition."""
    lk = ra.get("leak_shared_test", {})
    conds = ("clean", "issue", "run", "row")
    lines = []
    enc = lk.get("encoder", {})
    cells = []
    for c in conds:
        v = enc.get(c) or []
        cells.append(cell_mean_sd(np.mean([r["macro_f1"] for r in v]) if v else None,
                                  np.std([r["macro_f1"] for r in v]) if v else 0, 1, 3, len(v)))
    lines.append("XLM-RoBERTa base & " + " & ".join(cells) + r" \\")
    for key, label in (("gru", "GRU over action history"), ("gbm", "Boosted trees"),
                       ("tfidf_full", "TF-IDF, full state"), ("knn", "Nearest neighbors, TF-IDF"),
                       ("markov", "First-order Markov")):
        b = lk.get("baselines", {}).get(key, {})
        lines.append(label + " & " + " & ".join("%.3f" % b[c]["macro_f1"] if c in b else "XX" for c in conds)
                     + r" \\")
    return "\n".join(lines) + "\n"


def main_table(pn, bs):
    """Rows of Table tab:main. Columns: simulated (session-disjoint), OpenHands and SWE-agent
    (repository-disjoint); LLM rows are scored on the stratified sample and carry a dagger."""
    sim, real = pn.get("sim", {}), pn.get("real", {})
    blocks = [bs, (real.get("baselines") or {}).get("repo"), J("baselines_swe_repo")]
    seqs = [J("seqbase_sim_group"), J("seqbase_real_repo"), J("seqbase_swe_repo")]
    lines = []
    for idx, label in BASELINE_ROWS:
        cells = []
        for block in blocks:
            cells += _cells(None if block is None else next((x for x in block["baselines"] if x["index"] == idx), None))
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    for key, label in SEQ_ROWS:
        cells = []
        for block in seqs:
            cells += _cells(None if block is None else next((x for x in block["baselines"] if x.get("key") == key), None))
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    for shots, label in (("0shot", "Qwen2.5-Coder-7B, zero-shot$^{\\dagger}$"),
                         ("5shot", "Qwen2.5-Coder-7B, five-shot$^{\\dagger}$")):
        cells = []
        for name in ("llm_sim", "llm_real"):
            r = (J(name) or {}).get("settings", {}).get(shots)
            cells += (["%.1f" % (100 * r["accuracy"]), "%.3f" % r["macro_f1"]] if r else ["XX", "XX"])
        lines.append(label + " & " + " & ".join(cells + [NA, NA]) + r" \\")

    def enc(blk):
        if not blk:
            return ["XX", "XX"]
        return [cell_mean_sd(blk["accuracy_mean"], blk["accuracy_std"], 100, 1, blk["n_seeds"]),
                cell_mean_sd(blk["macro_f1_mean"], blk["macro_f1_std"], 1, 3, blk["n_seeds"])]
    lines.append("XLM-RoBERTa base, fine-tuned & " + " & ".join(
        enc(sim.get("base")) + enc(real.get("base_long")) + enc(real.get("swe_base"))) + r" \\")
    lines.append("XLM-RoBERTa large, fine-tuned$^{\\ddagger}$ & " + " & ".join(
        enc(sim.get("large")) + enc(real.get("large")) + [NA, NA]) + r" \\")
    return "\n".join(lines) + "\n"


def write_tables(pn, bs, lr, rp, lat):
    sim, real = pn.get("sim", {}), pn.get("real", {})
    rb = (real.get("baselines") or {}).get("repo")

    # ---- main results on three corpora: simulated, OpenHands, SWE-agent
    write_snippet("tab_main", main_table(pn, bs))
    write_snippet("tab_leakshared", leak_table(J("revision_analysis") or {}))

    # ---- mapping validation: rule labels against the action implied by the tool output
    mc = J("mapping_check") or {}
    lines = []
    tot = {"oh": [0, 0], "swe": [0, 0]}
    for sig, name in (("run_tests", "Test-runner summary"), ("lint_or_typecheck", "Linter or type-checker report"),
                      ("grep_search", "Matches of the form file:line")):
        cells = []
        for key, short in (("obs_openhands", "oh"), ("obs_swe", "swe")):
            r = (mc.get(key) or {}).get("per_signature", {}).get(sig)
            if r is None:
                cells += ["XX", "XX"]
                continue
            tot[short][0] += r["n_signature"]
            tot[short][1] += r["rule_agrees"]
            cells += [fmt_int(r["n_signature"]), pct(r["agreement"]) if r["agreement"] is not None else "N/A"]
        lines.append("\\actn{%s} & %s \\\\" % (sig.replace("_", "\\_"), " & ".join(cells)))
    tc = []
    for short, key in (("oh", "obs_openhands"), ("swe", "obs_swe")):
        n, k = tot[short]
        tc += ([fmt_int(n), pct(k / n)] if key in mc and n else ["XX", "XX"])
    lines.append("\\hline\nAll & %s \\\\" % " & ".join(tc))
    # lower part: every disagreement by its cause, as turns and as a share of the signed turns
    lines.append("\\hline\n\\multicolumn{5}{|l|}{\\textit{Disagreements by cause (turns; share of signed turns, \\%)}} \\\\")
    lines.append("\\hline")
    for cause, name in (("suite_run_by_script", "Suite run by a script"), ("report_like_output", "Report-like output"),
                        ("unlisted_test_runner", "Unlisted test runner"), ("other", "Other")):
        cells = []
        for key in ("obs_openhands", "obs_swe"):
            c = mc.get(key) or {}
            cells += ([fmt_int(c["causes"].get(cause, 0)), pct(cause_shares(c)[cause])] if "causes" in c
                      else ["XX", "XX"])
        lines.append("%s & %s \\\\" % (name, " & ".join(cells)))
    write_snippet("tab_mapping", "\n".join(lines) + "\n")

    # ---- split inflation
    names = [("First-order Markov on last action", "First-order Markov"),
             ("TF-IDF on full state + logistic regression", "TF-IDF, full state"),
             ("History features + text SVD + gradient boosting", "Boosted trees")]
    lk = sim.get("leakage", {})
    rbs = real.get("baselines") or {}
    lines = []
    for long, short in names + [("encoder", "XLM-RoBERTa base")]:
        if long == "encoder":
            s_g = (lk.get("encoder_base") or {}).get("group", {}).get("macro_f1")
            s_r = (lk.get("encoder_base") or {}).get("row", {}).get("macro_f1")
            rv = [(real.get("base") or {}).get(sp, {}).get("macro_f1") for sp in ("repo", "instance", "traj", "row")]
        else:
            s_g = lk.get("group", {}).get(long)
            s_r = lk.get("row", {}).get(long)
            rv = []
            for sp in ("repo", "instance", "traj", "row"):
                b = {x["name"]: x["macro_f1_mean"] for x in (rbs.get(sp) or {}).get("baselines", [])}
                rv.append(b.get(long))
        fmt = lambda v: "XX" if v is None else "%.3f" % v
        lines.append(short + " & " + " & ".join(fmt(v) for v in [s_g, s_r] + rv) + r" \\")
    write_snippet("tab_inflation", "\n".join(lines) + "\n")

    # ---- label recovery
    if lr:
        # exact counts as well as percentages: coverage differences of a few snapshots vanish at two decimals
        rec = " & ".join(fmt_int(c["resolved"]) for c in lr["curve"])
        cov = " & ".join("%.2f" % (100 * c["coverage"]) for c in lr["curve"])
        prec = " & ".join("%.1f" % (100 * c["precision"]) for c in lr["curve"])
        write_snippet("tab_recovery", "Recovered & " + rec + r" \\" + "\nCoverage (\\%) & " + cov + r" \\"
                      + "\nPrecision (\\%) & " + prec + r" \\" + "\n")

    # ---- serialization coupling
    lines = []
    cl = sim.get("coupling_large") or {}
    if cl:
        lines.append("Large, trained on v1 & " + " & ".join(
            ("\\textbf{%.3f}" if s == "v1" else "%.3f") % cl[s]["macro_f1"] if s in cl else "XX"
            for s in ("v1", "v2", "v3", "v4")) + r" \\")
    cm = sim.get("coupling_matrix") or {}
    for tr in ("v1", "v2", "v3", "v4"):
        row = cm.get(tr)
        lines.append("Base, trained on %s & " % tr + " & ".join(
            ("\\textbf{%.3f}" if te == tr else "%.3f") % row[te] if row and te in row else "XX"
            for te in ("v1", "v2", "v3", "v4")) + r" \\")
    write_snippet("tab_coupling", "\n".join(lines) + "\n")

    # ---- latency (written with XX cells until latency.json exists)
    if True:
        def ms(model, dev, b):
            r = [x for x in (lat or {}).get("rows", []) if x["model"] == model and x["device"] == dev and x["batch"] == b]
            return ("%.1f" % r[0]["ms_per_snapshot"]) if r else "XX"
        lines = []
        for dev, label, batches in (("gpu_fp16", "GPU, half precision", (1, 8, 32, 64)),
                                    ("cpu_fp32", "CPU, single precision", (1, 8, 32))):
            for b in batches:
                lines.append("%s & %d & %s & %s \\\\" % (label, b, ms("pruned", dev, b), ms("full", dev, b)))
        write_snippet("tab_latency", "\n".join(lines) + "\n")


def main():
    cp = J("corpus_profile")
    lr = J("label_recovery_sim")
    rp = J("real_profile")
    rs = J("real_split")
    pn = J("paper_numbers") or {}
    bs = J("baselines_sim_group")
    lat = J("latency")
    sim = pn.get("sim", {})
    real = pn.get("real", {})

    # ---------------------------------------------------------------- corpora
    put("NSimRows", safe(lambda: fmt_int(cp["rows"])))
    put("NSimSessions", safe(lambda: fmt_int(cp["sessions"])))
    put("NSimGroups", safe(lambda: fmt_int(cp["split_groups"])))
    put("NSimFamSim", safe(lambda: fmt_int(cp["family_sessions"]["sim"])))
    put("NSimFamAu", safe(lambda: fmt_int(cp["family_sessions"]["au"])))
    put("NSimAuBases", safe(lambda: fmt_int(cp["au_bases"])))
    put("NSimAuSim", safe(lambda: "%.2f" % cp["au_variant_prompt_similarity"]))
    put("NSimAuAgree", safe(lambda: pct(cp["au_variant_label_agreement"])))
    put("NSimStepsMean", safe(lambda: "%.1f" % cp["steps_per_session_mean"]) if cp and "steps_per_session_mean" in cp
        else safe(lambda: "%.1f" % (cp["rows"] / cp["sessions"])))
    put("NSimStepsMax", safe(lambda: str(cp["steps_per_session_max"])))
    put("NSimLangMixes", safe(lambda: str(cp["distinct_language_mixes"])))
    put("NSimSummaryTemplates", safe(lambda: fmt_int(cp["result_summary_templates"])))
    put("NSimRespondOnly", safe(lambda: fmt_int(cp["respond_only_position"]["last"])))
    put("NSimLastRespond", safe(lambda: pct(cp["last_step_is_respond_only"])))
    put("NSimUniquePrompt", safe(lambda: pct(cp["unique_prompt_share"])))
    put("NSimRepeatedRows", safe(lambda: pct(cp["rows_with_repeated_prompt"])))
    put("NSimRepeatedAgree", safe(lambda: pct(cp["repeated_prompt_majority_label_agreement"])))
    put("NSimGapSessions", safe(lambda: fmt_int(cp["sessions_with_step_gaps"])))
    put("NSimHangul", safe(lambda: pct(cp["prompts_containing_hangul"])))
    for a in common.ACTIONS:
        put("NShareSim" + camel(a), safe(lambda: pct(cp["label_share"].get(a, 0.0))))
        put("NShareReal" + camel(a), safe(lambda: share_text(rp["label_distribution"].get(a, 0), rp["turns_total"])))

    put("NRealRuns", safe(lambda: fmt_int(rp["trajectories"])))
    put("NRealIssues", safe(lambda: fmt_int(rp["issues"])))
    put("NRealRepos", safe(lambda: fmt_int(rp["repositories"])))
    put("NRealTurns", safe(lambda: fmt_int(rp["turns_total"])))
    put("NRealTurnsMean", safe(lambda: "%.1f" % rp["turns_per_trajectory"]["mean"]))
    put("NRealTurnsMax", safe(lambda: str(rp["turns_per_trajectory"]["max"])))
    put("NRealResolved", safe(lambda: pct(rp["resolved_share"])))
    put("NRealRunsPerIssue", safe(lambda: "%.1f" % rp["trajectories_per_issue_mean"]))
    put("NRealTextOnlyMid", safe(lambda: fmt_int(rp["text_only_turns_mid"])))
    put("NRealTextOnlyLast", safe(lambda: fmt_int(rp["text_only_turns_last"])))
    put("NRealMultiCall", safe(lambda: fmt_int(rp["multi_call_turns"])))
    put("NRealRecCoverage", safe(lambda: pct(rp["recovery"]["raw"]["coverage"])))
    put("NRealRecCeiling", safe(lambda: pct(rp["recovery"]["raw"]["ceiling"])))
    put("NRealRecResolved", safe(lambda: fmt_int(rp["recovery"]["raw"]["resolved"])))
    put("NRealRecWrong", safe(lambda: fmt_int(rp["recovery"]["raw"]["resolved"] - rp["recovery"]["raw"]["correct"])))
    put("NRealRecPrecRaw", safe(lambda: "%.4f" % (100 * rp["recovery"]["raw"]["precision"])))
    put("NRealSnapshots", safe(lambda: fmt_int(rs["snapshots"])))
    put("NRealModelRuns", safe(lambda: fmt_int(rs["runs"])))
    put("NRealModelIssues", safe(lambda: fmt_int(rs["issues"])))
    put("NRealModelRepos", safe(lambda: fmt_int(rs["repositories"])))
    put("NRealHangul", safe(lambda: pct(rs["hangul_share"])))
    put("NRealFit", safe(lambda: fmt_int(rs["splits"]["repo"]["fit"]["rows"])))
    put("NRealVal", safe(lambda: fmt_int(rs["splits"]["repo"]["val"]["rows"])))
    put("NRealTest", safe(lambda: fmt_int(rs["splits"]["repo"]["test"]["rows"])))
    put("NRealTestRepos", safe(lambda: fmt_int(rs["splits"]["repo"]["test"]["repositories"])))
    put("NRealTestIssues", safe(lambda: fmt_int(rs["splits"]["repo"]["test"]["issues"])))
    put("NRealTestRuns", safe(lambda: fmt_int(rs["splits"]["repo"]["test"]["runs"])))
    put("NRealInstSeenRepo", safe(lambda: pct(rs["splits"]["instance"]["test_rows_with_seen_repo"])))
    put("NRealRowSeenRun", safe(lambda: pct(rs["splits"]["row"]["test_rows_with_seen_run"])))

    # ---------------------------------------------------------------- recovery
    put("NSimCeiling", safe(lambda: "%.2f" % (100 * lr["ceiling"])))
    # the ceiling counts snapshots with a later snapshot in the same session
    put("NSimCeilingN", safe(lambda: fmt_int(lr["snapshots"] - lr["sessions"])))
    put("NRecFinalN", safe(lambda: fmt_int(lr["curve"][-1]["resolved"])))
    put("NRecGap", safe(lambda: fmt_int(lr["unresolved_nonfinal"])))
    # smallest lookahead after which coverage no longer grows
    put("NRecStopD", safe(lambda: str(next(c["d"] for c in lr["curve"]
                                           if c["resolved"] == lr["curve"][-1]["resolved"]))))
    for c in (lr or {}).get("curve", []):
        put("NRecCov" + "ABCDEF"[c["d"] - 1], "%.2f" % (100 * c["coverage"]))
    put("NAuditCoverage", safe(lambda: pct(lr["test_audit"]["coverage"])))
    put("NAuditCoverageTwo", safe(lambda: pct(lr["test_audit"]["coverage"], 2)))
    put("NAuditRecovered", safe(lambda: fmt_int(lr["test_audit"]["recovered"])))
    put("NAuditCeiling", safe(lambda: "%.2f" % (100 * lr["test_audit"]["ceiling"])))
    put("NReleaseHidden", safe(lambda: fmt_int(lr["release_audit"]["unreleased_steps_with_revealed_action"])))
    put("NReleaseGaps", safe(lambda: fmt_int(lr["release_audit"]["of_which_inside_session_gaps"])))

    # ---------------------------------------------------------------- split sizes
    put("NSimFit", safe(lambda: fmt_int(sim["large"]["rows"]["fit"])) if sim.get("large")
        else safe(lambda: fmt_int(bs["rows"]["fit"])))
    put("NSimVal", safe(lambda: fmt_int(sim["large"]["rows"]["val"])) if sim.get("large") else "5{,}487")
    put("NSimTest", safe(lambda: fmt_int(bs["rows"]["test"])))
    put("NSimTestSessions", safe(lambda: fmt_int(bs["test_clusters"])))

    # ---------------------------------------------------------------- headline models
    def mean_f(block):
        return f3(block["macro_f1_mean"])

    put("NSimLargeF", safe(lambda: mean_f(sim["large"])))
    put("NSimLargeFsd", safe(lambda: f3(sim["large"]["macro_f1_std"])))
    put("NSimLargeAcc", safe(lambda: pct(sim["large"]["accuracy_mean"])))
    put("NSimBaseF", safe(lambda: mean_f(sim["base"])))
    put("NSimBaseFsd", safe(lambda: f3(sim["base"]["macro_f1_std"])))
    put("NSimGbmF", safe(lambda: f3([b for b in bs["baselines"] if b["index"] == 5][0]["macro_f1_mean"])))
    put("NSimGbmAcc", safe(lambda: pct([b for b in bs["baselines"] if b["index"] == 5][0]["accuracy_mean"])))
    # gain of the weakest large-encoder seed over the boosted trees (mean of their seeds)
    put("NSimMinSeedGain", safe(lambda: df3(min(sim["large"]["macro_f1s"]),
                                            [b for b in bs["baselines"] if b["index"] == 5][0]["macro_f1_mean"])))
    put("NRealLargeF", safe(lambda: mean_f(real["large"])))
    put("NRealLargeAcc", safe(lambda: pct(real["large"]["accuracy_mean"])))

    def best_real_baseline():
        b = real["baselines"]["repo"]["baselines"]
        return max(b, key=lambda x: x["macro_f1_mean"])
    put("NRealBestBaseF", safe(lambda: f3(best_real_baseline()["macro_f1_mean"])))
    put("NRealBestBaseName", safe(lambda: best_real_baseline()["name"]))

    # ---------------------------------------------------------------- pruning
    put("NSimVocab", safe(lambda: fmt_int(sim["large"]["vocab"])))
    put("NPruneReduction", safe(lambda: pct(1 - sim["large"]["params"] / sim["large"]["params_full"])))
    put("NEmbShareFull", safe(lambda: pct(250002 * 1024 / sim["large"]["params_full"])))
    put("NSimOOVTest", safe(lambda: "%.3f" % (100 * pn["vocab"]["sim_on_sim"]["token_oov"])))
    put("NCrossOOV", safe(lambda: pct(pn["vocab"]["cross_sim_to_real"])))

    # ---------------------------------------------------------------- coupling, errors, inflation
    put("NCouplingMaxDrop", safe(lambda: max(
        (dpt(sim["coupling_large"]["v1"]["macro_f1"], v["macro_f1"]) for v in sim["coupling_large"].values()),
        key=float)))

    def coupling_losses():
        # loss of each base model on each foreign scheme, split by layout:
        # v1/v2 keep separate action and user blocks, v3/v4 one interleaved transcript
        cm, sch, layout = sim["coupling_matrix"], ("v1", "v2", "v3", "v4"), {"v1": 0, "v2": 0, "v3": 1, "v4": 1}
        diag = [cm[s][s] for s in sch]
        within = [float(dpt(cm[tr][tr], cm[tr][te])) for tr in sch for te in sch
                  if te != tr and layout[te] == layout[tr]]
        across = [float(dpt(cm[tr][tr], cm[tr][te])) for tr in sch for te in sch if layout[te] != layout[tr]]
        return diag, within, across
    put("NCouplingDiagSpread", safe(lambda: dpt(max(coupling_losses()[0]), min(coupling_losses()[0]))))
    put("NCouplingWithinMax", safe(lambda: "%.1f" % max(coupling_losses()[1])))
    put("NCouplingAcrossMin", safe(lambda: "%.1f" % min(coupling_losses()[2])))
    put("NCouplingAcrossMax", safe(lambda: "%.1f" % max(coupling_losses()[2])))
    put("NVFourTrunc", safe(lambda: pct(sim["coupling_inputs"]["v4"]["truncated_share"])))
    put("NSimWithinShare", safe(lambda: pct(sim["errors"]["within_share"])))
    put("NRealWithinShare", safe(lambda: pct(real["errors"]["within_share"])))

    # split inflation, from the values printed in the inflation table
    tab_baselines = ("First-order Markov on last action", "TF-IDF on full state + logistic regression",
                     "History features + text SVD + gradient boosting")

    def real_mean(split, name):
        return next(x for x in real["baselines"][split]["baselines"] if x["name"] == name)["macro_f1_mean"]
    put("NMaxInflation", safe(lambda: max((dpt(real_mean(s, n), real_mean("repo", n))
                                           for s in ("traj", "row") for n in tab_baselines), key=float)))

    # ---------------------------------------------------------------- results section
    def bmean(block, idx, key="macro_f1_mean"):
        return next(x for x in block["baselines"] if x["index"] == idx)[key]
    rb = (real.get("baselines") or {}).get("repo")
    put("NSimMajF", safe(lambda: f3(bmean(bs, 0))))
    put("NSimMarkovF", safe(lambda: f3(bmean(bs, 2))))
    put("NSimTfReqF", safe(lambda: f3(bmean(bs, 3))))
    put("NSimGainLo", safe(lambda: f3(sim["large_vs_gbm"]["macro_f1_delta_ci"][0])))
    put("NSimGainHi", safe(lambda: f3(sim["large_vs_gbm"]["macro_f1_delta_ci"][1])))
    put("NSeenShare", safe(lambda: pct(sim["seen_prompt"]["share"])))
    put("NAccSeen", safe(lambda: pct(sim["seen_prompt"]["acc_seen"])))
    put("NAccUnseen", safe(lambda: pct(sim["seen_prompt"]["acc_unseen"])))
    put("NRealMarkovF", safe(lambda: f3(bmean(rb, 2))))
    put("NRealMarkovAcc", safe(lambda: pct(bmean(rb, 2, "accuracy_mean"))))
    put("NRealTfReqF", safe(lambda: f3(bmean(rb, 3))))
    put("NRealTfFullF", safe(lambda: f3(bmean(rb, 4))))
    put("NRealGain", safe(lambda: df3(real["large"]["macro_f1_mean"], max(x["macro_f1_mean"] for x in rb["baselines"]))))
    put("NSimGain", safe(lambda: df3(sim["large"]["macro_f1_mean"], max(x["macro_f1_mean"] for x in bs["baselines"]))))
    put("NRealLargeFsd", safe(lambda: f3(real["large"]["macro_f1_std"])))
    # gain of the weakest large-encoder seed over the boosted trees (mean of their seeds)
    put("NRealMinSeedGain", safe(lambda: df3(min(real["large"]["macro_f1s"]), bmean(rb, 5))))

    def ci_half():
        """Largest distance from a seed-42 estimate to either end of its 95% interval."""
        halves = []
        for x in bs["baselines"]:                       # simulated: session-level intervals
            r = x["runs"][0]
            lo, hi = r["macro_f1_ci"]
            halves.append(max(r["macro_f1"] - lo, hi - r["macro_f1"]))
        for r in real["baseline_cis"].values():          # real: repository-level intervals
            lo, hi = r["macro_f1_ci"]
            halves.append(max(r["macro_f1"] - lo, hi - r["macro_f1"]))
        for blk in (sim.get("large"), sim.get("base"), real.get("large")):
            if blk:
                lo, hi = blk["seed42_ci"]["macro_f1_ci"]
                v = blk["macro_f1s"][0]
                halves.append(max(v - lo, hi - v))
        return "%.3f" % max(halves)
    put("NMaxCIhalf", safe(ci_half))

    def worst_classes():
        f1 = real["per_class_f1"]
        sup = real["support"]
        cand = sorted([(f1[a], a) for a in f1 if sup.get(a, 0) > 0])[:2]
        return " and ".join("\\actn{%s} (F1 %.2f, %d test snapshots)" % (a.replace("_", "\\_"), v, sup[a])
                            for v, a in cand)
    put("NRealWorstClasses", safe(worst_classes))

    enc_s = (sim.get("leakage") or {}).get("encoder_base") or {}
    put("NSimRowGainEnc", safe(lambda: dpt(enc_s["row"]["macro_f1"], enc_s["group"]["macro_f1"])))
    gbm_name = "History features + text SVD + gradient boosting"
    put("NSimRowGainGbm", safe(lambda: dpt(sim["leakage"]["row"][gbm_name], sim["leakage"]["group"][gbm_name])))
    rbase = real.get("base") or {}
    put("NRealTrajGainEnc", safe(lambda: dpt(rbase["traj"]["macro_f1"], rbase["repo"]["macro_f1"])))
    put("NRealInstGainEnc", safe(lambda: dpt(rbase["instance"]["macro_f1"], rbase["repo"]["macro_f1"])))
    put("NRealRowGainEnc", safe(lambda: dpt(rbase["row"]["macro_f1"], rbase["repo"]["macro_f1"])))
    # largest change among the baselines shown in the inflation table
    put("NSimRowMaxAbs", safe(lambda: max((dpt(sim["leakage"]["row"][n], sim["leakage"]["group"][n]).lstrip("-")
                                           for n in tab_baselines), key=float)))
    put("NRealInstMaxAbs", safe(lambda: max((dpt(real_mean("instance", n), real_mean("repo", n)).lstrip("-")
                                             for n in tab_baselines), key=float)))
    put("NRealTrajGainGbm", safe(lambda: dpt(real_mean("traj", gbm_name), real_mean("repo", gbm_name))))
    put("NRealRowGainGbm", safe(lambda: dpt(real_mean("row", gbm_name), real_mean("repo", gbm_name))))
    put("NSimFamSimAcc", safe(lambda: pct(sim["family"]["acc_sim"])))
    put("NSimFamAuAcc", safe(lambda: pct(sim["family"]["acc_au"])))
    put("NSimCrossErrors", safe(lambda: fmt_int(sim["errors"]["cross_total"])))
    put("NSimDialGather", safe(lambda: fmt_int(sum(c for a, b, c in sim["errors"]["cross_pairs"]
                                                  if {a, b} == {"dialogue", "gather"}))))
    def uncertain_cross():
        m = sim["confusion"]
        w = common.A2I["web_search"]
        d = [common.A2I["ask_user"], common.A2I["plan_task"]]
        return fmt_int(sum(m[w][j] + m[j][w] for j in d))
    put("NSimUncertainCross", safe(uncertain_cross))
    put("NTypeOOVCross", safe(lambda: pct(pn["vocab"]["sim_on_real"]["type_oov"])))
    put("NSimLargeAccLo", safe(lambda: pct(sim["large"]["seed42_ci"]["accuracy_ci"][0])))
    put("NSimLargeAccHi", safe(lambda: pct(sim["large"]["seed42_ci"]["accuracy_ci"][1])))
    put("NHybridF", safe(lambda: f3(sim["hybrid"]["macro_f1"])))
    put("NHybridAcc", safe(lambda: pct(sim["hybrid"]["accuracy"])))
    sw = J("swe_agent_recovery")
    put("NSweRuns", safe(lambda: fmt_int(sw["trajectories"])))
    put("NSweTurns", safe(lambda: fmt_int(sw["turns"])))
    put("NSweTextOnlyMid", safe(lambda: fmt_int(sw["text_only_mid"])))
    put("NSweTrajMid", safe(lambda: fmt_int(sw["trajectories_with_text_only_mid"])))
    put("NSwePrecRaw", safe(lambda: pct(sw["recovery"]["raw"]["precision"], 3)))
    put("NSweRecWrong", safe(lambda: fmt_int(sw["recovery"]["raw"]["resolved"] - sw["recovery"]["raw"]["correct"])))
    put("NRealPrecRawThree", safe(lambda: pct(rp["recovery"]["raw"]["precision"], 3)))
    put("NBothRuns", safe(lambda: fmt_int(rp["trajectories"] + sw["trajectories"])))
    put("NBothTurns", safe(lambda: fmt_int(rp["turns_total"] + sw["turns"])))
    put("NSweCoverage", safe(lambda: pct(sw["recovery"]["raw"]["coverage"])))
    vb = pn.get("vocab") or {}
    put("NSimVocabShare", safe(lambda: "%.2f" % (100 * sim["large"]["vocab"] / 250002)))
    pe = sim.get("pruning_equivalence") or {}
    put("NPruneAgree", safe(lambda: pct(pe["agreement"])))
    put("NPrunedF", safe(lambda: f3(pe["pruned"])))
    put("NFullF", safe(lambda: f3(pe["full"])))
    chk = J("pruning_check")
    put("NCheckDiff", safe(lambda: "%.0e" % chk["max_abs_logit_diff"] if chk["max_abs_logit_diff"] > 0 else "0"))
    put("NCheckSteps", safe(lambda: str(chk["steps"])))
    put("NCheckN", safe(lambda: str(chk["test_snapshots"])))
    put("NRemovedGB", safe(lambda: "%.1f" % ((sim["large"]["params_full"] - sim["large"]["params"]) * 16 / 2**30)))
    put("NLargePeak", safe(lambda: "%.1f" % sim["large"]["peak_gpu_gib"]))
    put("NPruneDeltaF", safe(lambda: df3(pe["pruned"], pe["full"]).lstrip("-")))
    put("NPeakFull", safe(lambda: "%.1f" % pe["peak_gib_full"]))
    put("NPeakPruned", safe(lambda: "%.1f" % pe["peak_gib_pruned"]))
    put("NRealVocab", safe(lambda: fmt_int(pn["vocab"]["real_vocab"])))
    put("NHangulMissShare", safe(lambda: pct(pn["vocab"]["real_on_sim_hangul_share"])))
    put("NSimParamsM", safe(lambda: "%.1f" % (sim["large"]["params"] / 1e6)))
    put("NRealParamsM", safe(lambda: "%.1f" % (real["large"]["params"] / 1e6)))
    put("NFullParamsM", safe(lambda: "%.1f" % (sim["large"]["params_full"] / 1e6)))
    put("NRealPruneReduction", safe(lambda: pct(1 - real["large"]["params"] / real["large"]["params_full"])))
    put("NRealOOVTest", safe(lambda: "%.2f" % (100 * pn["vocab"]["real_on_real"]["token_oov"])))
    put("NRealVocabAny", safe(lambda: fmt_int(pn["vocab"]["real_vocab"])))
    put("NOOVRealOnSim", safe(lambda: pct(vb["real_on_sim"]["token_oov"])))
    put("NSimErrors", safe(lambda: fmt_int(sim["errors"]["errors"])))
    put("NRealErrors", safe(lambda: fmt_int(real["errors"]["errors"])))

    def top_pair(block):
        a, b, c = block["errors"]["top_pairs"][0]
        return "\\actn{%s} predicted as \\actn{%s} (%s cases)" % (a.replace("_", "\\_"), b.replace("_", "\\_"), fmt_int(c))
    put("NSimTopPair", safe(lambda: top_pair(sim)))
    put("NRealTopPair", safe(lambda: top_pair(real)))
    put("NSimFlatAcc", safe(lambda: pct(sim["errors"]["flat"]["accuracy"])))
    put("NSimGroupAcc", safe(lambda: pct(sim["errors"]["grouped"]["accuracy"])))
    put("NRealFlatAcc", safe(lambda: pct(real["errors"]["flat"]["accuracy"])))
    put("NRealGroupAcc", safe(lambda: pct(real["errors"]["grouped"]["accuracy"])))
    put("NSimGroupF", safe(lambda: f3(sim["errors"]["grouped"]["macro_f1"])))
    put("NRealGroupF", safe(lambda: f3(real["errors"]["grouped"]["macro_f1"])))
    put("NSimDDAgree", safe(lambda: pct(sim["data_driven_groups"]["agreement_with_semantic"])))
    put("NRealDDAgree", safe(lambda: pct(real["data_driven_groups"]["agreement_with_semantic"])))
    put("NRealGainLo", safe(lambda: f3(real["large_vs_gbm"]["macro_f1_delta_ci"][0])))
    put("NRealGainHi", safe(lambda: f3(real["large_vs_gbm"]["macro_f1_delta_ci"][1])))
    # leakage measured by accuracy and by macro-F1 without the rarest actions
    rob = pn.get("real_split_robustness") or {}

    def rob_gain(split, model, key):
        return dpt(rob[split][model][key], rob["repo"][model][key])
    put("NMaxInflationAcc", safe(lambda: "%.1f" % pn["inflation"]["max_points_accuracy"]))
    for split, key in (("instance", "Inst"), ("traj", "Traj"), ("row", "Row")):
        put("NReal%sGainGbmAcc" % key, safe(lambda s=split: rob_gain(s, "gbm", "accuracy")))
        put("NReal%sGainTfAcc" % key, safe(lambda s=split: rob_gain(s, "tfidf_full", "accuracy")))
        put("NReal%sGainEncAcc" % key, safe(lambda s=split: rob_gain(s, "encoder_base", "accuracy")))
        put("NReal%sGainGbmFreq" % key, safe(lambda s=split: rob_gain(s, "gbm", "macro_f1_frequent")))
        put("NReal%sGainEncFreq" % key, safe(lambda s=split: rob_gain(s, "encoder_base", "macro_f1_frequent")))
    put("NRealLintTrajRows", safe(lambda: fmt_int(rob["traj"]["rare_rows"]["lint_or_typecheck"])))
    put("NRealGbmLintTrajF", safe(lambda: "%.2f" % rob["traj"]["gbm"]["lint_f1"]))

    def lead(split, key, points=False):
        a, b = rob[split]["encoder_base"][key], rob[split]["gbm"][key]
        return dpt(a, b) if points else df3(a, b)
    put("NRealLeadRowAccAbs", safe(lambda: lead("row", "accuracy", True).lstrip("-")))
    put("NRealLeadTrajAccAbs", safe(lambda: lead("traj", "accuracy", True).lstrip("-")))
    put("NRealLeadRepoAcc", safe(lambda: lead("repo", "accuracy", True)))
    put("NRealLeadRowAcc", safe(lambda: lead("row", "accuracy", True)))
    put("NRealLeadTrajAcc", safe(lambda: lead("traj", "accuracy", True)))
    put("NRealLeadRepoFreq", safe(lambda: lead("repo", "macro_f1_frequent")))
    put("NRealLeadRowFreq", safe(lambda: lead("row", "macro_f1_frequent")))
    put("NRealLeadTrajFreq", safe(lambda: lead("traj", "macro_f1_frequent")))
    # largest encoder-minus-trees gap over the frequent actions under the two leaky splits
    put("NRealLeakyFreqMaxAbs", safe(lambda: max((lead(s, "macro_f1_frequent").lstrip("-") for s in ("traj", "row")),
                                                 key=float)))
    put("NRealGbmAcc", safe(lambda: pct(bmean(rb, 5, "accuracy_mean"))))
    # steps that switch phase relative to the previous action, and how well the phase is forecast there
    for key, blk in (("Sim", sim), ("Real", real)):
        put("N%sSwitchShare" % key, safe(lambda blk=blk: pct(1 - blk["transitions"]["stay_share"])))
        put("N%sStayPhaseAcc" % key, safe(lambda blk=blk: pct(blk["transitions"]["stay"]["phase_accuracy"])))
        put("N%sSwitchPhaseAcc" % key, safe(lambda blk=blk: pct(blk["transitions"]["switch"]["phase_accuracy"])))
        put("N%sSwitchInertia" % key, safe(lambda blk=blk: pct(blk["transitions"]["switch"]["predicts_previous_phase"])))
        put("N%sStayAcc" % key, safe(lambda blk=blk: pct(blk["transitions"]["stay"]["accuracy"])))
        put("N%sSwitchAcc" % key, safe(lambda blk=blk: pct(blk["transitions"]["switch"]["accuracy"])))
        put("N%sReqSwitchPhaseAcc" % key,
            safe(lambda blk=blk: pct(blk["transitions_request_only"]["switch"]["phase_accuracy"])))

    def phase_flow(block, src, dst):
        """Share of test snapshots of phase src that the large encoder assigns to phase dst."""
        m = np.array(block["confusion"])
        si = [common.A2I[a] for a in common.GROUPS[src]]
        di = [common.A2I[a] for a in common.GROUPS[dst]]
        return pct(m[np.ix_(si, di)].sum() / m[si].sum())
    put("NRealModifyAsExec", safe(lambda: phase_flow(real, "modify", "execute")))
    put("NRealModifyPhaseF", safe(lambda: f3(real["errors"]["group_f1"]["modify"])))
    put("NSimModifyPhaseF", safe(lambda: f3(sim["errors"]["group_f1"]["modify"])))
    # model ranking under each real split: base encoder against the boosted trees
    def real_f(split, model):
        if model == "enc":
            return real["base"][split]["macro_f1"]
        return next(x for x in real["baselines"][split]["baselines"] if x["index"] == 5)["macro_f1_mean"]
    for split, key in (("repo", "Repo"), ("instance", "Inst"), ("traj", "Traj"), ("row", "Row")):
        put("NRealBase%sF" % key, safe(lambda s=split: f3(real_f(s, "enc"))))
        put("NRealGbm%sF" % key, safe(lambda s=split: f3(real_f(s, "gbm"))))
        put("NRealLead%s" % key, safe(lambda s=split: df3(real_f(s, "enc"), real_f(s, "gbm"))))
    # the ranking across the base encoder's seeds: its worst seed under the repository split
    # and its best seed under the run split
    put("NRealBaseRepoFmin", safe(lambda: f3(min(real["base_seeds"]["repo"]["macro_f1s"]))))
    put("NRealBaseTrajFmax", safe(lambda: f3(max(real["base_seeds"]["traj"]["macro_f1s"]))))
    put("NRealTemp", safe(lambda: "%.2f" % real["calibration"]["temperature"]))
    put("NSimMeanConf", safe(lambda: pct(sim["calibration"]["mean_confidence"])))
    put("NSimLargeAccSeed", safe(lambda: pct(sim["calibration"]["accuracy"])))
    put("NSimECERaw", safe(lambda: f3(sim["calibration"]["ece_raw"])))
    put("NSimECEScaled", safe(lambda: f3(sim["calibration"]["ece_scaled"])))
    put("NSimTemp", safe(lambda: "%.2f" % sim["calibration"]["temperature"]))
    put("NRealECERaw", safe(lambda: f3(real["calibration"]["ece_raw"])))
    put("NRealECEScaled", safe(lambda: f3(real["calibration"]["ece_scaled"])))
    def lat_ms(model, dev, b):
        return [x["ms_per_snapshot"] for x in lat["rows"] if x["model"] == model and x["device"] == dev
                and x["batch"] == b][0]
    put("NLatGpuOne", safe(lambda: "%.1f" % lat_ms("pruned", "gpu_fp16", 1)))
    put("NLatCpuEightGain", safe(lambda: "%.0f" % (100 * (1 - lat_ms("pruned", "cpu_fp32", 8) / lat_ms("pruned", "cpu_fp32", 1)))))
    put("NLatCpuBigLoss", safe(lambda: "%.0f" % (100 * (lat_ms("pruned", "cpu_fp32", 32) / lat_ms("pruned", "cpu_fp32", 1) - 1))))
    put("NWeightsPrunedMB", safe(lambda: "%.0f" % lat["fp16_mb_pruned"]))
    put("NWeightsFullMB", safe(lambda: fmt_int(lat["fp16_mb_full"])))
    put("NInferPeakPruned", safe(lambda: "%.0f" % lat["peak_gpu_mb_pruned"]))
    put("NInferPeakFull", safe(lambda: fmt_int(lat["peak_gpu_mb_full"])))
    put("NLatNgpu", safe(lambda: fmt_int(lat["n_gpu"])))
    put("NLatNcpu", safe(lambda: fmt_int(lat["n_cpu"])))
    put("NLatGpuBest", safe(lambda: "%.1f" % min(x["ms_per_snapshot"] for x in lat["rows"]
                                                  if x["model"] == "pruned" and x["device"] == "gpu_fp16")))
    put("NLatCpuOne", safe(lambda: "%.0f" % [x["ms_per_snapshot"] for x in lat["rows"]
                                              if x["model"] == "pruned" and x["device"] == "cpu_fp32" and x["batch"] == 1][0]))

    # ---------------------------------------------------------------- revision: mapping, second scaffold, leak protocol
    mp = J("mapping_profile")
    swp = J("swe_corpus_profile")
    ra = J("revision_analysis") or {}
    prog = (mp or {}).get("run_bash_programs", {})
    put("NMapBashPy", safe(lambda: pct(prog["python_script"])))
    put("NMapBashInline", safe(lambda: pct(prog["python_inline"])))
    put("NMapBashGit", safe(lambda: pct(prog["git"])))
    put("NMapBashFile", safe(lambda: pct(prog["file_ops"])))
    put("NMapBashInstall", safe(lambda: pct(prog["install"])))
    put("NMapCompoundShare", safe(lambda: pct(mp["compound_share_of_bash"])))
    put("NMapCompoundDisagree", safe(lambda: pct(mp["compound_first_last_disagree_share"], 2)))
    put("NMapLastProgChanged", safe(lambda: pct(mp["lastprog_changed_share"], 2)))
    put("NMapLastProgN", safe(lambda: fmt_int(mp["lastprog_changed_snapshots"])))
    put("NMapN", safe(lambda: fmt_int(mp["sample"])))
    put("NMapNBash", safe(lambda: fmt_int(mp["sample_labels"]["run_bash"])))
    put("NMapNCompound", safe(lambda: fmt_int(mp["sample_compound"])))
    mc = J("mapping_check") or {}
    obs = [mc[k] for k in ("obs_openhands", "obs_swe") if k in mc]
    put("NMapStructShare", safe(lambda: pct(mc["structured_openhands"]["structured_share"])))
    put("NMapObsN", safe(lambda: fmt_int(sum(o["n_turns"] for o in obs)) if len(obs) == 2 else "XX"))
    put("NMapObsSig", safe(lambda: fmt_int(sum(o["n_with_signature"] for o in obs)) if len(obs) == 2 else "XX"))
    put("NMapObsAgree", safe(lambda: pct(sum(c["rule_agrees"] for o in obs for c in o["per_signature"].values())
                                         / sum(o["n_with_signature"] for o in obs)) if len(obs) == 2 else "XX"))
    put("NMapObsFixN", safe(lambda: fmt_int(mc["obsfix"]["changed"])))
    put("NMapObsFixShare", safe(lambda: pct(mc["obsfix"]["changed_share"], 2)))
    for key, nm in (("obs_openhands", "Oh"), ("obs_swe", "Swe")):
        put("NMapAgree%s" % nm, safe(lambda: pct(mc[key]["agreement"])))
        put("NMapConsistent%s" % nm, safe(lambda: pct(cause_shares(mc[key])["consistent"])))
        put("NMapScript%s" % nm, safe(lambda: pct(cause_shares(mc[key])["suite_run_by_script"])))
        put("NMapReport%s" % nm, safe(lambda: pct(cause_shares(mc[key])["report_like_output"])))
        put("NMapRunner%s" % nm, safe(lambda: pct(cause_shares(mc[key])["unlisted_test_runner"])))
        put("NMapRunnerN%s" % nm, safe(lambda: fmt_int(mc[key]["causes"].get("unlisted_test_runner", 0))))
        put("NMapOther%s" % nm, safe(lambda: pct(cause_shares(mc[key])["other"])))
    put("NMapObsFixSweN", safe(lambda: fmt_int(mc["obsfix_swe"]["changed"])))
    put("NMapObsFixSweShare", safe(lambda: pct(mc["obsfix_swe"]["changed_share"], 2)))
    put("NMapObsMaxDeltaSwe", safe(lambda: max_label_delta(
        [(J("baselines_swe_repo"), J("baselines_sweobs_repo")), (J("seqbase_swe_repo"), J("seqbase_sweobs_repo"))],
        [(4, None), (5, None), (None, "gru")])))
    put("NMapObsMaxDeltaAll", safe(lambda: max_label_delta(
        [(J("baselines_real_repo"), J("baselines_realobs_repo")), (J("seqbase_real_repo"), J("seqbase_realobs_repo")),
         (J("baselines_swe_repo"), J("baselines_sweobs_repo")), (J("seqbase_swe_repo"), J("seqbase_sweobs_repo"))],
        [(4, None), (5, None), (None, "gru")])))
    put("NRealMinTurns", safe(lambda: str(ra["real_runs"]["min_turns"])))
    put("NSweIssueFrac", safe(lambda: "%.0f" % (100 * swp["issue_fraction"])))
    put("NSweSnapshots", safe(lambda: fmt_int(swp["snapshots"])))
    put("NSweModelRuns", safe(lambda: fmt_int(swp["runs"])))
    put("NSweModelIssues", safe(lambda: fmt_int(swp["issues"])))
    put("NSweModelRepos", safe(lambda: fmt_int(swp["repositories"])))
    put("NSweRunsPerIssue", safe(lambda: "%.1f" % swp["runs_per_issue_mean"]))
    put("NSweResolved", safe(lambda: pct(swp["resolved_share"])))
    fc = (swp or {}).get("full_corpus", {})
    put("NSweIssues", safe(lambda: fmt_int(fc["issues"])))
    put("NSweRepos", safe(lambda: fmt_int(fc["repositories"])))
    put("NSweTurnsMean", safe(lambda: "%.1f" % fc["turns_mean"]))
    put("NSweTurnsMax", safe(lambda: str(fc["turns_max"])))
    put("NSweActions", safe(lambda: str(fc["actions_observed"])))
    put("NSweHangul", safe(lambda: pct(ra["swe_split"]["hangul_share"])))
    put("NSweSeventy", safe(lambda: pct(swp["models"]["swe-agent-llama-70b"] / swp["runs"])))
    lp = ra.get("leak_protocol", {})
    put("NLeakTest", safe(lambda: fmt_int(lp["clean"]["test"])))
    put("NLeakTestRuns", safe(lambda: fmt_int(lp["clean"]["test_runs"])))
    put("NLeakTestIssues", safe(lambda: fmt_int(lp["clean"]["test_issues"])))
    put("NLeakTestRepos", safe(lambda: fmt_int(lp["clean"]["test_repos"])))
    put("NLeakPool", safe(lambda: fmt_int(lp["run"]["pool"])))
    put("NLeakFit", safe(lambda: fmt_int(lp["clean"]["fit"])))
    ssp = ra.get("swe_split", {})
    put("NSweTest", safe(lambda: fmt_int(ssp["test"]["rows"])))
    put("NSweTestRepos", safe(lambda: fmt_int(ssp["test"]["repos"])))
    put("NSweFit", safe(lambda: fmt_int(ssp["fit"]["rows"])))
    lk = ra.get("leak_shared_test", {})

    def enc_mean(c, key="macro_f1"):
        return float(np.mean([r[key] for r in lk["encoder"][c]]))

    for c in ("Clean", "Issue", "Run", "Row"):
        put("NLeakEnc" + c, safe(lambda: f3(enc_mean(c.lower()))))
        put("NLeakEncAcc" + c, safe(lambda: pct(enc_mean(c.lower(), "accuracy"))))
        for key, nm in (("gbm", "Gbm"), ("gru", "Gru"), ("tfidf_full", "Tf")):
            put("NLeak%s%s" % (nm, c), safe(lambda: f3(lk["baselines"][key][c.lower()]["macro_f1"])))
    for model, nm in (("encoder", "Enc"), ("gbm", "Gbm"), ("gru", "Gru")):
        for c in ("Issue", "Run", "Row"):
            d = lambda: lk["deltas_vs_clean"][model][c.lower()]  # noqa: E731
            put("NLeakD%s%s" % (nm, c), safe(lambda: "%.1f" % (100 * d()["macro_f1_delta"])))
            put("NLeakD%s%sLo" % (nm, c), safe(lambda: "%.1f" % (100 * d()["macro_f1_delta_ci"][0])))
            put("NLeakD%s%sHi" % (nm, c), safe(lambda: "%.1f" % (100 * d()["macro_f1_delta_ci"][1])))
    for m, nm in (("gbm", "Gbm"), ("gru", "Gru")):
        for c in ("Clean", "Issue", "Run", "Row"):
            r = lambda: lk["encoder_minus_" + m][c.lower()]  # noqa: E731
            put("NLeakEncMinus%s%s" % (nm, c), safe(lambda: f3(r()["macro_f1_delta"])))
            put("NLeakEncMinus%s%sLo" % (nm, c), safe(lambda: f3(r()["macro_f1_delta_ci"][0])))
            put("NLeakEncMinus%s%sHi" % (nm, c), safe(lambda: f3(r()["macro_f1_delta_ci"][1])))
    # ---------------------------------------------------------------- revision: results macros
    def runsum(tag):
        path = os.path.join(common.RESULTS, "runs", tag, "summary.json")
        if not os.path.exists(path):
            path = os.path.join(common.WORK, "runs", tag, "summary.json")
        with io.open(path, encoding="utf-8") as f:
            return json.load(f)

    def bl(name, idx):
        return next(x for x in J(name)["baselines"] if x["index"] == idx)

    def sq(name, key):
        return next(x for x in J(name)["baselines"] if x.get("key") == key)

    put("NRealGbmF", safe(lambda: f3(bl("baselines_real_repo", 5)["macro_f1_mean"])))
    put("NRealGruF", safe(lambda: f3(sq("seqbase_real_repo", "gru")["macro_f1_mean"])))
    put("NRealMarkovThreeF", safe(lambda: f3(sq("seqbase_real_repo", "markov3")["macro_f1_mean"])))
    put("NSimGruF", safe(lambda: f3(sq("seqbase_sim_group", "gru")["macro_f1_mean"])))
    put("NSweGbmF", safe(lambda: f3(bl("baselines_swe_repo", 5)["macro_f1_mean"])))
    put("NSweGruF", safe(lambda: f3(sq("seqbase_swe_repo", "gru")["macro_f1_mean"])))
    put("NRealBaseLongF", safe(lambda: f3(real["base_long"]["macro_f1_mean"])))
    put("NRealBaseLongFsd", safe(lambda: f3(real["base_long"]["macro_f1_std"])))
    put("NSweBaseF", safe(lambda: f3(real["swe_base"]["macro_f1_mean"])))
    put("NLargeMinusBaseReal", safe(lambda: f3(real["large"]["macro_f1_mean"] - real["base_long"]["macro_f1_mean"])))
    put("NLargeMinusBaseSim", safe(lambda: f3(sim["large"]["macro_f1_mean"] - sim["base"]["macro_f1_mean"])))
    g = ra.get("gains", {})
    put("NRealGainGruLo", safe(lambda: f3(g["real"]["gru"]["macro_f1_delta_ci"][0])))
    put("NRealGainGruHi", safe(lambda: f3(g["real"]["gru"]["macro_f1_delta_ci"][1])))
    # long-recipe checkpoints: range of the selected epochs
    def best_epochs():
        tags = [t for t in os.listdir(os.path.join(common.RESULTS, "runs")) if "_long_" in t]
        eps = [runsum(t)["best"].get("epoch_frac") for t in tags]
        eps = [e for e in eps if e is not None]
        return "%g to %g" % (min(eps), max(eps))
    put("NLongBestEpochs", safe(best_epochs))
    ref = lambda: runsum("real_base_repo_s42")["test"]["macro_f1"]  # noqa: E731
    put("NLrSweep", safe(lambda: "$%+.1f$ and $%+.1f$" % tuple(
        100 * (runsum(t)["test"]["macro_f1"] - ref()) for t in ("real_base_repo_lr1e5_s42", "real_base_repo_lr5e5_s42"))))
    for fld, nm in (("REPO", "Repo"), ("TASK", "Task"), ("HIST", "Hist"), ("LASTOBS", "Lastobs")):
        put("NDrop" + nm, safe(lambda: "%.1f" % (100 * (ref() - runsum("real_base_drop%s_s42" % fld)["test"]["macro_f1"]))))
        # the same change read as a rise, for the fields whose removal helps
        put("NDrop%sUp" % nm, safe(lambda: "%.1f" % (100 * (runsum("real_base_drop%s_s42" % fld)["test"]["macro_f1"] - ref()))))
    fz = sim.get("freeze_vs_prune") or {}
    put("NFreezeF", safe(lambda: f3(fz["frozen"]["macro_f1"])))
    put("NPruneF", safe(lambda: f3(fz["pruned"]["macro_f1"])))
    put("NFreezePeak", safe(lambda: "%.2f" % fz["peak_gib_frozen"]))
    put("NPrunePeak", safe(lambda: "%.2f" % fz["peak_gib_pruned"]))
    cm = sim.get("coupling_matrix") or {}
    put("NVfourF", safe(lambda: f3(cm["v4"]["v4"])))
    put("NVfourPF", safe(lambda: f3(cm["v4p"]["v4p"])))
    op = ra.get("operating", {})

    def opv(tag, fn):
        return safe(lambda: fn(op[tag]))
    for tag, nm in (("real_large_repo_long_s42", "Real"), ("sim_large_long_s42", "Sim")):
        put("N%sLargeAccLong" % nm, opv(tag, lambda o: pct(o["topk"]["1"])))
        put("N%sTopThree" % nm, opv(tag, lambda o: pct(o["topk"]["3"])))
        put("N%sPrecHalf" % nm, opv(tag, lambda o: pct(o["risk_coverage_cal"]["precision"][49])))
    R = "real_large_repo_long_s42"
    tau7 = lambda o, k: [x for x in o[k] if abs(x["tau"] - 0.7) < 1e-9][0]  # noqa: E731
    put("NPrewarmFire", opv(R, lambda o: "%.1f" % tau7(o, "prewarm")["triggered_per_100"]))
    put("NPrewarmHit", opv(R, lambda o: pct(tau7(o, "prewarm")["hit_rate"])))
    put("NPrewarmWaste", opv(R, lambda o: "%.1f" % tau7(o, "prewarm")["wasted_per_100"]))
    put("NGateRecall", opv(R, lambda o: pct(tau7(o, "gate")["recall"])))
    put("NGatePrec", opv(R, lambda o: pct(tau7(o, "gate")["precision"])))
    put("NRealClassesSupported", opv(R, lambda o: str(o["classes_supported"])))
    put("NRealMacroSupported", opv(R, lambda o: f3(o["macro_f1_supported"])))
    put("NRealLargeFseed", opv(R, lambda o: f3(o["macro_f1"])))
    lint = lambda o: [x for x in o["per_class"] if x["action"] == "lint_or_typecheck"][0]  # noqa: E731
    put("NRealLintSupport", opv(R, lambda o: str(lint(o)["support"])))
    put("NRealLintCI", opv(R, lambda o: "%s to %s" % (f3(lint(o)["f1_ci"][0]), f3(lint(o)["f1_ci"][1]))))
    rsv = ra.get("resolved_split", {})
    put("NResolvedF", safe(lambda: f3(rsv["resolved"]["macro_f1"])))
    put("NUnresolvedF", safe(lambda: f3(rsv["unresolved"]["macro_f1"])))
    salts = [x for x in ra.get("salts", []) if "encoder_macro_f1" in x]
    put("NSaltMinF", safe(lambda: f3(min(x["encoder_macro_f1"] for x in salts))))
    put("NSaltMaxF", safe(lambda: f3(max(x["encoder_macro_f1"] for x in salts))))
    put("NSaltMinLead", safe(lambda: f3(min(x["encoder_macro_f1"] - x["gbm_macro_f1"] for x in salts))))
    nn = ra.get("nn_analysis", {})
    put("NNnSiblingClean", safe(lambda: pct(nn["clean"]["sibling_share"])))
    put("NNnSiblingRun", safe(lambda: pct(nn["run"]["sibling_share"])))
    put("NNnSimClean", safe(lambda: "%.2f" % nn["clean"]["sim_mean"]))
    put("NNnSimRun", safe(lambda: "%.2f" % nn["run"]["sim_mean"]))
    put("NNnKnnLoss", safe(lambda: "%.1f" % (100 * (lk["baselines"]["knn"]["clean"]["macro_f1"]
                                                     - lk["baselines"]["knn"]["run"]["macro_f1"]))))
    put("NNnGbmAccLow", safe(lambda: f3(nn_bin_extremes(nn["run"]["bins"], "gbm_acc")[0]["gbm_acc"])))
    put("NNnGbmAccHigh", safe(lambda: f3(nn_bin_extremes(nn["run"]["bins"], "gbm_acc")[1]["gbm_acc"])))
    put("NNnHighSimLo", safe(lambda: "%.2f" % nn_bin_extremes(nn["run"]["bins"], "gbm_acc")[1]["lo"]))
    put("NNnGbmAccClean", safe(lambda: f3(lk["baselines"]["gbm"]["clean"]["accuracy"])))
    put("NNnKnnAccHigh", safe(lambda: f3(nn_bin_extremes(nn["run"]["bins"], "knn_acc")[1]["knn_acc"])))
    put("NMapAltMaxDelta", safe(lambda: max_label_delta(
        [(J("baselines_real_%s" % sp), J("baselines_realalt_%s" % sp)) for sp in ("repo", "traj")],
        [(4, None), (5, None)])))
    put("NMapObsMaxDelta", safe(lambda: max_label_delta(
        [(J("baselines_real_repo"), J("baselines_realobs_repo")), (J("seqbase_real_repo"), J("seqbase_realobs_repo"))],
        [(4, None), (5, None), (None, "gru")])))
    for prefix, nm in (("sim_large_v1", "Sim"), ("real_large_repo", "Real")):
        put("N%sLargeOrigF" % nm, safe(lambda: f3(seed_spread(orig_runs(prefix))["macro_f1_mean"])))
        put("N%sLargeOrigSd" % nm, safe(lambda: f3(seed_spread(orig_runs(prefix))["macro_f1_sd"])))
    lks = ra.get("leak_shared_test_swe", {})
    put("NSweLeakTest", safe(lambda: fmt_int(lks["n_test"])))
    for model, nm in (("encoder", "Enc"), ("gbm", "Gbm"), ("gru", "Gru")):
        dl = lambda: lks["deltas_vs_clean"][model]["run"]  # noqa: E731
        put("NSweLeakD%sRun" % nm, safe(lambda: "%.1f" % (100 * dl()["macro_f1_delta"])))
        put("NSweLeakD%sRunLo" % nm, safe(lambda: "%.1f" % (100 * dl()["macro_f1_delta_ci"][0])))
        put("NSweLeakD%sRunHi" % nm, safe(lambda: "%.1f" % (100 * dl()["macro_f1_delta_ci"][1])))
    for c in ("Clean", "Run"):
        put("NSweLeakEncMinusGru" + c, safe(lambda: f3(lks["encoder_minus_gru"][c.lower()]["macro_f1_delta"])))
    for shots, nm in (("0shot", "Zero"), ("5shot", "Five")):
        for c, cn in (("real", "Real"), ("sim", "Sim")):
            put("NLlm%s%sF" % (nm, cn), safe(lambda: f3(J("llm_" + c)["settings"][shots]["macro_f1"])))
    put("NLlmLatMs", safe(lambda: "%.0f" % J("llm_real")["settings"]["0shot"]["latency_ms_median"]))
    put("NLlmLatFiveMs", safe(lambda: fmt_int(round(J("llm_real")["settings"]["5shot"]["latency_ms_median"]))))
    # operating-point table
    rows = []

    def both(label, fn):
        cells = [safe(lambda: fn(op[t])) for t in ("sim_large_long_s42", "real_large_repo_long_s42")]
        rows.append("%s & %s & %s \\\\" % (label, cells[0], cells[1]))
    both("Accuracy, full coverage (\\%)", lambda o: pct(o["topk"]["1"]))
    both("Accuracy, top 50\\% by confidence (\\%)", lambda o: pct(o["risk_coverage_cal"]["precision"][49]))
    both("Accuracy, top 25\\% by confidence (\\%)", lambda o: pct(o["risk_coverage_cal"]["precision"][24]))
    both("Top-2 accuracy (\\%)", lambda o: pct(o["topk"]["2"]))
    both("Top-3 accuracy (\\%)", lambda o: pct(o["topk"]["3"]))
    both("AURC", lambda o: f3(o["risk_coverage_cal"]["aurc"]))
    both("ECE, raw / scaled", lambda o: "%s / %s" % (f3(o["ece_raw"]), f3(o["ece_cal"])))
    both("Pre-warming: fired per 100", lambda o: "%.1f" % tau7(o, "prewarm")["triggered_per_100"])
    both("Pre-warming: hit rate (\\%)", lambda o: pct(tau7(o, "prewarm")["hit_rate"]))
    both("Pre-warming: wasted per 100", lambda o: "%.1f" % tau7(o, "prewarm")["wasted_per_100"])
    both("Gate: recall / precision (\\%)", lambda o: "%s / %s" % (pct(tau7(o, "gate")["recall"]),
                                                                   pct(tau7(o, "gate")["precision"])))
    write_snippet("tab_operating", "\n".join(rows) + "\n")

    rl = ra.get("llm", {})
    put("NLlmEncSimF", safe(lambda: f3(rl["sim"]["encoder"]["macro_f1"])))
    put("NLlmEncRealF", safe(lambda: f3(rl["real"]["encoder"]["macro_f1"])))
    for c, cn in (("real", "Real"), ("sim", "Sim")):
        # paired gain of the encoder over the five-shot model, cluster bootstrap on the sample
        g = lambda: rl[c]["settings"]["5shot"]["encoder_minus_llm"]  # noqa: E731
        put("NLlmGain%sLo" % cn, safe(lambda: f3(g()["macro_f1_delta_ci"][0])))
        put("NLlmGain%sHi" % cn, safe(lambda: f3(g()["macro_f1_delta_ci"][1])))
    llm = J("llm_real")
    put("NLlmN", safe(lambda: fmt_int(len(llm["ids"]))) if llm else "XX")

    write_tables(pn, bs, lr, rp, lat)

    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("%% Generated by experiments/make_numbers.py; do not edit by hand.\n")
        for k in sorted(macros):
            v = macro_text(macros[k])
            f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
    missing = sorted(k for k, v in macros.items() if v == "XX")
    print("wrote %d macros to %s; %d still XX: %s" % (len(macros), OUT, len(missing), ", ".join(missing)))


if __name__ == "__main__":
    main()

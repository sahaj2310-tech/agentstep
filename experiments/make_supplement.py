"""Write the supplementary material that accompanies the article.

Two files go to Paper/Supplementary/:
  AgentStep_IEEE_Access_Supplementary.pdf  a document in the IEEE Access layout with the details the article
                                           summarizes: every encoder run, per-seed and per-action results,
                                           all baselines under every split, split sizes, label shares, the
                                           action mapping, label recovery on real logs, and the pruning check;
  AgentStep_IEEE_Access_Code.zip           the code package that Section V-D of the article describes.

Every value in the document is read from experiments/results/, the files the article is built from, and
the document loads the article's own numbers.tex, so the two cannot disagree.

Usage: python experiments/make_supplement.py   (after build_paper.py)
"""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
PAPER = os.path.join(REPO, "Paper", "IEEE_Access")
OUTDIR = os.path.join(REPO, "Paper", "Supplementary")
PDF_NAME = "AgentStep_IEEE_Access_Supplementary.pdf"
ZIP_NAME = "AgentStep_IEEE_Access_Code.zip"
sys.path.insert(0, HERE)
import common  # noqa: E402

BASELINE_LABELS = ["Majority class", "Class-prior sampling", "First-order Markov on last action",
                   "TF-IDF on request text, logistic regression", "TF-IDF on full state, logistic regression",
                   "History features and text, boosted trees"]
PHASE = {"gather": "Gather", "modify": "Modify", "execute": "Execute", "dialogue": "Dialogue"}


def zip_tex():
    """The package name in typewriter type, breakable after each underscore."""
    return r"\texttt{%s}" % ZIP_NAME.replace("_", r"\_\allowbreak ")


def J(name):
    with io.open(os.path.join(RES, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def Jopt(name):
    try:
        return J(name)
    except FileNotFoundError:
        return None


def run(tag):
    with io.open(os.path.join(RES, "runs", tag, "summary.json"), encoding="utf-8") as f:
        return json.load(f)


def runopt(tag):
    try:
        return run(tag)
    except FileNotFoundError:
        return None


_ART = {}


def art(label):
    """Number of a section, table, or figure of the article, from its aux file."""
    if not _ART:
        from make_response import load_labels
        _ART.update(load_labels(os.path.join(PAPER, "main.aux")))
    return _ART.get(label, "??")


def n(x):
    return "{:,}".format(int(x)).replace(",", "{,}")


def f3(x):
    return "%.3f" % x


def p1(x):
    return "%.1f" % (100 * x)


def share(x):
    v = 100 * x
    if v == 0:
        return "0"
    if v < 0.01:
        return "$<$0.01"
    return "%.2f" % v if v < 0.1 else "%.1f" % v


LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                 "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def latex_escape(s):
    return "".join(LATEX_SPECIAL.get(ch, ch) for ch in str(s))


def tt(s):
    return r"\texttt{%s}" % s.replace("_", r"\_")


def table(label, caption, spec, header, rows, wide=True, note=None, size=None):
    # a document made mostly of tables flows best with every table across both columns
    env = "table*"
    out = [r"\begin{%s}[!t]" % env, r"\caption{%s}" % caption, r"\label{%s}" % label, r"\centering"]
    if size:
        out.append("\\" + size)
    out += [r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.15}", r"\begin{tabular}{%s}" % spec,
            r"\hline"]
    out += header + [r"\hline"] + rows + [r"\hline", r"\end{tabular}"]
    if note:
        out += [r"\vspace{2pt}", "", r"\footnotesize{%s}" % note]
    out.append(r"\end{%s}" % env)
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ tables
def t_code():
    rows = [
        ("README.md", "data sources, environment, and the order in which to run the scripts"),
        ("common.py", "action set, phase grouping, grouped splits, metrics, cluster bootstrap"),
        ("REPRODUCE.md", "every stage in order, with its command, inputs, outputs, and run time"),
        ("requirements.txt", "pinned versions of every Python package"),
        ("corpus\\_profile.py", "profile of the simulated benchmark (Section %s)" % art("sec:sim")),
        ("real\\_corpus.py", "action mapping and snapshots for the OpenHands trajectories (Section %s)"
         % art("sec:real")),
        ("real\\_split\\_stats.py", "sizes of the repository, issue, run, and row splits"),
        ("swe\\_agent\\_recovery.py", "label recovery on the SWE-agent trajectories"),
        ("swe\\_agent\\_corpus.py", "snapshots and profile of the SWE-agent trajectories (Section %s)"
         % art("sec:swe")),
        ("mapping\\_sample.py, mapping\\_check.py", "validation of the action mapping against tool outputs "
         "(Section %s)" % art("sec:real")),
        ("label\\_recovery.py", "structural label rule, test-set audit, release audit (Sections %s, %s)"
         % (art("sec:recovery"), art("sec:audit"))),
        ("leak\\_split.py", "shared test set and leakage conditions (Section %s)" % art("sec:leakproto")),
        ("baselines.py, seq\\_baselines.py", "the lexical, tree, sequence, and neighbor baselines "
         "(Section %s)" % art("sec:baselines")),
        ("llm\\_baseline.py", "the generative forecaster with latency (Section %s)" % art("sec:baselines")),
        ("run\\_cpu\\_baselines.sh", "every baseline run on every split, condition, and salt"),
        ("train\\_encoder.py", "encoder fine-tuning with vocabulary pruning (Sections %s, %s)"
         % (art("sec:encoder"), art("sec:pruning"))),
        ("run\\_queue.sh", "every encoder run with its arguments"),
        ("pruning\\_check.py", "double-precision check of pruning exactness"),
        ("latency.py", "forecast latency on the GPU and the CPU"),
        ("analyze.py, revision\\_analysis.py", "seed tables, bootstrap intervals, errors, calibration, "
         "leakage on the shared test set, operating curves, trace replay, support"),
        ("figures.py", "the figures of the article"),
        ("make\\_numbers.py", "the numbers and tables quoted in the article"),
        ("collect\\_runs.py", "copies each run's configuration and log into results/runs/"),
        ("make\\_refs.py, build\\_paper.py", "reference list and manuscript build with format checks"),
        ("make\\_docx.py, make\\_supplement.py", "Word version and this supplementary document"),
        ("tests/", "automated tests of the split logic, leakage conditions, baselines, and analyses"),
        ("results/", "outputs of every script (JSON)"),
        ("results/runs/\\textit{run}/", "summary.json (arguments, versions, split sizes, scores) and train.log"),
    ]
    body = [r"\texttt{%s} & %s \\" % (a, b) for a, b in rows]
    return table("tab:code", "Contents of the code package %s." % zip_tex(),
                 "|l|p{11.2cm}|", [r"\textbf{File} & \textbf{Purpose} \\"], body, wide=True)


def t_recipe(s_base, s_large):
    rows = [
        ("Pretrained model", "XLM-RoBERTa base", "XLM-RoBERTa large"),
        ("Layers, hidden width, attention heads", "12, 768, 12", "24, 1,024, 16"),
        ("Optimizer", "AdamW (0.9, 0.999, $\\epsilon = 10^{-8}$)", "AdamW (0.9, 0.999, $\\epsilon = 10^{-8}$)"),
        ("Peak learning rate", "$%s$" % fmt_lr(s_base["args"]["lr"]), "$%s$" % fmt_lr(s_large["args"]["lr"])),
        ("Schedule", "linear warmup over %d\\%%, linear decay" % round(100 * s_base["args"]["warmup"]),
         "linear warmup over %d\\%%, linear decay" % round(100 * s_large["args"]["warmup"])),
        ("Weight decay", "%.2f (not on biases or layer norms)" % s_base["args"]["weight_decay"],
         "%.2f (not on biases or layer norms)" % s_large["args"]["weight_decay"]),
        ("Batch size, gradient clipping", "%d, 1.0" % s_base["args"]["batch"], "%d, 1.0" % s_large["args"]["batch"]),
        ("Precision", "bfloat16 autocast", "bfloat16 autocast"),
        ("Input length (subwords)", "384 (v1, v2); 512 (v3, v4, real)", "384 (simulated); 512 (real)"),
        ("Epochs, at most", str(s_base["args"]["epochs"]), str(s_large["args"]["epochs"])),
        ("Validation", "twice per epoch", "twice per epoch"),
        ("Early stopping", "after %d evaluations without gain" % s_base["args"].get("patience", 3),
         "after %d evaluations without gain" % s_large["args"].get("patience", 2)),
        ("Model selection", "best validation macro-F1", "best validation macro-F1"),
        ("Vocabulary", "pruned to the fitting split", "pruned to the fitting split"),
    ]
    body = ["%s & %s & %s \\\\" % r for r in rows]
    return table("tab:recipe", "Fine-tuning recipe of the two encoders.", "|l|l|l|",
                 [r"\textbf{Setting} & \textbf{Base} & \textbf{Large} \\"], body, wide=True)


def fmt_lr(x):
    m, e = ("%.0e" % x).split("e")
    return r"%s \times 10^{%d}" % (m, int(e))


def t_baselines_settings(bs):
    seeds = {b["index"]: len(b["runs"]) for b in bs["baselines"]}
    rows = [
        (0, "always the most frequent action of the fitting split"),
        (1, "samples from the class prior of the fitting split"),
        (2, "most frequent successor of the last action"),
        (3, "character 2- to 4-grams within words (at least 3 occurrences, at most 200{,}000 features, "
            "sublinear term frequency); logistic regression, $C = 4$"),
        (4, "the same features over the full serialized state"),
        (5, "history features and a 128-dimensional truncated SVD of word 1- and 2-gram TF-IDF (at most "
            "60{,}000 features); XGBoost with 400 trees of depth 7, learning rate 0.12, row and column "
            "subsampling 0.85 and 0.75, L2 penalty 1.5"),
    ]
    body = ["%s & %s & %d \\\\" % (BASELINE_LABELS[i], d, seeds.get(i, 1)) for i, d in rows]
    return table("tab:baselines", "Baseline models and their settings.", "|p{3.6cm}|p{11.2cm}|c|",
                 [r"\textbf{Baseline} & \textbf{Features and model} & \textbf{Seeds} \\"], body, wide=True,
                 note="On the simulated benchmark the boosted trees also receive the session metadata and "
                      "prompt features described in Section %s of the article." % art("sec:baselines"))


def run_order():
    """Every encoder run with a summary in results/runs, grouped by corpus, model, and recipe."""
    tags = sorted(t for t in os.listdir(os.path.join(RES, "runs"))
                  if os.path.exists(os.path.join(RES, "runs", t, "summary.json")) and not t.startswith("smoke"))
    key = lambda t: (0 if t.startswith("sim") else 1 if t.startswith("real") else 2,  # noqa: E731
                     0 if "_long" in t else 1, 0 if "large" in t else 1, t)
    return sorted(tags, key=key)


SPLIT = {("sim", "group"): "Session", ("sim", "row"): "Row", ("real", "repo"): "Repository",
         ("real", "instance"): "Issue", ("real", "traj"): "Run", ("real", "row"): "Row",
         ("real", "leak_issue"): "Issue leak", ("real", "leak_run"): "Run leak", ("real", "leak_row"): "Row leak"}


def t_runs():
    body = []
    for tag in run_order():
        s = run(tag)
        a = s["args"]
        corpus = a["corpus"]
        name = "Simulated" if corpus == "sim" else "SWE-agent" if "swe" in a.get("real_path", "") else "OpenHands"
        best = s["best"].get("epoch_frac", s["best"].get("epoch"))
        vocab = "frozen" if a.get("freeze_emb") else "pruned" if a["prune"] else "full"
        body.append(" & ".join([
            tt(tag), "Large" if "large" in a["model"] else "Base", name,
            SPLIT.get((corpus, a["split"]), a["split"]), a["scheme"] if corpus == "sim" else "r1", str(a["seed"]),
            vocab, str(a["max_len"]), "%g/%d" % (best, a["epochs"]),
            p1(s["test"]["accuracy"]), f3(s["test"]["macro_f1"]), "%d" % round(s["wall_seconds"] / 60)]) + r" \\")
    return table("tab:runs", "Every encoder run: configuration and test scores.",
                 "|l|l|l|l|c|c|l|c|c|r|r|r|",
                 [r"\textbf{Run} & \textbf{Model} & \textbf{Corpus} & \textbf{Split} & \textbf{Scheme} & "
                  r"\textbf{Seed} & \textbf{Vocab.} & \textbf{Len.} & \textbf{Best ep.} & \textbf{Acc. (\%)} & "
                  r"\textbf{Macro-F1} & \textbf{Min.} \\"], body, wide=True,
                 note="Scores on the test side of each run's own split; runs on a leak condition are scored on "
                      "the shared test set. Runs named \\texttt{long} use the schedule of Table~\\ref{tab:recipe}; "
                      "the others train for a fixed three epochs (two for the large model on real data). Len.: "
                      "input length in subwords. Best ep.: selected epoch out of the most allowed. Min.: "
                      "wall-clock training time on one NVIDIA GeForce RTX 3060. The run name is the folder in "
                      "\\texttt{results/runs/}.")


def fixed_schedule_block(prefix):
    """Three seeds of a large encoder under the fixed schedule, in the shape of a seed table."""
    runs = [runopt("%s_s%d" % (prefix, s)) for s in (42, 43, 44)]
    if any(r is None for r in runs):
        return None
    f = [r["test"]["macro_f1"] for r in runs]
    a = [r["test"]["accuracy"] for r in runs]
    return {"n_seeds": 3, "macro_f1s": f, "accuracies": a,
            "macro_f1_mean": float(np.mean(f)), "macro_f1_std": float(np.std(f)),
            "accuracy_mean": float(np.mean(a)), "accuracy_std": float(np.std(a))}


def t_seeds(pn):
    sim, real = pn["sim"], pn["real"]
    blocks = [("Simulated, session split, base", sim.get("base")),
              ("Simulated, session split, large$^{*}$", fixed_schedule_block("sim_large_v1")),
              ("OpenHands, repository split, base", real.get("base_long")),
              ("OpenHands, repository split, large$^{*}$", fixed_schedule_block("real_large_repo")),
              ("SWE-agent, repository split, base", real.get("swe_base"))]
    body = []
    for name, b in blocks:
        if not b or b["n_seeds"] != 3:
            body.append(name + " & " + " & ".join(["XX"] * 8) + r" \\")
            continue
        f = [f3(v) for v in b["macro_f1s"]] + [r"%s $\pm$ %s" % (f3(b["macro_f1_mean"]), f3(b["macro_f1_std"]))]
        a = [p1(v) for v in b["accuracies"]] + [r"%s $\pm$ %s" % (p1(b["accuracy_mean"]), p1(b["accuracy_std"]))]
        body.append(name + " & " + " & ".join(f + a) + r" \\")
    return table("tab:seeds", "Per-seed test scores of the encoders trained with three seeds.",
                 "|l|r|r|r|r|r|r|r|r|",
                 [r"\multirow{2}{*}{\textbf{Configuration}} & \multicolumn{4}{c|}{\textbf{Macro-F1}} & "
                  r"\multicolumn{4}{c|}{\textbf{Accuracy (\%)}} \\", r"\cline{2-9}",
                  r" & \textbf{42} & \textbf{43} & \textbf{44} & \textbf{Mean} & \textbf{42} & \textbf{43} & "
                  r"\textbf{44} & \textbf{Mean} \\"], body, wide=True,
                 note=r"Mean $\pm$ standard deviation over the three seeds, as reported in Table %s of the article. "
                      r"$^{*}$Fixed schedule of three epochs (two on OpenHands); with early stopping, the large "
                      r"encoders of Table %s are trained with seed 42." % (art("tab:main"), art("tab:main")))


SPLITS = [("baselines_sim_group", "Sess."), ("baselines_sim_row", "Row"), ("baselines_real_repo", "Repo."),
          ("baselines_real_instance", "Issue"), ("baselines_real_traj", "Run"), ("baselines_real_row", "Row")]


def t_splits_scores(pn, key, caption, label, scale):
    files = [J(f) for f, _ in SPLITS]
    body = []
    for i, name in enumerate(BASELINE_LABELS):
        vals = []
        for fj in files:
            b = next(x for x in fj["baselines"] if x["index"] == i)
            v = b[key + "_mean"]
            vals.append(p1(v) if scale else f3(v))
        body.append(name + " & " + " & ".join(vals) + r" \\")
    enc = [pn["sim"]["leakage"]["encoder_base"]["group"], pn["sim"]["leakage"]["encoder_base"]["row"]] + \
          [pn["real"]["base"][s] for s in ("repo", "instance", "traj", "row")]
    body.append(r"XLM-RoBERTa base (seed 42) & " + " & ".join(p1(e[key]) if scale else f3(e[key]) for e in enc)
                + r" \\")
    return table(label, caption, "|l|r|r|r|r|r|r|",
                 [r"\multirow{2}{*}{\textbf{Model}} & \multicolumn{2}{c|}{\textbf{Simulated}} & "
                  r"\multicolumn{4}{c|}{\textbf{Real}} \\", r"\cline{2-7}",
                  " & " + " & ".join(r"\textbf{%s}" % s for _, s in SPLITS) + r" \\"], body, wide=True,
                 note="Each model is trained and scored on the split in its column. Sess.: session-disjoint; "
                      "Repo.: repository-disjoint. Stochastic baselines are averaged over their seeds.")


def t_per_action(pn):
    sim, real = pn["sim"], pn["real"]
    body = []
    for g, acts in common.GROUPS.items():
        for a in acts:
            cells = [tt(a), PHASE[g]]
            for blk in (sim, real):
                sup = blk["support"].get(a, 0)
                cells += [n(sup), f3(blk["per_class_f1"][a]) if sup else "n/a"]
            body.append(" & ".join(cells) + r" \\")
    return table("tab:peraction", "Per-action test results of the large encoder (seed 42).", "|l|l|r|r|r|r|",
                 [r"\multirow{2}{*}{\textbf{Action}} & \multirow{2}{*}{\textbf{Phase}} & "
                  r"\multicolumn{2}{c|}{\textbf{Simulated}} & \multicolumn{2}{c|}{\textbf{Real}} \\",
                  r"\cline{3-6}", r" & & \textbf{Support} & \textbf{F1} & \textbf{Support} & \textbf{F1} \\"],
                 body, note="Support: test snapshots whose next action is the given action. n/a: the action does "
                            "not occur on that test side.")


def t_split_sizes():
    rs = J("real_split")
    rows = []
    for tag, name in (("sim_large_v1_s42", "Simulated, session-disjoint"), ("sim_base_row_s42", "Simulated, row-level")):
        r = run(tag)["rows"]
        rows.append("%s & %s & %s & %s \\\\" % (name, n(r["fit"]), n(r["val"]), n(r["test"])))
    for key, name in (("repo", "Real, repository-disjoint"), ("instance", "Real, issue-disjoint"),
                      ("traj", "Real, run-disjoint"), ("row", "Real, row-level")):
        sp = rs["splits"][key]
        rows.append("%s & %s & %s & %s \\\\" % (name, n(sp["fit"]["rows"]), n(sp["val"]["rows"]),
                                                  n(sp["test"]["rows"])))
    return table("tab:splitsizes", "Snapshots on each side of every split.", "|l|r|r|r|",
                 [r"\textbf{Split} & \textbf{Fitting} & \textbf{Validation} & \textbf{Test} \\"], rows,
                 note="Grouped splits assign whole groups to a side by a salted SHA-256 hash of the group key "
                      "(Section V-A of the article); row-level splits assign single snapshots.")


def t_label_shares():
    cp, rp, rs, sw = J("corpus_profile"), J("real_profile"), J("real_split"), J("swe_agent_recovery")
    body = []
    for a in [x for acts in common.GROUPS.values() for x in acts]:
        body.append(" & ".join([tt(a), share(cp["label_share"].get(a, 0)),
                                share(rp["label_distribution"].get(a, 0) / rp["turns_total"]),
                                share(rs["label_share"].get(a, 0)),
                                share(sw["label_distribution"].get(a, 0) / sw["turns"])]) + r" \\")
    return table("tab:shares", "Label shares (\\%) in every corpus.", "|l|r|r|r|r|",
                 [r"\textbf{Action} & \textbf{Sim.} & \textbf{OH all} & \textbf{OH set} & \textbf{SWE} \\"], body,
                 note="Sim.: all %s labeled snapshots of the simulated benchmark. OH all: all %s assistant turns "
                      "of the OpenHands runs. OH set: the %s OpenHands snapshots used for modeling. SWE: all %s "
                      "assistant turns of the SWE-agent runs." % (
                          n(cp["rows"]), n(rp["turns_total"]), n(rs["snapshots"]), n(sw["turns"])))


def t_mapping():
    rows = [
        (r"\texttt{str\_replace\_editor view} of a file", tt("read_file")),
        (r"\texttt{str\_replace\_editor view} of a directory", tt("list_directory")),
        (r"\texttt{str\_replace\_editor create}", tt("write_file")),
        (r"\texttt{str\_replace\_editor str\_replace}, \texttt{insert}, \texttt{undo\_edit}", tt("edit_file")),
        (r"\texttt{think}, \texttt{task\_tracker}", tt("plan_task")),
        (r"\texttt{finish}", tt("respond_only")),
        (r"\textit{Shell commands} (\texttt{execute\_bash}), in this order of precedence:", ""),
        (r"\quad test runners (\texttt{pytest}, \texttt{python -m unittest}, \texttt{tox}, \texttt{nox}, "
         r"\texttt{manage.py test}, \texttt{npm test}, \texttt{go test}, \texttt{cargo test}, \texttt{make test}, "
         r"\texttt{jest}, \texttt{mocha}, \texttt{phpunit}, \texttt{rspec}, \texttt{vitest}, \texttt{ctest})",
         tt("run_tests")),
        (r"\quad linters and type checkers (\texttt{flake8}, \texttt{pylint}, \texttt{mypy}, \texttt{ruff}, "
         r"\texttt{black}, \texttt{isort}, \texttt{pyflakes}, \texttt{pycodestyle}, \texttt{pyright}, "
         r"\texttt{eslint}, \texttt{tsc}, \texttt{shellcheck}, \texttt{pydocstyle}, \texttt{bandit}, "
         r"\texttt{python -m py\_compile})", tt("lint_or_typecheck")),
        (r"\quad \texttt{grep}, \texttt{egrep}, \texttt{fgrep}, \texttt{rg}, \texttt{ag}, \texttt{ack}, "
         r"\texttt{git grep}", tt("grep_search")),
        (r"\quad \texttt{find}, \texttt{fd}, \texttt{locate}", tt("glob_pattern")),
        (r"\quad \texttt{ls}, \texttt{tree}, \texttt{du}, \texttt{dir}", tt("list_directory")),
        (r"\quad \texttt{git apply}, \texttt{patch}", tt("apply_patch")),
        (r"\quad \texttt{sed -i}; \texttt{cat}, \texttt{echo}, \texttt{printf}, or \texttt{tee} appending to a "
         r"file", tt("edit_file")),
        (r"\quad \texttt{cat}, \texttt{echo}, \texttt{printf}, or \texttt{tee} writing a file", tt("write_file")),
        (r"\quad \texttt{cat}, \texttt{head}, \texttt{tail}, \texttt{less}, \texttt{more}, \texttt{nl}, "
         r"\texttt{sed}, \texttt{awk}, \texttt{bat}, \texttt{wc}, \texttt{xxd}, \texttt{od}", tt("read_file")),
        (r"\quad any other command", tt("run_bash")),
        (r"\textit{SWE-agent commands} (last fenced block of the turn):", ""),
        (r"\quad \texttt{open}, \texttt{goto}, \texttt{scroll\_up}, \texttt{scroll\_down}", tt("read_file")),
        (r"\quad \texttt{search\_dir}, \texttt{search\_file}", tt("grep_search")),
        (r"\quad \texttt{find\_file}", tt("glob_pattern")),
        (r"\quad \texttt{edit}", tt("edit_file")),
        (r"\quad \texttt{create}", tt("write_file")),
        (r"\quad \texttt{submit}", tt("respond_only")),
        (r"\quad any other command", "shell rules above"),
    ]
    body = ["%s & %s \\\\" % r for r in rows]
    return table("tab:mapping", "Rules that map logged tool calls onto the action set.", "|p{12.6cm}|l|",
                 [r"\textbf{Logged call} & \textbf{Action} \\"], body, wide=True,
                 note="For shell commands, the first command after navigation (\\texttt{cd}, \\texttt{export}, "
                      "\\texttt{source}) and prefixes (\\texttt{timeout}, \\texttt{env}, \\texttt{sudo}, "
                      "\\texttt{time}, \\texttt{nohup}, variable assignments) decides the action. Any other tool "
                      "maps to \\texttt{run\\_bash}.")


def t_recovery():
    rp, sw = J("real_profile"), J("swe_agent_recovery")
    body = []
    for name, d, runs, turns in (("OpenHands", rp, rp["trajectories"], rp["turns_total"]),
                                 ("SWE-agent", sw, sw["trajectories"], sw["turns"])):
        for mode, label in (("raw", "as released"), ("per_turn", "one entry per turn")):
            r = d["recovery"][mode]
            body.append(" & ".join([name, n(runs), n(turns), label, n(r["resolved"]), n(r["correct"]),
                                    "%.3f" % (100 * r["precision"]), "%.1f" % (100 * r["coverage"])]) + r" \\")
    return table("tab:recovery", "Structural label recovery on real agent logs.", "|l|r|r|l|r|r|r|r|",
                 [r"\textbf{Corpus} & \textbf{Runs} & \textbf{Turns} & \textbf{Logging} & \textbf{Resolved} & "
                  r"\textbf{Correct} & \textbf{Precision (\%)} & \textbf{Coverage (\%)} \\"], body, wide=True,
                 note="Turns: assistant turns. As released: a text-only turn writes nothing into the history, as "
                      "in the simulated benchmark. One entry per turn: every turn is logged.")


def t_memory(lat):
    b_pruned, b_full, l_pruned = run("sim_base_v1_s42"), run("sim_base_v1_s42_full"), run("sim_large_v1_s42")
    rows = [
        ("Parameters, large model (millions)", "%.1f" % (lat["params_pruned"] / 1e6), "%.1f" % (lat["params_full"] / 1e6)),
        ("Half-precision weights, large model (MB)", "%.1f" % lat["fp16_mb_pruned"], "%.1f" % lat["fp16_mb_full"]),
        ("Peak GPU memory at inference, large model (MB)", "%.1f" % lat["peak_gpu_mb_pruned"],
         "%.1f" % lat["peak_gpu_mb_full"]),
        ("Peak GPU memory in training, base model (GiB)", "%.1f" % b_pruned["peak_gpu_gib"],
         "%.1f" % b_full["peak_gpu_gib"]),
        ("Peak GPU memory in training, large model (GiB)", "%.1f" % l_pruned["peak_gpu_gib"], "not trained"),
    ]
    body = ["%s & %s & %s \\\\" % r for r in rows]
    return table("tab:memory", "Model size and memory with the pruned and the full vocabulary.", "|l|r|r|",
                 [r"\textbf{Quantity} & \textbf{Pruned} & \textbf{Full} \\"], body,
                 note="Measured on one NVIDIA GeForce RTX 3060 with 12 GB of memory.")


def t_check(pc):
    rows = [("Model", pc["model"]), ("Precision", "double (float64)"), ("Optimizer updates", str(pc["steps"])),
            ("Batch size", str(pc["batch"])), ("In-vocabulary test snapshots", str(pc["test_snapshots"])),
            ("Largest absolute logit difference", "%g" % pc["max_abs_logit_diff"]),
            ("Argmax agreement (\\%)", "%.1f" % (100 * pc["argmax_agreement"]))]
    body = ["%s & %s \\\\" % r for r in rows]
    return table("tab:check", "Pruning equivalence check (Section VI-D of the article).", "|l|p{3.5cm}|",
                 [r"\textbf{Setting} & \textbf{Value} \\"], body,
                 note="The pruned and the unpruned model start from the same random stream and see the same "
                      "batches.")



XX = "XX"
CONDS = (("clean", "Clean"), ("issue", "Issue leak"), ("run", "Run leak"), ("row", "Row leak"))


def t_seq_settings():
    rows = [
        ("Second- and third-order Markov", "most frequent successor of the last two or three actions, backing "
         "off to shorter contexts and to the majority action when a context is unseen", "1"),
        ("LSTM next-activity model", "one-hot action and outcome tags of the last 12 turns with position and "
         "turn features; two LSTM layers of 100 units", "3"),
        ("GRU over action history", "embedded action and outcome tokens of the last 12 turns; one GRU layer "
         "of 128 units", "3"),
        ("Transformer over action history", "the same tokens; two encoder layers of width 64, four heads, "
         "learned positions", "3"),
        ("Neural sequence training", "AdamW, learning rate $10^{-3}$, batch 256, at most 30 epochs, stopped "
         "after 3 epochs without a gain in validation macro-F1", ""),
        ("Nearest neighbors", "five nearest fitting snapshots by cosine similarity of word TF-IDF features of "
         "the full state; majority vote", "1"),
        ("Generative forecaster", "Qwen2.5-Coder-7B-Instruct, 4-bit NF4 weights with bfloat16 compute; the "
         "snapshot and the 14 actions as options A to N; forecast = option letter with the highest next-token "
         "probability; zero-shot or five examples from the fitting side, one per frequent action", "1"),
    ]
    body = ["%s & %s & %s \\\\" % r for r in rows]
    return table("tab:seqsettings", "Sequence, neighbor, and generative baselines and their settings.",
                 "|p{3.6cm}|p{11.2cm}|c|", [r"\textbf{Baseline} & \textbf{Features and model} & \textbf{Seeds} \\"],
                 body, wide=True)


def t_leak_seeds(ra):
    lk = ra.get("leak_shared_test", {})
    body = []
    for seed in (42, 43, 44):
        cells = []
        for c, _ in CONDS:
            r = [x for x in lk.get("encoder", {}).get(c, []) if x["seed"] == seed]
            cells += [p1(r[0]["accuracy"]), f3(r[0]["macro_f1"])] if r else [XX, XX]
        body.append("XLM-RoBERTa base, seed %d & " % seed + " & ".join(cells) + r" \\")
    names = (("gru", "GRU over action history"), ("gbm", "Boosted trees"), ("tfidf_full", "TF-IDF, full state"),
             ("knn", "Nearest neighbors, TF-IDF"), ("markov", "First-order Markov"))
    for key, label in names:
        b = lk.get("baselines", {}).get(key, {})
        cells = []
        for c, _ in CONDS:
            cells += [p1(b[c]["accuracy"]), f3(b[c]["macro_f1"])] if c in b else [XX, XX]
        body.append(label + " & " + " & ".join(cells) + r" \\")
    head = [r"\multirow{2}{*}{\textbf{Model}} & " + " & ".join(
        r"\multicolumn{2}{c|}{\textbf{%s}}" % n for _, n in CONDS) + r" \\", r"\cline{2-9}",
        " & " + " & ".join([r"\textbf{Acc.} & \textbf{F1}"] * 4) + r" \\"]
    return table("tab:leakseeds", "Every model on the shared test set $T$ under the four training conditions.",
                 "|l|r|r|r|r|r|r|r|r|", head, body, wide=True,
                 note="Accuracy in percent, macro-F1 as a fraction. Every training set has the same size and the "
                      "same validation side (Section %s of the article)." % art("sec:leakproto"))


def t_salts(ra):
    body = []
    for r in ra.get("salts", []):
        body.append(" & ".join([str(r["salt"]), str(r.get("test_repos", XX)),
                                n(r["test_snapshots"]) if "test_snapshots" in r else XX,
                                f3(r["encoder_macro_f1"]) if "encoder_macro_f1" in r else "n/a",
                                f3(r["gru_macro_f1"]) if "gru_macro_f1" in r else XX,
                                f3(r["gbm_macro_f1"]) if "gbm_macro_f1" in r else XX]) + r" \\")
    return table("tab:salts", "The repository split under five hash salts: macro-F1 on each test side.",
                 "|c|r|r|r|r|r|", [r"\textbf{Salt} & \textbf{Test repos.} & \textbf{Test snapshots} & "
                                   r"\textbf{XLM-R base} & \textbf{GRU} & \textbf{Boosted trees} \\"], body,
                 note="Salt 42 is the split of the main results. Each salt draws a new set of test repositories. "
                      "n/a: the encoder is retrained on salts 42, 7, and 11.")


def t_support(ra):
    op = ra.get("operating", {})
    blocks = [("sim_large_long_s42", "Sim."), ("real_large_repo_long_s42", "OpenHands")]
    per = {t: {r["action"]: r for r in op[t]["per_class"]} for t, _ in blocks if t in op}
    body = []
    for g, acts in common.GROUPS.items():
        for a in acts:
            cells = [tt(a), PHASE[g]]
            for t, _ in blocks:
                r = per.get(t, {}).get(a)
                if r is None:
                    cells += [XX, XX, XX]
                elif r["support"] == 0:
                    cells += ["0", "n/a", ""]
                else:
                    cells += [n(r["support"]), f3(r["f1"]), "%s to %s" % (f3(r["f1_ci"][0]), f3(r["f1_ci"][1]))]
            body.append(" & ".join(cells) + r" \\")
    head = [r"\multirow{2}{*}{\textbf{Action}} & \multirow{2}{*}{\textbf{Phase}} & "
            r"\multicolumn{3}{c|}{\textbf{Simulated}} & \multicolumn{3}{c|}{\textbf{OpenHands}} \\",
            r"\cline{3-8}", r" & & \textbf{Support} & \textbf{F1} & \textbf{95\% interval} & \textbf{Support} & "
                            r"\textbf{F1} & \textbf{95\% interval} \\"]
    return table("tab:support", "Per-action support, F1, and cluster bootstrap intervals of the large encoder "
                 "(seed 42).", "|l|l|r|r|c|r|r|c|", head, body, wide=True,
                 note="Support: test snapshots whose next action is the given action. Intervals resample sessions "
                      "(simulated) or repositories (OpenHands), 1,000 times. An action with fewer than 30 test "
                      "snapshots has an interval too wide to rank models on it; the article therefore also "
                      "reports macro-F1 over the actions with at least 30.")


def t_mapping_validation():
    mc = Jopt("mapping_check") or {}
    rows = []
    for key, corpus in (("obs_openhands", "OpenHands"), ("obs_swe", "SWE-agent")):
        for d in (mc.get(key) or {}).get("disagreements", [])[:6]:
            ex = d["examples"][0] if d["examples"] else ""
            rows.append("%s, output & %s & %s & %s & \\texttt{%s} \\\\" % (
                corpus, tt(d["rule"]), tt(d["signature"]), n(d["count"]), latex_escape(ex[:60])))
    if not rows:
        rows.append("XX & XX & XX & XX & \\\\")
    return table("tab:mapconf", "Most frequent disagreements with the mapping rules.", "|l|l|l|r|l|",
                 [r"\textbf{Check} & \textbf{Rule} & \textbf{Other evidence} & \textbf{Turns} & \textbf{Example command} \\"],
                 rows, note="Output: the action implied by the signature of the tool output, over all shell turns.")


def t_lastprog():
    def val(name, idx=None, key=None):
        j = Jopt(name)
        if not j:
            return XX
        x = next((x for x in j["baselines"] if (x.get("index") == idx if idx is not None else x.get("key") == key)),
                 None)
        return f3(x["macro_f1_mean"]) if x else XX
    body = []
    for split, name in (("repo", "Repository"), ("traj", "Run")):
        for idx, key, label in ((4, None, "TF-IDF, full state"), (5, None, "Boosted trees"), (None, "gru", "GRU")):
            if key and split != "repo":
                continue
            fam = "seqbase" if key else "baselines"
            cells = [val("%s_real_%s" % (fam, split), idx, key), val("%s_realalt_%s" % (fam, split), idx, key)
                     if not key else "N/A",
                     val("%s_realobs_%s" % (fam, split), idx, key) if split == "repo" else "N/A"]
            body.append("OpenHands, %s & %s & %s \\\\" % (name.lower(), label, " & ".join(cells)))
    for idx, key, label in ((4, None, "TF-IDF, full state"), (5, None, "Boosted trees"), (None, "gru", "GRU")):
        fam = "seqbase" if key else "baselines"
        body.append("SWE-agent, repository & %s & %s & N/A & %s \\\\" % (
            label, val("%s_swe_repo" % fam, idx, key), val("%s_sweobs_repo" % fam, idx, key)))
    return table("tab:lastprog", "Macro-F1 under the mapping rules, with chained shell commands "
                 "labeled by their last program, and with labels corrected wherever the tool output "
                 "contradicts the rules.", "|l|l|r|r|r|",
                 [r"\textbf{Corpus, split} & \textbf{Model} & \textbf{Rules} & \textbf{Last program} & "
                  r"\textbf{Output-corrected} \\"], body,
                 note="Output-corrected: a modeling snapshot whose next tool call returned a test-runner summary, a "
                      "linter report, or file:line matches takes the action that the output implies. N/A: not run.")


def t_training():
    base = runopt("real_base_repo_s42")
    body = []
    for tag, label in (("real_base_repo_lr1e5_s42", "$1 \\times 10^{-5}$"),
                       ("real_base_repo_s42", "$3 \\times 10^{-5}$ (reference)"),
                       ("real_base_repo_lr5e5_s42", "$5 \\times 10^{-5}$")):
        r = runopt(tag)
        body.append("Learning rate %s & %s & %s & %s \\\\" % (
            label, f3(r["best"]["macro_f1"]) if r else XX, f3(r["test"]["macro_f1"]) if r else XX,
            p1(r["test"]["accuracy"]) if r else XX))
    for fld, label in (("REPO", "repository name"), ("TASK", "issue text"), ("HIST", "action history"),
                       ("LASTOBS", "last observation")):
        r = runopt("real_base_drop%s_s42" % fld)
        d = (r["test"]["macro_f1"] - base["test"]["macro_f1"]) if (r and base) else None
        body.append("Without the %s & %s & %s & %s \\\\" % (
            label, f3(r["best"]["macro_f1"]) if r else XX,
            ("%s (%+.1f)" % (f3(r["test"]["macro_f1"]), 100 * d)) if d is not None else XX,
            p1(r["test"]["accuracy"]) if r else XX))
    return table("tab:training", "Learning-rate sweep and input-field ablation of the base encoder on OpenHands "
                 "(repository split, seed 42, three-epoch recipe).", "|l|r|r|r|",
                 [r"\textbf{Variant} & \textbf{Val. macro-F1} & \textbf{Test macro-F1} & \textbf{Test acc. (\%)} \\"],
                 body, note="The learning rate is chosen on validation macro-F1. In parentheses: change in "
                            "macro-F1 points against the reference run, which uses the same recipe.")


def t_operating(ra):
    op = ra.get("operating", {})
    body = []
    for tag, name in (("real_large_repo_long_s42", "OpenHands"), ("sim_large_long_s42", "Simulated")):
        o = op.get(tag)
        if not o:
            body.append(name + " & " + " & ".join([XX] * 6) + r" \\")
            continue
        for pw, gt in zip(o["prewarm"], o["gate"]):
            body.append(" & ".join([name, "%.2f" % pw["tau"], "%.1f" % pw["triggered_per_100"],
                                    p1(pw["hit_rate"]), "%.1f" % pw["wasted_per_100"],
                                    p1(gt["recall"]), p1(gt["precision"])]) + r" \\")
    head = [r"\multirow{2}{*}{\textbf{Corpus}} & \multirow{2}{*}{$\tau$} & \multicolumn{3}{c|}{\textbf{Pre-warming}}"
            r" & \multicolumn{2}{c|}{\textbf{Risky-action gate}} \\", r"\cline{3-7}",
            r" & & \textbf{Per 100} & \textbf{Hit (\%)} & \textbf{Wasted per 100} & \textbf{Recall (\%)} & "
            r"\textbf{Prec. (\%)} \\"]
    return table("tab:operatingall", "Offline replay of the test runs at every threshold (large encoder, seed 42, "
                 "temperature-scaled).", "|l|c|r|r|r|r|r|", head, body, wide=True,
                 note="Pre-warming executes a forecast read-only action (read, search, list, glob, test, lint) "
                      "ahead of time when its probability is at least $\\tau$; per 100: executions per 100 turns; "
                      "hit: share that match the next action. The gate holds a turn for review when the "
                      "probability of an edit, write, patch, or shell action is at least $\\tau$.")


def t_engineering(pn):
    sim = pn.get("sim", {})
    fz = sim.get("freeze_vs_prune")
    rows = []
    if fz:
        rows += [("Macro-F1 (test)", f3(fz["pruned"]["macro_f1"]), f3(fz["frozen"]["macro_f1"])),
                 ("Parameters in memory (millions)", "%.1f" % (fz["params_pruned"] / 1e6),
                  "%.1f" % (fz["params_frozen"] / 1e6)),
                 ("Peak GPU memory in training (GiB)", "%.2f" % fz["peak_gib_pruned"], "%.2f" % fz["peak_gib_frozen"]),
                 ("Training time (min)", "%.0f" % fz["wall_min_pruned"], "%.0f" % fz["wall_min_frozen"])]
    else:
        rows += [("Macro-F1 (test)", XX, XX), ("Peak GPU memory in training (GiB)", XX, XX)]
    body = ["%s & %s & %s \\\\" % r for r in rows]
    return table("tab:freeze", "Pruning the embedding matrix against freezing it (base encoder, OpenHands, "
                 "repository split, seed 42, three-epoch recipe).", "|l|r|r|", [r"\textbf{Quantity} & \textbf{Pruned} & \textbf{Frozen} \\"],
                 body, note="Same recipe, seed, and data order. Frozen: the full embedding matrix is kept but "
                            "receives no gradient and no optimizer state.")


def t_coupling(pn):
    cm = pn.get("sim", {}).get("coupling_matrix", {})
    sch = ("v1", "v2", "v3", "v4", "v4p")
    body = []
    for tr in sch:
        row = cm.get(tr)
        body.append("Trained on %s & " % tr + " & ".join(
            ("\\textbf{%s}" if te == tr else "%s") % f3(row[te]) if row and te in row else "n/a" for te in sch)
            + r" \\")
    return table("tab:couplingall", "Macro-F1 of the base encoder trained on one serialization and scored on "
                 "each (simulated benchmark, seed 42).", "|l|r|r|r|r|r|",
                 [r"\textbf{Training scheme} & " + " & ".join(r"\textbf{%s}" % x for x in sch) + r" \\"], body,
                 note="Bold: the scheme the model was trained on. v4p is v4 with the request placed first, so "
                      "truncation cannot remove it. n/a: not scored.")


def t_swe():
    body = []
    files = [("repo", "Repo."), ("instance", "Issue"), ("traj", "Run"), ("row", "Row")]
    bjs = [Jopt("baselines_swe_%s" % f) for f, _ in files]
    sjs = [Jopt("seqbase_swe_%s" % f) for f, _ in files]
    for i, name in enumerate(BASELINE_LABELS):
        vals = []
        for bj in bjs:
            b = next((x for x in bj["baselines"] if x["index"] == i), None) if bj else None
            vals.append(f3(b["macro_f1_mean"]) if b else XX)
        body.append(name + " & " + " & ".join(vals) + r" \\")
    for key, name in (("gru", "GRU over action history"), ("knn_tfidf", "Nearest neighbors, TF-IDF")):
        vals = []
        for sj in sjs:
            b = next((x for x in sj["baselines"] if x.get("key") == key), None) if sj else None
            vals.append(f3(b["macro_f1_mean"]) if b else XX)
        body.append(name + " & " + " & ".join(vals) + r" \\")
    enc = [runopt("swe_base_repo_long_s42"), None, runopt("swe_base_traj_long_s42"), None]
    body.append("XLM-RoBERTa base (seed 42) & " + " & ".join(
        f3(r["test"]["macro_f1"]) if r else "n/a" for r in enc) + r" \\")
    return table("tab:swe", "Macro-F1 on the SWE-agent corpus under four splits.", "|l|r|r|r|r|",
                 [r"\textbf{Model} & " + " & ".join(r"\textbf{%s}" % s for _, s in files) + r" \\"], body,
                 note="Each model is trained and scored on the split in its column. n/a: not trained.")


# ------------------------------------------------------------------ document
def front_matter(main):
    def grab(cmd):
        m = re.search(r"\\" + cmd + r"(\[\d+\])?\s*\{", main)
        i, depth = m.end() - 1, 0
        for j in range(i, len(main)):
            if main[j] == "{":
                depth += 1
            elif main[j] == "}":
                depth -= 1
                if depth == 0:
                    return (m.group(1) or ""), main[i + 1:j]
    _, title = grab("title")
    _, author = grab("author")
    num, address = grab("address")
    _, corresp = grab("corresp")
    keywords = re.search(r"\\begin\{keywords\}(.*?)\\end\{keywords\}", main, re.S).group(1).strip()
    return title, author, num, address, corresp, keywords


def document():
    main = io.open(os.path.join(PAPER, "main.tex"), encoding="utf-8").read()
    preamble = main[:main.index(r"\begin{document}")]
    title, author, num, address, corresp, keywords = front_matter(main)
    pn, lat, pc = J("paper_numbers"), J("latency"), J("pruning_check")
    s_base = runopt("real_base_repo_long_s42") or run("sim_base_v1_s42")
    s_large = runopt("real_large_repo_long_s42") or run("sim_large_v1_s42")
    versions = "PyTorch %s and Transformers %s" % (s_large["torch"].split("+")[0], s_large["transformers"])
    abstract = (
        "This document supplements the article named in the title. It describes the code package submitted "
        "with the article and reports details that the article summarizes: the configuration and test scores "
        "of every encoder run, per-seed results, the learning-rate sweep and input-field ablation, every model "
        "on the shared leakage test set, five hash salts, per-action support and intervals, the action "
        "mapping and its validation, operating points at every threshold, the pruning argument and checks, "
        "and the SWE-agent results. Every value is generated from the same result "
        "files as the article. Sections, tables, equations, and figures without the prefix S refer to the "
        "article.")
    parts = [preamble,
             r"\renewcommand{\thesection}{S\arabic{section}}", r"\renewcommand{\thetable}{S\arabic{table}}",
             r"\setcounter{dbltopnumber}{4}", r"\renewcommand{\dbltopfraction}{0.98}",
             r"\renewcommand{\dblfloatpagefraction}{0.85}", r"\renewcommand{\textfraction}{0.02}",
             # pages that hold only tables start at the top instead of centering their tables
             r"\makeatletter", r"\setlength{\@dblfptop}{0pt}", r"\setlength{\@dblfpsep}{14pt}",
             r"\setlength{\@dblfpbot}{0pt plus 1fil}", r"\makeatother",
             r"\begin{document}",
             r"\title{Supplementary Material for ``%s''}" % title,
             r"\author{%s}" % author, r"\address%s{%s}" % (num, address), r"\corresp{%s}" % corresp,
             r"\begin{abstract}", abstract, r"\end{abstract}",
             r"\begin{keywords}", keywords, r"\end{keywords}",
             r"\titlepgskip=-21pt", r"\maketitle", ""]

    ra = Jopt("revision_analysis") or {}
    parts += [r"\section{Code Package and Environment}",
              r"{\sloppy The code package %s contains every script that produces the numbers, tables, and "
              r"figures of the article, the outputs of those scripts, the configuration and training log of "
              r"every encoder run, and an automated test suite (Table~\ref{tab:code}). The file "
              r"\texttt{REPRODUCE.md} lists every stage in order with its command, inputs, outputs, and run "
              r"time, and \texttt{requirements.txt} pins every package version. All code was run with Python "
              r"3.13, %s, scikit-learn 1.9.0, and XGBoost 3.4.1, on one NVIDIA GeForce RTX 3060 with 12 GB of "
              r"memory and an Intel Core i5-14400F with 16 GB of memory under Windows 11. The package does not "
              r"contain the corpora, which are available from their providers: the simulated benchmark from "
              r"DACON (\url{https://dacon.io/competitions/official/236694}) and the OpenHands and SWE-agent "
              r"trajectories from Hugging Face under the CC BY 4.0 license "
              r"(\url{https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories} and "
              r"\url{https://huggingface.co/datasets/nebius/SWE-agent-trajectories}).\par}" % (
                  zip_tex(), versions), "", t_code()]

    parts += [r"\section{Training Recipe and Baselines}",
              r"Table~\ref{tab:recipe} gives the fine-tuning recipe of Section %s, and Tables~\ref{tab:baselines} "
              r"and \ref{tab:seqsettings} the settings of the fourteen baselines of Section %s. The seeds column "
              r"gives the number of seeds over which a baseline is averaged; deterministic baselines are run "
              r"once." % (art("sec:encoder"), art("sec:baselines")), "",
              t_recipe(s_base, s_large), t_baselines_settings(J("baselines_real_repo")), t_seq_settings()]

    parts += [r"\section{Encoder Runs}",
              r"Table~\ref{tab:runs} lists all %d encoder runs. Table~\ref{tab:seeds} gives the per-seed scores "
              r"of the configurations trained with seeds 42, 43, and 44, whose means and standard deviations "
              r"appear in Table %s of the article. Table~\ref{tab:training} gives the learning-rate sweep and "
              r"the input-field ablation of Section %s." % (len(run_order()), art("tab:main"),
                                                            art("sec:training")),
              "", t_runs(), t_seeds(pn), t_training()]

    parts += [r"\section{Leakage and Split Robustness}",
              r"Table~\ref{tab:leakseeds} gives every model on the shared test set of Section %s, per seed for "
              r"the encoder. Table~\ref{tab:salts} repeats the repository split under five hash salts. "
              r"Tables~\ref{tab:split_f1} and \ref{tab:split_acc} give the conventional comparison, in which "
              r"each split is scored on its own test side; because the test sides differ, these tables do not "
              r"isolate the effect of leakage, which is why the article reports the shared test set. "
              r"Table~\ref{tab:splitsizes} gives the size of each split." % art("sec:leakproto"), "",
              t_leak_seeds(ra), t_salts(ra),
              t_splits_scores(pn, "macro_f1", "Macro-F1 under every split, each scored on its own test side "
                              "(three-epoch recipe).", "tab:split_f1", False),
              t_splits_scores(pn, "accuracy", "Accuracy (\\%) under every split, each scored on its own test "
                              "side (three-epoch recipe).", "tab:split_acc", True),
              t_split_sizes()]

    parts += [r"\section{Per-Action Results and Label Shares}",
              r"Table~\ref{tab:support} gives the support, F1, and bootstrap interval of every action for the "
              r"large encoder, in the phase order of Table %s of the article. Table~\ref{tab:shares} gives the "
              r"label shares of every corpus." % art("tab:actions"), "", t_support(ra), t_label_shares()]

    parts += [r"\section{Action Mapping and Label Recovery on Real Logs}",
              r"Table~\ref{tab:mapping} lists the rules that map the logged tool calls of the OpenHands and "
              r"SWE-agent scaffolds onto the action set (Section %s). Table~\ref{tab:mapconf} gives the most "
              r"frequent disagreements of the validation check of Section %s: shell turns whose output "
              r"implies another action than the rules assign. Table~\ref{tab:lastprog} gives "
              r"the scores when chained commands are labeled by their last program. Table~\ref{tab:recovery} gives the label-recovery counts of Section %s "
              r"under the released logging convention and under logging of one history entry per turn."
              % (art("sec:real"), art("sec:real"), art("sec:exposure")), "",
              t_mapping(), t_mapping_validation(), t_lastprog(), t_recovery()]

    parts += [r"\section{Operating Points}",
              r"Table~\ref{tab:operatingall} extends the operating points of Section %s to every threshold."
              % art("sec:operating"), "", t_operating(ra)]

    parts += [r"\section{Vocabulary Pruning and Serialization}",
              r"Pruning before fine-tuning is exact in the following sense. During fine-tuning on the fitting "
              r"split, a row of the embedding matrix outside $V'$ is never indexed, so its gradient is zero, its "
              r"AdamW moment estimates remain zero, it adds nothing to the gradient norm used for clipping, and "
              r"only decoupled weight decay changes it. The classification head does not read the embedding "
              r"matrix. Hence, for the same seed and data order, the pruned and unpruned models compute the same "
              r"logits on every input whose subwords lie in $V'$, up to floating-point nondeterminism. Pruning "
              r"changes predictions only through out-of-vocabulary subwords, which the pruned model maps to the "
              r"unknown token, and it saves the weights and the optimizer state of the removed rows. "
              r"Table~\ref{tab:check} gives the double-precision check of this argument, Table~\ref{tab:memory} "
              r"the model size and memory, and Table~\ref{tab:freeze} the comparison with freezing the embedding "
              r"matrix. Table~\ref{tab:couplingall} gives the serialization coupling matrix of Section %s."
              % art("sec:engineering"), "", t_check(pc), t_memory(lat), t_engineering(pn), t_coupling(pn)]

    parts += [r"\section{SWE-agent Results}",
              r"Table~\ref{tab:swe} gives the baselines and the base encoder on the SWE-agent corpus of Section "
              r"%s under four splits." % art("sec:swe"), "", t_swe()]

    parts += [r"\EOD", r"\end{document}", ""]
    return "\n".join(parts)


# ------------------------------------------------------------------ code package
def code_package(path):
    keep = (".py", ".sh", ".md", ".json", ".log", ".txt", ".csv")
    readme = (
        "AgentStep code package\n"
        "======================\n\n"
        "Supplementary material for the article \"Evaluation Pitfalls in Next-Action Forecasting for Coding\n"
        "Agents: Evidence From Simulated and Real Trajectories\" (IEEE Access).\n\n"
        "experiments/REPRODUCE.md  every stage in order, with command, inputs, outputs, and run time\n"
        "experiments/README.md   data sources, environment, and the order in which to run the scripts\n"
        "tests/                  automated tests (python -m pytest tests/ -q -m \"not slow\")\n"
        "agentstep/              the serializers and features the experiments import\n"
        "experiments/*.py, *.sh  the scripts that produce every number, table, and figure of the article\n"
        "experiments/results/    their outputs (JSON), and for every encoder run its configuration and\n"
        "                        training log in results/runs/<run>/\n\n"
        "The corpora are not included. They are available from their providers:\n"
        "  simulated benchmark   https://dacon.io/competitions/official/236694\n"
        "  OpenHands runs        https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories\n"
        "  SWE-agent runs        https://huggingface.co/datasets/nebius/SWE-agent-trajectories\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("AgentStep_code/README.txt", readme)
        for root, dirs, files in os.walk(HERE):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for f in sorted(files):
                if f.endswith(keep):
                    full = os.path.join(root, f)
                    rel = os.path.relpath(full, HERE).replace("\\", "/")
                    z.write(full, "AgentStep_code/experiments/" + rel)
        # the package the experiments import and the tests
        for sub in ("agentstep", "tests"):
            for f in sorted(os.listdir(os.path.join(REPO, sub))):
                if f.endswith(".py"):
                    z.write(os.path.join(REPO, sub, f), "AgentStep_code/%s/%s" % (sub, f))
        z.write(os.path.join(REPO, "pytest.ini"), "AgentStep_code/pytest.ini")
    with zipfile.ZipFile(path) as z:
        return len(z.namelist())


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    tex = document()
    src = os.path.join(PAPER, "supplement.tex")
    with io.open(src, "w", encoding="utf-8", newline="\n") as f:
        f.write(tex)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "supplement.tex"], cwd=PAPER,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = io.open(os.path.join(PAPER, "supplement.log"), encoding="utf-8", errors="replace").read()
    errors = re.findall(r"^! .*", log, re.M)
    if errors or not os.path.exists(os.path.join(PAPER, "supplement.pdf")):
        sys.exit("LaTeX errors: %s" % errors[:5])
    shutil.copyfile(os.path.join(PAPER, "supplement.pdf"), os.path.join(OUTDIR, PDF_NAME))
    files = code_package(os.path.join(OUTDIR, ZIP_NAME))
    undefined = re.findall(r"Reference `([^']+)' on page \d+ undefined", log)
    print("wrote %s and %s (%d files)" % (PDF_NAME, ZIP_NAME, files))
    if undefined:
        print("undefined references:", sorted(set(undefined)))
    if re.search(r"\bXX\b", tex):
        print("warning: XX placeholder in the document")


if __name__ == "__main__":
    main()

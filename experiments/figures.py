"""Figures of the paper, written as vector PDF into Paper/IEEE_Access/figures/.

Colors follow a validated categorical palette (adjacent-pair color-vision
deficiency separation checked); bars also carry hatching so that the figures
remain readable in grayscale, and every plotted value also appears in a table.

    python experiments/figures.py
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402
from common import ACTIONS, GROUPS  # noqa: E402

FIG = os.path.join(common.REPO, "Paper", "IEEE_Access", "figures")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
HATCH = ["", "///", "\\\\\\", "..."]
INK = "#000000"   # all figure text is black, like the text of the paper
INK2 = "#52514e"  # axis lines and tick marks
GRID = "#d9d8d4"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "text.color": INK,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "hatch.linewidth": 0.6,
})
COL = 3.45      # one IEEE column, inches
FULL = 7.1      # two columns


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)


def grouped_bars(ax, groups, series_names, values, ylabel):
    """values[s][g]; one color and one hatch per series, 2 px gaps between bars."""
    n_s = len(series_names)
    width = 0.8 / n_s
    x = np.arange(len(groups))
    for s in range(n_s):
        v = [values[s][g] if values[s][g] is not None else np.nan for g in range(len(groups))]
        ax.bar(x + (s - (n_s - 1) / 2) * width, v, width * 0.92, color=SERIES[s], hatch=HATCH[s],
               edgecolor="white", linewidth=0.4, label=series_names[s], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def fig_inflation(pn):
    sim, real = pn.get("sim", {}), pn.get("real", {})
    names = [("First-order Markov on last action", "Markov"),
             ("TF-IDF on full state + logistic regression", "TF-IDF"),
             ("History features + text SVD + gradient boosting", "Boosting")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.1), gridspec_kw={"width_ratios": [1, 1.45]})
    # simulated: grouped by session versus row-level
    lk = sim.get("leakage", {})
    groups = [short for _, short in names] + ["Encoder"]
    vals = []
    for split in ("group", "row"):
        row = [lk.get(split, {}).get(n) for n, _ in names]
        row.append(lk.get("encoder_base", {}).get(split, {}).get("macro_f1"))
        vals.append(row)
    grouped_bars(axes[0], groups, ["Session-disjoint", "Row-level"], vals, "Macro-F1")
    axes[0].set_title("(a) Simulated benchmark", loc="left", color=INK)
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False, loc="upper left", ncol=2)
    # real: repository, issue, run, row
    rb = real.get("baselines", {})
    vals = []
    for split in ("repo", "instance", "traj", "row"):
        b = {x["name"]: x["macro_f1_mean"] for x in rb.get(split, {}).get("baselines", [])}
        row = [b.get(n) for n, _ in names]
        row.append(real.get("base", {}).get(split, {}).get("macro_f1"))
        vals.append(row)
    grouped_bars(axes[1], groups, ["Repository-disjoint", "Issue-disjoint", "Run-disjoint", "Row-level"],
                 vals, "Macro-F1")
    axes[1].set_title("(b) Real OpenHands trajectories", loc="left", color=INK)
    axes[1].set_ylim(0, 1)
    axes[1].legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_inflation")


def fig_confusion(pn):
    panels = [("sim", "(a) Simulated benchmark"), ("real", "(b) Real OpenHands trajectories")]
    order = [a for g in GROUPS for a in GROUPS[g]]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.35))
    for ax, (key, title) in zip(axes, panels):
        m = np.array(pn.get(key, {}).get("confusion", np.zeros((14, 14))), dtype=float)
        idx = [ACTIONS.index(a) for a in order]
        m = m[np.ix_(idx, idx)]
        keep = [i for i in range(len(order)) if m[i].sum() > 0 or m[:, i].sum() > 0]
        labels = [order[i] for i in keep]
        m = m[np.ix_(keep, keep)]
        norm = m / np.clip(m.sum(1, keepdims=True), 1, None)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(keep)):
            for j in range(len(keep)):
                if norm[i, j] >= 0.05:
                    ax.text(j, i, "%d" % round(100 * norm[i, j]), ha="center", va="center", fontsize=5,
                            color="white" if norm[i, j] > 0.55 else INK)
        # phase boundaries
        bounds, pos = [], 0
        for g in GROUPS:
            k = sum(1 for a in GROUPS[g] if a in labels)
            pos += k
            bounds.append(pos)
        for b in bounds[:-1]:
            ax.axhline(b - 0.5, color=INK, linewidth=0.8)
            ax.axvline(b - 0.5, color=INK, linewidth=0.8)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=5.5, family="monospace")
        ax.set_yticklabels(labels, fontsize=5.5, family="monospace")
        ax.set_xlabel("Predicted action")
        ax.set_ylabel("True action")
        ax.set_title(title, loc="left", color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_confusion")


def fig_reliability(pn):
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.85), sharey=True)
    for ax, (key, title) in zip(axes, [("sim", "(a) Simulated"), ("real", "(b) Real")]):
        cal = pn.get(key, {}).get("calibration")
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=0.8, linestyle=":", zorder=1)
        if cal:
            for name, color, marker, label in (("reliability_raw", SERIES[1], "o", "Uncalibrated"),
                                               ("reliability_scaled", SERIES[0], "s", "Temperature scaled")):
                pts = [p for p in cal[name] if p["n"] >= 30]
                ax.plot([p["confidence"] for p in pts], [p["accuracy"] for p in pts], color=color,
                        marker=marker, markersize=3.2, linewidth=1.2, label=label, zorder=3)
            ax.text(0.03, 0.97, "ECE %.3f to %.3f" % (cal["ece_raw"], cal["ece_scaled"]),
                    transform=ax.transAxes, va="top", fontsize=6.5, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_title(title, loc="left", color=INK)
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Accuracy")
    axes[1].legend(frameon=False, loc="lower right", fontsize=6)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_reliability")


LEAKPROTO = r"""%% Generated by experiments/figures.py (fig_leakproto); do not edit by hand.
\documentclass[tikz,border=2pt]{standalone}
\usepackage{newtxtext,newtxmath}
\usetikzlibrary{positioning,arrows.meta}
\begin{document}
\begin{tikzpicture}[
  font=\scriptsize,
  box/.style={draw=black!70, rounded corners=2pt, align=center, minimum height=0.78cm,
              text width=3.0cm, fill=blue!7, inner sep=2pt},
  pool/.style={draw=black!70, rounded corners=2pt, align=center, minimum height=0.78cm,
               text width=3.0cm, fill=orange!12, inner sep=2pt},
  test/.style={draw=black, very thick, rounded corners=2pt, align=center, minimum height=0.78cm,
               text width=3.0cm, fill=green!10, inner sep=2pt},
  arr/.style={-{Stealth[length=1.6mm]}, semithick},
  node distance=0.30cm and 0.55cm]
\node[box] (repo) {Repository split (seed 42)\\%(repos)s test repositories};
\node[box, below=of repo] (iss) {Probe issues\\%(issues)s of the test issues};
\node[pool, right=of iss] (ipool) {Other issues, same repositories\\\textbf{issue pool}};
\node[box, below=of iss] (runs) {Probe runs\\%(runs)s runs, about half per issue};
\node[pool, right=of runs] (rpool) {Other runs, same issues\\\textbf{run pool}};
\node[test, below=of runs] (T) {Half the turns of each probe run\\\textbf{shared test set} $T$: %(test)s};
\node[pool, right=of T] (wpool) {Other half, same runs\\\textbf{row pool}};
\draw[arr] (repo) -- (iss);
\draw[arr] (iss) -- (runs);
\draw[arr] (runs) -- (T);
\draw[arr] (iss) -- (ipool);
\draw[arr] (runs) -- (rpool);
\draw[arr] (T) -- (wpool);
\node[below=0.28cm of T.south east, anchor=north, text width=6.4cm, align=center] (note)
  {Each leakage condition replaces %(pool)s rows of the fitting side by %(pool)s rows of its pool;
   the clean condition keeps the fitting side. Every condition fits on %(fit)s rows and is scored on $T$.};
\end{tikzpicture}
\end{document}
"""


def fig_leakproto():
    """Schematic of the shared-test leakage protocol (R1.1), with the sizes of revision_analysis.json."""
    import subprocess
    lp = common.load_json("revision_analysis")["leak_protocol"]
    f = lambda x: "{:,}".format(x)  # noqa: E731
    tex = LEAKPROTO % {"repos": lp["clean"]["test_repos"], "issues": lp["clean"]["test_issues"],
                       "runs": lp["clean"]["test_runs"], "test": f(lp["clean"]["test"]),
                       "pool": f(lp["run"]["pool"]), "fit": f(lp["clean"]["fit"])}
    path = os.path.join(FIG, "fig_leakproto.tex")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(tex)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "fig_leakproto.tex"], cwd=FIG,
                   stdout=subprocess.DEVNULL, check=True)


def fig_learning_curves(ra, tags=None):
    """Validation macro-F1 at every evaluation of the long recipe; the selected checkpoint is marked (R1.4)."""
    lc = ra.get("learning_curves", {})
    if tags is None:
        tags = sorted(t for t in lc if "_long_" in t and (t.startswith("sim_") or t.startswith("real_")))
    if not tags:
        return
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=False)
    style = {"base": ("-", "o"), "large": ("--", "s")}
    for ax, corpus, title in ((axes[0], "sim", "Simulated"), (axes[1], "real", "OpenHands")):
        k = 0
        for t in tags:
            if not t.startswith(corpus + "_"):
                continue
            pts = lc[t]
            x = [p["epoch_frac"] for p in pts]
            y = [p["val_macro_f1"] for p in pts]
            size = "large" if "_large_" in t else "base"
            seed = t.rsplit("_s", 1)[-1]
            ls, mk = style[size]
            ax.plot(x, y, ls, color=SERIES[k % 4], linewidth=1.0, label="%s, seed %s" % (size, seed))
            b = int(np.argmax(y))
            ax.plot([x[b]], [y[b]], mk, color=SERIES[k % 4], markersize=4, markeredgecolor=INK,
                    markeredgewidth=0.5)
            k += 1
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    axes[0].set_ylabel("Validation macro-F1")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_learning_curves")


def fig_leak_shared(ra):
    """Macro-F1 on the shared test set T under the four training conditions (R1.1)."""
    lk = ra.get("leak_shared_test", {})
    conds = ["clean", "issue", "run", "row"]
    enc = lk.get("encoder", {})
    if not enc:
        return
    series, vals, errs = [], [], []
    e_mean = [np.mean([r["macro_f1"] for r in enc[c]]) if c in enc else np.nan for c in conds]
    e_sd = [np.std([r["macro_f1"] for r in enc[c]]) if c in enc else 0 for c in conds]
    series.append("XLM-R base"), vals.append(e_mean), errs.append(e_sd)
    for key, label in (("gru", "GRU"), ("gbm", "Boosted trees"), ("tfidf_full", "TF-IDF, full state")):
        b = lk.get("baselines", {}).get(key)
        if b:
            series.append(label)
            vals.append([b[c]["macro_f1"] if c in b else np.nan for c in conds])
            errs.append([0] * 4)
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    n_s = len(series)
    width = 0.8 / n_s
    x = np.arange(len(conds))
    for i in range(n_s):
        ax.bar(x + (i - (n_s - 1) / 2) * width, vals[i], width * 0.92, yerr=errs[i] if any(errs[i]) else None,
               color=SERIES[i], hatch=HATCH[i], edgecolor="white", linewidth=0.4, label=series[i], zorder=3,
               error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK})
    ax.set_xticks(x)
    ax.set_xticklabels(["Clean", "Issue leak", "Run leak", "Row leak"])
    ax.set_ylabel("Macro-F1 on $T$")
    lo = np.nanmin([np.nanmin(v) for v in vals])
    ax.set_ylim(max(0, lo - 0.08), None)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, fontsize=6, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_leak_shared")


def fig_risk_coverage(ra):
    """Precision against coverage when the forecaster abstains below a confidence threshold (R1.6)."""
    op = ra.get("operating", {})
    items = [(t, lab) for t, lab in (("sim_large_long_s42", "Simulated, large"),
                                     ("real_large_repo_long_s42", "OpenHands, large"),
                                     ("real_base_repo_long_s42", "OpenHands, base")) if t in op]
    if not items:
        return
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for k, (t, lab) in enumerate(items):
        rc = op[t]["risk_coverage_cal"]
        ax.plot(np.asarray(rc["coverage"]) * 100, np.asarray(rc["precision"]) * 100,
                ["-", "--", ":"][k], color=SERIES[k], linewidth=1.1, label=lab)
    ax.set_xlabel("Coverage (%)")
    ax.set_ylabel("Accuracy on covered (%)")
    ax.set_xlim(0, 100)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_risk_coverage")


def main():
    pn = common.load_json("paper_numbers")
    fig_inflation(pn)
    fig_confusion(pn)
    fig_reliability(pn)
    fig_leakproto()
    ra = common.load_json("revision_analysis")
    fig_learning_curves(ra)
    fig_leak_shared(ra)
    fig_risk_coverage(ra)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()

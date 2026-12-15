"""Leakage conditions evaluated on one shared test set (reviewer comment R1.1).

The original split analysis scored each model on the test side of its own
split, so the test mixture changed with the split. Here the test set T is
fixed, and only the training set changes:

    clean  the fitting side of the repository split, as in the main results
    issue  adds runs of *other* issues from the test repositories
    run    adds the *sibling* runs of the test issues
    row    adds the other sampled turns of the test runs themselves

Construction (all choices by salted hash, so they depend only on the keys):

* test repositories: the test side of ``common.three_way_split(repo)``;
* their issues are halved once: probe issues (hash >= 0.5) and pool issues;
* in each probe issue, runs with hash < 0.5 are probe runs (at least one per issue);
* T is the half of each probe run's turns with hash < 0.5;
* pools: issue = all runs of the pool issues; run = the non-probe runs of the
  probe issues; row = the other half of the probe runs;
* every pool is cut to the same size P, and each leak condition swaps P
  hash-chosen fitting rows for its pool, so all four training sets have the
  same size and the validation side is the same in every condition.
"""
from __future__ import annotations

import collections
from typing import Dict, List, Sequence

import common

CONDITIONS = ("clean", "issue", "run", "row")


def _first(ids: Sequence[str], n: int, salt: str, seed: int) -> List[str]:
    return sorted(ids, key=lambda i: common.unit_hash(i, salt, seed))[:n]


def leak_parts(rows: Sequence[Dict], condition: str, seed: int = common.SEED) -> List[str]:
    """Return 'fit', 'val', 'test' or 'drop' for each row, in the order of ``rows``."""
    if condition not in CONDITIONS:
        raise ValueError("unknown condition %r" % condition)
    repo_side = common.three_way_split([r["repo"] for r in rows], seed=seed)
    test_repo_rows = [r for r, s in zip(rows, repo_side) if s == "test"]

    probe_issue = {r["instance"]: common.unit_hash(r["instance"], "iss", seed) >= 0.5
                   for r in test_repo_rows}
    runs_of = collections.defaultdict(set)
    for r in test_repo_rows:
        if probe_issue[r["instance"]]:
            runs_of[r["instance"]].add(r["traj"])
    probe_runs = set()
    for runs in runs_of.values():
        chosen = {t for t in runs if common.unit_hash(t, "probe", seed) < 0.5}
        chosen.add(min(runs, key=lambda t: common.unit_hash(t, "probe", seed)))
        probe_runs |= chosen

    in_test = lambda r: common.unit_hash(r["id"], "half", seed) < 0.5  # noqa: E731
    runs_with_test = {r["traj"] for r in test_repo_rows if r["traj"] in probe_runs and in_test(r)}
    test_ids, pools = set(), {"issue": [], "run": [], "row": []}
    for r in test_repo_rows:
        if r["traj"] in probe_runs:
            if in_test(r):
                test_ids.add(r["id"])
            elif r["traj"] in runs_with_test:
                pools["row"].append(r["id"])
        elif probe_issue[r["instance"]]:
            pools["run"].append(r["id"])
        else:
            pools["issue"].append(r["id"])
    p = min(len(v) for v in pools.values())
    if p == 0 or not test_ids:
        raise ValueError("empty test set or pool: %s" % {k: len(v) for k, v in pools.items()})

    fit_ids = [r["id"] for r, s in zip(rows, repo_side) if s == "fit"]
    added, removed = set(), set()
    if condition != "clean":
        added = set(_first(pools[condition], p, "pool", seed))
        removed = set(_first(fit_ids, p, "trim", seed))

    out = []
    for r, s in zip(rows, repo_side):
        i = r["id"]
        if i in test_ids:
            out.append("test")
        elif s == "val":
            out.append("val")
        elif (s == "fit" and i not in removed) or i in added:
            out.append("fit")
        else:
            out.append("drop")
    return out

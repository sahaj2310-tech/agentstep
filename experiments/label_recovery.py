"""Structural label recovery on the simulated corpus, and what it implies for test sets.

1. Coverage and precision of the rule against the lookahead limit d, on all
   70,000 labeled snapshots (the rule and its ceiling, Section IV).
2. Test-set audit: the rule applied to the held-out snapshots alone, using no
   training data and no labels. Any benchmark that releases several snapshots
   of one session exposes the labels of all but the last of them this way.
3. Release audit: steps that are absent from the public release but whose next
   action is written into the history of a released snapshot.

    python experiments/label_recovery.py
"""
from __future__ import annotations

import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common  # noqa: E402

D_MAX = 6


def actions_of(row):
    return [e.get("name") for e in (row.get("history") or []) if e.get("role") == "assistant_action"]


def recover(rows, d_max=D_MAX):
    """The rule of Section IV: read the label of step n from its nearest later snapshot."""
    by_sess = collections.defaultdict(dict)
    for r in rows:
        by_sess[common.session_of(r["id"])][common.step_of(r["id"])] = r
    labels, used_d = {}, {}
    for r in rows:
        steps = by_sess[common.session_of(r["id"])]
        n = common.step_of(r["id"])
        for d in range(1, d_max + 1):
            later = steps.get(n + d)
            if later is None:
                continue
            acts = actions_of(later)
            if len(acts) >= d:
                labels[r["id"]] = acts[-d]
                used_d[r["id"]] = d
            break
    return labels, used_d


def main():
    rows, truth = common.load_sim()
    n_sess = len({common.session_of(r["id"]) for r in rows})

    curve = []
    for d in range(1, D_MAX + 1):
        lab, _ = recover(rows, d)
        correct = sum(1 for k, v in lab.items() if truth[k] == v)
        curve.append({"d": d, "resolved": len(lab), "coverage": len(lab) / len(rows),
                      "precision": correct / len(lab) if lab else 0.0})
        print("d=%d coverage %.4f precision %.5f" % (d, curve[-1]["coverage"], curve[-1]["precision"]))

    # why does the rule stop short of the ceiling? classify the unresolved non-final snapshots
    lab, used = recover(rows)
    by_sess = collections.defaultdict(dict)
    for r in rows:
        by_sess[common.session_of(r["id"])][common.step_of(r["id"])] = r
    finals = {st[max(st)]["id"] for st in by_sess.values()}
    gap_far = sum(1 for r in rows if r["id"] not in lab and r["id"] not in finals)

    # test-set audit on the grouped split
    keys = [common.sim_group(r["id"]) for r in rows]
    parts = common.three_way_split(keys)
    test_rows = [r for r, p in zip(rows, parts) if p == "test"]
    t_lab, _ = recover(test_rows)
    t_correct = sum(1 for k, v in t_lab.items() if truth[k] == v)
    t_sess = len({common.session_of(r["id"]) for r in test_rows})

    # release audit: next actions revealed for steps that are not themselves released
    revealed = {}
    for s, st in by_sess.items():
        for k, r in st.items():
            for j, a in enumerate(reversed(actions_of(r)), 1):
                revealed[(s, k - j)] = a
    hidden = {key: a for key, a in revealed.items() if key[1] not in by_sess[key[0]] and key[1] >= 1}
    in_gaps = sum(1 for (s, k) in hidden if min(by_sess[s]) < k < max(by_sess[s]))

    res = {
        "snapshots": len(rows), "sessions": n_sess,
        "ceiling": 1 - n_sess / len(rows),
        "curve": curve,
        "unresolved_nonfinal": gap_far,
        "test_audit": {
            "test_rows": len(test_rows), "test_sessions": t_sess,
            "recovered": len(t_lab), "coverage": len(t_lab) / len(test_rows),
            "precision": t_correct / len(t_lab) if t_lab else 0.0,
            "ceiling": 1 - t_sess / len(test_rows),
        },
        "release_audit": {
            "unreleased_steps_with_revealed_action": len(hidden),
            "of_which_inside_session_gaps": in_gaps,
            "hidden_test_size_announced": 30000,
        },
    }
    common.save_json("label_recovery_sim", res)
    # keep the recovered test labels so the analysis can build the hybrid predictor
    common.save_json("label_recovery_sim_test_labels", t_lab)
    print(res["test_audit"])
    print(res["release_audit"])


if __name__ == "__main__":
    main()

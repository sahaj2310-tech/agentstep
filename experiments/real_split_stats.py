"""Size of the real modeling set and of every split built from it.

    python experiments/real_split_stats.py
"""
from __future__ import annotations

import collections
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

HANGUL = re.compile("[가-힣]")


def main():
    path = os.path.join(common.WORK, "real", "snapshots.jsonl")
    rows = [json.loads(line) for line in io.open(path, encoding="utf-8")]
    out = {"snapshots": len(rows),
           "runs": len({r["traj"] for r in rows}),
           "issues": len({r["instance"] for r in rows}),
           "repositories": len({r["repo"] for r in rows}),
           "label_share": {a: c / len(rows) for a, c in collections.Counter(r["label"] for r in rows).items()},
           "hangul_share": sum(1 for r in rows if HANGUL.search(r["text"])) / len(rows),
           "splits": {}}
    for split, key in (("repo", "repo"), ("instance", "instance"), ("traj", "traj")):
        parts = common.three_way_split([r[key] for r in rows])
        common.assert_disjoint([r[key] for r in rows], parts)
        side = collections.defaultdict(list)
        for r, p in zip(rows, parts):
            side[p].append(r)
        out["splits"][split] = {p: {"rows": len(v), "runs": len({r["traj"] for r in v}),
                                    "issues": len({r["instance"] for r in v}),
                                    "repositories": len({r["repo"] for r in v})}
                                for p, v in side.items()}
        # how many test rows share an issue or a repository with the fitting rows
        fit_issues = {r["instance"] for r in side["fit"]}
        fit_repos = {r["repo"] for r in side["fit"]}
        test = side["test"]
        out["splits"][split]["test_rows_with_seen_issue"] = sum(r["instance"] in fit_issues for r in test) / len(test)
        out["splits"][split]["test_rows_with_seen_repo"] = sum(r["repo"] in fit_repos for r in test) / len(test)
    parts = common.row_level_split(len(rows))
    side = collections.defaultdict(list)
    for r, p in zip(rows, parts):
        side[p].append(r)
    fit_runs = {r["traj"] for r in side["fit"]}
    fit_issues = {r["instance"] for r in side["fit"]}
    fit_repos = {r["repo"] for r in side["fit"]}
    test = side["test"]
    out["splits"]["row"] = {p: {"rows": len(v)} for p, v in side.items()}
    out["splits"]["row"]["test_rows_with_seen_run"] = sum(r["traj"] in fit_runs for r in test) / len(test)
    out["splits"]["row"]["test_rows_with_seen_issue"] = sum(r["instance"] in fit_issues for r in test) / len(test)
    out["splits"]["row"]["test_rows_with_seen_repo"] = sum(r["repo"] in fit_repos for r in test) / len(test)
    common.save_json("real_split", out)
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()

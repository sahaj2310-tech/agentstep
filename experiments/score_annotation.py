"""Score the manual annotation of the action mapping against the rules (R1.3, R2.2).

The annotator's labels are the reference; an optional second person, who labels the first items
only, gives the agreement between people. Agreement with the rules is reported raw and weighted
back to the corpus (each item weighs stratum size / items drawn).

    python experiments/score_annotation.py --a <folder>/1_annotation.xlsx [--b <folder>/2_optional_second_person.xlsx]
"""
from __future__ import annotations

import argparse
import io
import json
import os
from typing import Dict, Optional

HERE = os.path.dirname(os.path.abspath(__file__))


def read_labels(path: str) -> Dict[str, str]:
    """Item -> label from the Annotate sheet; blank labels are left out."""
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True)["Annotate"]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is not None and row[4]:
            out[str(int(row[0]))] = str(row[4]).strip()
    return out


def _kappa(x, y):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(x, y)) if len(set(x) | set(y)) > 1 else None


def score(key: Dict[str, Dict], a: Dict[str, str], b: Optional[Dict[str, str]] = None) -> Dict:
    items = sorted((i for i in a if i in key), key=int)
    res = {"n": len(items), "unlabeled": len([i for i in key if i not in a])}
    if b:
        both = [i for i in items if i in b]
        res["n_both"] = len(both)
        res["annotator_agreement"] = sum(a[i] == b[i] for i in both) / len(both) if both else None
        res["annotator_kappa"] = _kappa([a[i] for i in both], [b[i] for i in both]) if both else None
    res["rules_vs_final"] = {}
    for scope in ("all", "OpenHands", "SWE-agent"):
        sel = [i for i in items if scope == "all" or key[i]["scaffold"] == scope]
        if not sel:
            continue
        w = [key[i]["stratum_weight"] for i in sel]
        hit = [key[i]["rule"] == a[i] for i in sel]
        res["rules_vs_final"][scope] = {
            "n": len(sel), "agreement": sum(hit) / len(sel),
            "weighted_agreement": sum(wi for wi, h in zip(w, hit) if h) / sum(w),
            "kappa": _kappa([key[i]["rule"] for i in sel], [a[i] for i in sel])}
    res["disagreements"] = [{"item": i, "scaffold": key[i]["scaffold"], "rule": key[i]["rule"], "final": a[i]}
                            for i in items if key[i]["rule"] != a[i]]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", default=None)
    ap.add_argument("--key", default=os.path.join(HERE, "results", "annotation_key.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "annotation_score.json"))
    args = ap.parse_args()
    key = json.load(io.open(args.key, encoding="utf-8"))
    b = read_labels(args.b) if args.b and os.path.exists(args.b) else None
    res = score(key, read_labels(args.a), b)
    with io.open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1))
    print("%d disagreements with the rules; details in %s" % (len(res["disagreements"]), args.out))


if __name__ == "__main__":
    main()

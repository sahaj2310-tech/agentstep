"""Sequence and neighbour baselines requested by reviewer comments R1.2 and R1.12.

    markov2, markov3   higher-order Markov models over the action history, with backoff
    lstm_tax           next-activity LSTM in the style of Tax et al. (CAiSE 2017):
                       one-hot action and outcome plus position and turn features,
                       two LSTM layers of 100 units
    gru                one GRU layer of 128 units over action and outcome embeddings
    transformer        two-layer Transformer encoder (d = 64, 4 heads) over the same tokens
    knn_tfidf          5 nearest neighbours by cosine similarity of word TF-IDF features
                       of the full serialized state; also records, for every test row,
                       the similarity of its nearest fitting row and whether that row
                       comes from the same issue (real corpus)

All models read only what the snapshot contains (the logged action history and the
serialized state), are fitted on the fitting rows, select epochs on the validation rows
only, and are scored on the same test rows as the encoders.

    python experiments/seq_baselines.py --corpus sim --split group
    python experiments/seq_baselines.py --corpus real --split repo [--salt 7]
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import sys
import time
from typing import Dict, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common  # noqa: E402
from common import A2I, ACTIONS  # noqa: E402

PAD, BOS = 0, 1
N_ACT_TOK = len(ACTIONS) + 2
OUT_TAGS = ["", "pass", "fail", "mixed", "none", "hit", "ok", "other"]
O2I = {t: i for i, t in enumerate(OUT_TAGS)}
MAX_LEN = 12


# --------------------------------------------------------------------------- #
# Higher-order Markov with backoff
# --------------------------------------------------------------------------- #
class MarkovBackoff:
    """Predict the most frequent label after the last ``order`` actions.

    An unseen context backs off to the last ``order - 1`` actions, down to the
    last single action, and finally to the majority label.
    """

    def __init__(self, order: int):
        self.order = order
        self.tables: Dict[int, Dict[tuple, collections.Counter]] = {}
        self.majority = None

    def fit(self, seqs: Sequence[Sequence], y: Sequence):
        self.tables = {k: collections.defaultdict(collections.Counter)
                       for k in range(1, self.order + 1)}
        for s, label in zip(seqs, y):
            for k in range(1, self.order + 1):
                if len(s) >= k:
                    self.tables[k][tuple(s[-k:])][label] += 1
        self.majority = collections.Counter(y).most_common(1)[0][0]
        return self

    def predict(self, seqs: Sequence[Sequence]) -> np.ndarray:
        out = []
        for s in seqs:
            pred = self.majority
            for k in range(min(self.order, len(s)), 0, -1):
                c = self.tables[k].get(tuple(s[-k:]))
                if c:
                    pred = c.most_common(1)[0][0]
                    break
            out.append(pred)
        return np.asarray(out)


# --------------------------------------------------------------------------- #
# Neural sequence models
# --------------------------------------------------------------------------- #
def encode_history(hist: Sequence[str], outs: Sequence[str], max_len: int = MAX_LEN):
    """BOS plus the ``max_len`` most recent actions, left-padded to ``max_len + 1``."""
    acts = [A2I[a] + 2 if a in A2I else PAD for a in hist][-max_len:]
    tags = [O2I.get(o, O2I["other"]) for o in outs][-max_len:]
    acts, tags = [BOS] + acts, [0] + tags
    pad = max_len + 1 - len(acts)
    return [PAD] * pad + acts, [0] * pad + tags


def _tensors(rows):
    import torch
    enc = [encode_history(e["hist"], e["outs"]) for e in rows]
    acts = torch.tensor([a for a, _ in enc], dtype=torch.long)
    outs = torch.tensor([o for _, o in enc], dtype=torch.long)
    turn = torch.tensor([[np.log1p(float(e["turn"])) / 5.0] for e in rows], dtype=torch.float32)
    y = torch.tensor([e["label"] for e in rows], dtype=torch.long)
    return acts, outs, turn, y


def _build(kind: str):
    import torch
    from torch import nn

    class TaxLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(N_ACT_TOK + len(OUT_TAGS) + 2, 100, num_layers=2, batch_first=True)
            self.head = nn.Linear(100, len(ACTIONS))

        def forward(self, acts, outs, turn):
            pos = torch.linspace(1.0, 0.0, acts.shape[1], device=acts.device)
            x = torch.cat([nn.functional.one_hot(acts, N_ACT_TOK).float(),
                           nn.functional.one_hot(outs, len(OUT_TAGS)).float(),
                           pos.expand(acts.shape[0], -1).unsqueeze(-1),
                           turn.unsqueeze(1).expand(-1, acts.shape[1], -1)], -1)
            h, _ = self.lstm(x)
            return self.head(h[:, -1])

    class GRUModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.ea = nn.Embedding(N_ACT_TOK, 32, padding_idx=PAD)
            self.eo = nn.Embedding(len(OUT_TAGS), 8)
            self.gru = nn.GRU(41, 128, batch_first=True)
            self.head = nn.Linear(128, len(ACTIONS))

        def forward(self, acts, outs, turn):
            x = torch.cat([self.ea(acts), self.eo(outs),
                           turn.unsqueeze(1).expand(-1, acts.shape[1], -1)], -1)
            h, _ = self.gru(x)
            return self.head(h[:, -1])

    class TransformerModel(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.ea = nn.Embedding(N_ACT_TOK, d, padding_idx=PAD)
            self.eo = nn.Embedding(len(OUT_TAGS), d)
            self.ep = nn.Embedding(MAX_LEN + 1, d)
            self.et = nn.Linear(1, d)
            layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)
            self.head = nn.Linear(d, len(ACTIONS))

        def forward(self, acts, outs, turn):
            pos = torch.arange(acts.shape[1], device=acts.device)
            x = self.ea(acts) + self.eo(outs) + self.ep(pos) + self.et(turn).unsqueeze(1)
            h = self.enc(x, src_key_padding_mask=acts.eq(PAD))
            return self.head(h[:, -1])       # the last position is always the newest token

    return {"lstm_tax": TaxLSTM, "gru": GRUModel, "transformer": TransformerModel}[kind]()


def train_neural(kind, fit, val, test, seed, epochs=30, patience=3, batch=256, lr=1e-3):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _build(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    fa, fo, ft, fy = _tensors(fit)
    va, vo, vt, vy = _tensors(val)
    ta, to, tt, _ = _tensors(test)
    g = torch.Generator().manual_seed(seed)

    def logits(a, o, t):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(a[i:i + 4096], o[i:i + 4096], t[i:i + 4096])
                              for i in range(0, len(a), 4096)])

    best, best_state, stale, curve = -1.0, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(fy), generator=g)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(fa[idx], fo[idx], ft[idx]), fy[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        f1 = common.evaluate(vy.numpy(), logits(va, vo, vt).argmax(1).numpy())["macro_f1"]
        curve.append(f1)
        if f1 > best:
            best, stale = f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    probs = torch.softmax(logits(ta, to, tt), -1).numpy()
    return probs.argmax(1), probs, {"val_curve": curve, "best_val_macro_f1": best}


# --------------------------------------------------------------------------- #
# Nearest neighbours on TF-IDF
# --------------------------------------------------------------------------- #
def knn_tfidf(fit, test, k=5):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60_000, sublinear_tf=True,
                          dtype=np.float32)
    Xf = vec.fit_transform([e["text"] for e in fit])
    Xt = vec.transform([e["text"] for e in test])
    fy = np.array([e["label"] for e in fit])
    finst = [e.get("instance") for e in fit]
    preds, top_sim, sibling = [], [], []
    for i in range(0, Xt.shape[0], 1000):
        S = (Xt[i:i + 1000] @ Xf.T).toarray()
        nn_idx = np.argpartition(-S, k, axis=1)[:, :k]
        for r, cand in enumerate(nn_idx):
            sims = S[r, cand]
            order = cand[np.argsort(-sims)]
            votes = collections.Counter()
            for j in order:
                votes[fy[j]] += S[r, j]
            preds.append(votes.most_common(1)[0][0])
            top_sim.append(float(S[r, order[0]]))
            sibling.append(bool(test[i + r].get("instance") is not None
                                and finst[order[0]] == test[i + r].get("instance")))
    return np.array(preds), np.array(top_sim), np.array(sibling)


# --------------------------------------------------------------------------- #
NAMES = {
    "markov2": "Second-order Markov with backoff",
    "markov3": "Third-order Markov with backoff",
    "lstm_tax": "LSTM next-activity model (Tax et al.)",
    "gru": "GRU over action history",
    "transformer": "Transformer over action history",
    "knn_tfidf": "Nearest neighbours on TF-IDF of full state",
}


def main():
    from baselines import load_examples
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["sim", "real"], default="sim")
    ap.add_argument("--split", default="group")
    ap.add_argument("--real_path", default=os.path.join(common.WORK, "real", "snapshots.jsonl"))
    ap.add_argument("--label", default="", help="name used in output files (default: corpus)")
    ap.add_argument("--salt", type=int, default=common.SEED)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--only", default="", help="comma list of model names")
    args = ap.parse_args()
    split_tag = args.split if args.salt == common.SEED else "%s_salt%d" % (args.split, args.salt)
    seeds = [int(s) for s in args.seeds.split(",")]
    only = {s for s in args.only.split(",") if s}

    ex = load_examples(args.corpus, args.split, args.real_path, args.salt)
    fit = [e for e in ex if e["part"] == "fit"]
    val = [e for e in ex if e["part"] == "val"]
    test = [e for e in ex if e["part"] == "test"]
    y = np.array([e["label"] for e in test])
    clusters = [e["cluster"] for e in test]
    print("%s/%s: fit %d, val %d, test %d" % (args.label or args.corpus, split_tag, len(fit), len(val), len(test)),
          flush=True)
    pred_dir = os.path.join(common.WORK, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    out = {"corpus": args.corpus, "split": args.split, "salt": args.salt,
           "rows": {"fit": len(fit), "val": len(val), "test": len(test)}, "baselines": []}

    def record(name, seed, pred, extra=None, probs=None):
        sc = common.evaluate(y, pred)
        ci = common.cluster_bootstrap(y, pred, clusters, n_boot=1000)
        stem = "%s_%s_%s_s%d" % (args.label or args.corpus, split_tag, name, seed)
        np.save(os.path.join(pred_dir, stem + ".npy"), np.asarray(pred, dtype=np.int16))
        if probs is not None:
            np.save(os.path.join(pred_dir, stem + "_probs.npy"), probs.astype(np.float32))
        print("  %-12s seed %d  acc %.4f  macroF1 %.4f" % (name, seed, sc["accuracy"], sc["macro_f1"]),
              flush=True)
        return {"seed": seed, "accuracy": sc["accuracy"], "macro_f1": sc["macro_f1"], "f1": sc["f1"],
                **ci, **(extra or {})}

    for name in NAMES:
        if only and name not in only:
            continue
        t0 = time.time()
        runs = []
        if name.startswith("markov"):
            m = MarkovBackoff(int(name[-1])).fit([e["hist"] for e in fit], [e["label"] for e in fit])
            runs.append(record(name, seeds[0], m.predict([e["hist"] for e in test])))
        elif name == "knn_tfidf":
            pred, top_sim, sibling = knn_tfidf(fit, test)
            np.save(os.path.join(pred_dir, "%s_%s_knn_topsim.npy" % (args.label or args.corpus, split_tag)), top_sim)
            np.save(os.path.join(pred_dir, "%s_%s_knn_sibling.npy" % (args.label or args.corpus, split_tag)), sibling)
            runs.append(record(name, seeds[0], pred, {"sibling_share": float(sibling.mean()),
                                                      "top_sim_mean": float(top_sim.mean())}))
        else:
            for s in seeds:
                pred, probs, info = train_neural(name, fit, val, test, s)
                runs.append(record(name, s, pred, info, probs))
        acc = [r["accuracy"] for r in runs]
        f1 = [r["macro_f1"] for r in runs]
        out["baselines"].append({"name": NAMES[name], "key": name, "runs": runs,
                                 "accuracy_mean": float(np.mean(acc)), "accuracy_std": float(np.std(acc)),
                                 "macro_f1_mean": float(np.mean(f1)), "macro_f1_std": float(np.std(f1)),
                                 "seconds": time.time() - t0})
    with io.open(os.path.join(pred_dir, "%s_%s_seq_test_ids.json" % (args.label or args.corpus, split_tag)), "w",
                 encoding="utf-8") as f:
        json.dump({"ids": [e["id"] for e in test], "labels": y.tolist(), "clusters": clusters}, f)
    tag = "seqbase_%s_%s" % (args.label or args.corpus, split_tag)
    if only:
        tag += "_only_" + "_".join(sorted(only))
    common.save_json(tag, out)


if __name__ == "__main__":
    main()

"""Numerical check of the exactness argument for vocabulary pruning (Section IV-C).

Fine-tunes the unpruned and the pruned base encoder side by side, in double
precision on the CPU, from the same seed, the same random stream, and the same
batches, and compares their test logits on in-vocabulary snapshots. The
argument predicts agreement up to rounding error. Random-number use is aligned:
the pruned path draws once to initialize its new embedding table, so the full
path makes the same draw and discards it.

    python experiments/pruning_check.py
"""
from __future__ import annotations

import os
import random
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common  # noqa: E402
from train_encoder import build_pruned_vocab, collate, length_grouped_batches, prune_embeddings  # noqa: E402

MODEL = "FacebookAI/xlm-roberta-base"
SEED = 42
STEPS = 100
BATCH = 8
N_TEST = 200


def small_config():
    """XLM-RoBERTa architecture with the full 250,002-entry vocabulary, scaled down in depth and width.

    The exactness argument does not depend on depth or width, and the small body
    keeps double-precision training of the unpruned model within CPU memory.
    """
    from transformers import XLMRobertaConfig
    return XLMRobertaConfig(vocab_size=250002, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                            intermediate_size=128, max_position_embeddings=514, type_vocab_size=1,
                            pad_token_id=1, bos_token_id=0, eos_token_id=2, num_labels=len(common.ACTIONS))


def run(variant, fit_ids, fit_y, test_ids, old_ids, old2new, unk_new, pad_new, pad_full):
    from transformers import XLMRobertaForSequenceClassification
    torch.manual_seed(SEED)
    random.seed(SEED)
    model = XLMRobertaForSequenceClassification(small_config())
    d = model.get_input_embeddings().weight.shape[1]
    if variant == "pruned":
        model = prune_embeddings(model, old_ids)          # draws once for the new table
        enc = lambda seqs: [[old2new.get(t, unk_new) for t in s] for s in seqs]
        pad = pad_new
    else:
        nn.Embedding(len(old_ids), d)                     # the same draw, discarded
        enc = lambda seqs: seqs
        pad = pad_full
    model = model.double()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    rng = random.Random(SEED)
    batches = length_grouped_batches([len(s) for s in fit_ids], BATCH, rng)[:STEPS]
    y = torch.tensor(fit_y)
    for b in batches:
        ids, att = collate(enc([fit_ids[i] for i in b]), pad, "cpu")
        loss = nn.functional.cross_entropy(model(input_ids=ids, attention_mask=att).logits, y[b])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        out = []
        for s in test_ids:
            ids, att = collate(enc([s]), pad, "cpu")
            out.append(model(input_ids=ids, attention_mask=att).logits[0].numpy())
    return np.stack(out)


def main():
    from agentstep.serialize import serialize
    from transformers import AutoTokenizer
    torch.set_num_threads(8)
    rows, truth = common.load_sim()
    parts = common.three_way_split([common.sim_group(r["id"]) for r in rows])
    tok = AutoTokenizer.from_pretrained(MODEL)
    fit_rows = [r for r, p in zip(rows, parts) if p == "fit"]
    test_rows = [r for r, p in zip(rows, parts) if p == "test"]
    fit_all = tok([serialize(r) for r in fit_rows], truncation=True, max_length=384)["input_ids"]
    old_ids, old2new = build_pruned_vocab(fit_all, tok)
    pick = random.Random(SEED).sample(range(len(fit_rows)), STEPS * BATCH)
    fit_ids = [fit_all[i] for i in pick]
    fit_y = [common.A2I[truth[fit_rows[i]["id"]]] for i in pick]
    test_all = tok([serialize(r) for r in test_rows[:2000]], truncation=True, max_length=384)["input_ids"]
    test_ids = [s for s in test_all if all(t in old2new for t in s)][:N_TEST]   # in-vocabulary inputs

    t0 = time.time()
    full = run("full", fit_ids, fit_y, test_ids, old_ids, old2new, old2new[tok.unk_token_id],
               old2new[tok.pad_token_id], tok.pad_token_id)
    pruned = run("pruned", fit_ids, fit_y, test_ids, old_ids, old2new, old2new[tok.unk_token_id],
                 old2new[tok.pad_token_id], tok.pad_token_id)
    diff = float(np.abs(full - pruned).max())
    res = {"model": "XLM-RoBERTa architecture, 2 layers, width 64, full 250,002-entry vocabulary", "steps": STEPS, "batch": BATCH, "test_snapshots": len(test_ids),
           "precision": "float64", "max_abs_logit_diff": diff,
           "argmax_agreement": float((full.argmax(1) == pruned.argmax(1)).mean()),
           "logit_scale": float(np.abs(full).max()), "seconds": time.time() - t0}
    common.save_json("pruning_check", res)
    print(res)


if __name__ == "__main__":
    main()

"""Fine-tune a multilingual encoder for next-action prediction, with a full recipe.

Every run records its configuration, the split sizes, the out-of-vocabulary
rates, per-epoch validation scores and the logits it produced, so each number
in the paper can be recomputed from the saved files.

Model selection uses the validation groups only; test logits are stored for
the epoch with the best validation macro-F1 and are never used for selection.

Examples
--------
    python experiments/train_encoder.py --corpus sim --model FacebookAI/xlm-roberta-large \
        --scheme v1 --prune 1 --seed 42 --tag sim_large_v1_s42
    python experiments/train_encoder.py --corpus real --model FacebookAI/xlm-roberta-large \
        --prune 1 --seed 42 --max_len 512 --tag real_large_s42
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common  # noqa: E402
from common import ACTIONS, A2I  # noqa: E402

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def sim_examples(scheme: str, split: str, salt: int = common.SEED):
    from agentstep.serialize import serialize
    rows, truth = common.load_sim()
    ids = [r["id"] for r in rows]
    if split == "group":
        keys = [common.sim_group(i) for i in ids]
        parts = common.three_way_split(keys, seed=salt)
        common.assert_disjoint(keys, parts)
    elif split == "row":
        parts = common.row_level_split(len(ids), seed=salt)
    else:
        raise ValueError(split)
    clusters = [common.session_of(i) for i in ids]
    texts = [serialize(r, scheme) for r in rows]
    labels = [A2I[truth[i]] for i in ids]
    extra = {"texts_other_schemes": {}}
    if split == "group":
        # The serialization coupling experiment feeds the same weights every other scheme.
        for s in ("v1", "v2", "v3", "v4"):
            if s != scheme:
                extra["texts_other_schemes"][s] = [serialize(r, s) for r in rows]
    return ids, texts, labels, parts, clusters, extra


def real_examples(split: str, path: str, salt: int = common.SEED):
    ids, texts, labels, keys, clusters, rows = [], [], [], [], [], []
    key_name = {"group": "repo", "repo": "repo", "instance": "instance", "traj": "traj"}.get(split)
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["id"])
            texts.append(r["text"])
            labels.append(A2I[r["label"]])
            clusters.append(r["traj"])
            keys.append(r[key_name] if key_name else r["id"])
            rows.append({k: r[k] for k in ("id", "traj", "instance", "repo")})
    if split == "row":
        parts = common.row_level_split(len(ids), seed=salt)
    elif split.startswith("leak_"):
        from leak_split import leak_parts
        parts = leak_parts(rows, split[len("leak_"):], seed=salt)
    else:
        parts = common.three_way_split(keys, seed=salt)
        common.assert_disjoint(keys, parts)
    return ids, texts, labels, parts, clusters, {"texts_other_schemes": {}}


# Field ablation for the real-trajectory scheme r1 (fields in this order:
# [TURN] n [REPO] r, [TASK], [HIST], then optionally [LAST] and [OBS]).
# The issue text and observations may contain newlines, so a field runs to
# the next field tag at the start of a line, not to the end of its own line.
_FIELD_RE = {
    "REPO": re.compile(r" \[REPO\] [^\n]*"),
    "TASK": re.compile(r"\n\[TASK\] .*?(?=\n\[(?:HIST|LAST|OBS)\] |\Z)", re.S),
    "HIST": re.compile(r"\n\[HIST\] .*?(?=\n\[(?:LAST|OBS)\] |\Z)", re.S),
    "LASTOBS": re.compile(r"\n\[LAST\] .*\Z", re.S),
}


def drop_field(text: str, field: str) -> str:
    """Remove one r1 field from a serialized real snapshot (input ablation, R1.4)."""
    return _FIELD_RE[field].sub("", text, count=1)


def select_best(curve) -> int:
    """Index of the evaluation with the highest validation macro-F1; earliest on ties.

    Only validation scores are read, so test scores can never steer selection.
    """
    best, best_i = -1.0, 0
    for i, rec in enumerate(curve):
        if rec["val_macro_f1"] > best:
            best, best_i = rec["val_macro_f1"], i
    return best_i


# --------------------------------------------------------------------------- #
# Vocabulary pruning
# --------------------------------------------------------------------------- #
def build_pruned_vocab(fit_ids, tokenizer):
    """Keep every subword seen in the fitting split plus all special tokens."""
    keep = set()
    for seq in fit_ids:
        keep.update(seq)
    keep.update(tokenizer.all_special_ids)
    old = sorted(keep)
    old2new = {o: n for n, o in enumerate(old)}
    return old, old2new


def remap(seqs, old2new, unk_new):
    out, oov, total = [], 0, 0
    for s in seqs:
        m = [old2new.get(t, unk_new) for t in s]
        oov += sum(1 for t in s if t not in old2new)
        total += len(s)
        out.append(m)
    return out, (oov / total if total else 0.0)


def prune_embeddings(model, old_ids):
    emb = model.get_input_embeddings()
    w = emb.weight.data[torch.tensor(old_ids, dtype=torch.long)].clone()
    new = nn.Embedding(len(old_ids), w.shape[1], padding_idx=None)
    new.weight.data.copy_(w)
    model.set_input_embeddings(new)
    model.config.vocab_size = len(old_ids)
    return model


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #
def length_grouped_batches(lengths, batch_size, rng, mega=50):
    """Shuffle, then sort inside mega-batches by length to reduce padding."""
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    batches = []
    chunk = batch_size * mega
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: lengths[i])
        batches.extend(part[j:j + batch_size] for j in range(0, len(part), batch_size))
    rng.shuffle(batches)
    return batches


def collate(seqs, pad_id, device):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, :len(s)] = 1
    return ids.to(device, non_blocking=True), att.to(device, non_blocking=True)


@torch.no_grad()
def predict_logits(model, seqs, pad_id, device, batch_size=32, dtype=torch.bfloat16):
    model.eval()
    if device.startswith("cuda"):
        # Release cached training buffers first: on Windows, allocations beyond the
        # card's memory silently spill to system memory and run many times slower.
        torch.cuda.empty_cache()
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = np.zeros((len(seqs), len(ACTIONS)), dtype=np.float32)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        ids, att = collate([seqs[i] for i in idx], pad_id, device)
        with torch.autocast("cuda", dtype=dtype, enabled=device.startswith("cuda")):
            logits = model(input_ids=ids, attention_mask=att).logits.float()
        out[idx] = logits.cpu().numpy()
    return out


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["sim", "real"], default="sim")
    ap.add_argument("--real_path", default=os.path.join(common.WORK, "real", "snapshots.jsonl"))
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-large")
    ap.add_argument("--scheme", default="v1")
    ap.add_argument("--split", default="group",
                    help="sim: group|row; real: repo|instance|traj|row")
    ap.add_argument("--prune", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--max_fit", type=int, default=0, help="cap on fitting rows (0 = all)")
    ap.add_argument("--save_model", type=int, default=0)
    ap.add_argument("--grad_ckpt", type=int, default=0,
                    help="recompute activations in the backward pass to fit long inputs in memory")
    ap.add_argument("--evals_per_epoch", type=int, default=1,
                    help="validation evaluations per epoch (learning curves, R1.4)")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many evaluations without a new best (0 = off)")
    ap.add_argument("--freeze_emb", type=int, default=0,
                    help="freeze the word embeddings and keep them out of the optimizer (R1.8)")
    ap.add_argument("--drop_field", default="", choices=["", "REPO", "TASK", "HIST", "LASTOBS"],
                    help="remove one r1 field from every real snapshot (input ablation)")
    ap.add_argument("--salt", type=int, default=common.SEED,
                    help="seed of the hash that assigns split units (R1.7)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(common.WORK, "runs", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if args.corpus == "sim":
        ids, texts, labels, parts, clusters, extra = sim_examples(args.scheme, args.split, args.salt)
    else:
        ids, texts, labels, parts, clusters, extra = real_examples(args.split, args.real_path, args.salt)
        if args.drop_field:
            texts = [drop_field(t, args.drop_field) for t in texts]

    fit = [i for i, p in enumerate(parts) if p == "fit"]
    val = [i for i, p in enumerate(parts) if p == "val"]
    test = [i for i, p in enumerate(parts) if p == "test"]
    if args.max_fit and len(fit) > args.max_fit:
        rng0 = random.Random(common.SEED)
        fit = sorted(rng0.sample(fit, args.max_fit))
    print("rows: fit %d | val %d | test %d" % (len(fit), len(val), len(test)), flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    enc = tok(texts, truncation=True, max_length=args.max_len, add_special_tokens=True)["input_ids"]
    lengths_all = [len(e) for e in enc]
    truncated = sum(1 for e in enc if len(e) >= args.max_len) / len(enc)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(ACTIONS),
        id2label={i: a for i, a in enumerate(ACTIONS)}, label2id=A2I)
    n_params_full = sum(p.numel() for p in model.parameters())
    vocab_full = model.get_input_embeddings().weight.shape[0]

    # other serialization schemes are only ever scored, so only test rows are encoded
    other_enc = {s: tok([t[i] for i in test], truncation=True, max_length=args.max_len)["input_ids"]
                 for s, t in extra["texts_other_schemes"].items()}

    oov = {}
    pad_id = tok.pad_token_id
    if args.prune:
        old_ids, old2new = build_pruned_vocab([enc[i] for i in fit], tok)
        unk_new = old2new[tok.unk_token_id]
        pad_id = old2new[tok.pad_token_id]
        mapped, _ = remap(enc, old2new, unk_new)
        for name, idx in (("fit", fit), ("val", val), ("test", test)):
            _, oov[name] = remap([enc[i] for i in idx], old2new, unk_new)
        for s in other_enc:
            other_enc[s], oov["test_" + s] = remap(other_enc[s], old2new, unk_new)
        enc = mapped
        model = prune_embeddings(model, old_ids)
        with io.open(os.path.join(out_dir, "vocab_old_ids.json"), "w", encoding="utf-8") as f:
            json.dump(old_ids, f)
    n_params = sum(p.numel() for p in model.parameters())
    vocab = model.get_input_embeddings().weight.shape[0]
    print("params %d (full %d), vocab %d (full %d), oov %s"
          % (n_params, n_params_full, vocab, vocab_full, oov), flush=True)

    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    if args.freeze_emb:
        model.get_input_embeddings().weight.requires_grad_(False)
    model.to(device)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for n, p in trainable if not any(k in n for k in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in trainable if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.999), eps=1e-8,
                            fused=device.startswith("cuda"))
    steps_per_epoch = math.ceil(len(fit) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warm = int(args.warmup * total_steps)

    def lr_at(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    loss_fn = nn.CrossEntropyLoss()
    fit_y = torch.tensor([labels[i] for i in fit], dtype=torch.long)
    rng = random.Random(args.seed)
    val_y = np.array([labels[i] for i in val])
    test_y = np.array([labels[i] for i in test])

    history, best = [], {"macro_f1": -1.0}
    curve, best_i, stale, stopped_early = [], -1, 0, False
    eval_every = math.ceil(steps_per_epoch / max(1, args.evals_per_epoch))
    best_state = None
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    step = 0

    def evaluate_val(epoch, b, n_batches, train_loss):
        nonlocal best, best_i, best_state, stale
        vl = predict_logits(model, [enc[i] for i in val], pad_id, device)
        vs = common.evaluate(val_y, vl.argmax(1))
        curve.append({"step": step, "epoch_frac": epoch - 1 + b / n_batches,
                      "val_macro_f1": vs["macro_f1"], "val_accuracy": vs["accuracy"],
                      "train_loss": train_loss})
        print("epoch %.2f  val acc %.4f  macroF1 %.4f"
              % (curve[-1]["epoch_frac"], vs["accuracy"], vs["macro_f1"]), flush=True)
        if vs["macro_f1"] > best["macro_f1"]:
            best = {"epoch": epoch, "step": step, "epoch_frac": curve[-1]["epoch_frac"],
                    "macro_f1": vs["macro_f1"], "accuracy": vs["accuracy"]}
            best_i, stale = len(curve) - 1, 0
            best_state = {k: v.detach().to("cpu", dtype=torch.float16).clone()
                          for k, v in model.state_dict().items()}
            np.save(os.path.join(out_dir, "val_logits.npy"), vl)
        else:
            stale += 1
        if device.startswith("cuda"):
            # Release the inference buffers before training resumes: with validation
            # inside an epoch, the large encoder otherwise runs out of memory on 12 GB.
            torch.cuda.empty_cache()
        model.train()
        return vs

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        batches = length_grouped_batches([lengths_all[i] for i in fit], args.batch, rng)
        run_loss, seen = 0.0, 0
        for b, bidx in enumerate(batches, 1):
            seqs = [enc[fit[i]] for i in bidx]
            ids_t, att = collate(seqs, pad_id, device)
            y = fit_y[bidx].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                logits = model(input_ids=ids_t, attention_mask=att).logits
            loss = loss_fn(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run_loss += loss.item() * len(bidx)
            seen += len(bidx)
            if b % 200 == 0 or b == len(batches):
                rate = seen / (time.time() - t0)
                print("epoch %d batch %d/%d loss %.4f  %.1f rows/s"
                      % (epoch, b, len(batches), run_loss / seen, rate), flush=True)
            if b % eval_every == 0 or b == len(batches):
                vs = evaluate_val(epoch, b, len(batches), run_loss / seen)
                if args.patience and stale >= args.patience:
                    stopped_early = True
                    break
        train_time = time.time() - t0
        history.append({"epoch": epoch, "train_loss": run_loss / seen, "train_seconds": train_time,
                        "val_accuracy": vs["accuracy"], "val_macro_f1": vs["macro_f1"]})
        if stopped_early:
            print("early stop after %d evaluations without improvement" % stale, flush=True)
            break
    assert best_i == select_best(curve), "best checkpoint must be the validation argmax"

    # restore the best epoch, then produce every test-side output from it
    model.load_state_dict({k: v.to(torch.float32) for k, v in best_state.items()})
    tl = predict_logits(model, [enc[i] for i in test], pad_id, device)
    np.save(os.path.join(out_dir, "test_logits.npy"), tl)
    ts = common.evaluate(test_y, tl.argmax(1))
    other = {}
    for s, seqs in other_enc.items():
        ol = predict_logits(model, seqs, pad_id, device)
        np.save(os.path.join(out_dir, "test_logits_%s.npy" % s), ol)
        os_ = common.evaluate(test_y, ol.argmax(1))
        other[s] = {"accuracy": os_["accuracy"], "macro_f1": os_["macro_f1"]}
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else 0.0

    with io.open(os.path.join(out_dir, "ids.json"), "w", encoding="utf-8") as f:
        json.dump({"val": [ids[i] for i in val], "test": [ids[i] for i in test],
                   "val_labels": val_y.tolist(), "test_labels": test_y.tolist(),
                   "test_clusters": [clusters[i] for i in test]}, f)
    if args.save_model:
        model.half().save_pretrained(os.path.join(out_dir, "model"))
        tok.save_pretrained(os.path.join(out_dir, "model"))

    summary = {
        "tag": args.tag, "args": vars(args), "device": torch.cuda.get_device_name(0)
        if device.startswith("cuda") else "cpu",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "rows": {"fit": len(fit), "val": len(val), "test": len(test)},
        "truncated_share": truncated,
        "tokens_mean": float(np.mean(lengths_all)), "tokens_max": int(max(lengths_all)),
        "params": n_params, "params_full": n_params_full, "vocab": vocab, "vocab_full": vocab_full,
        "oov": oov, "history": history, "best": best,
        "val_curve": curve, "best_step": best.get("step"), "stopped_early": stopped_early,
        "test": {"accuracy": ts["accuracy"], "macro_f1": ts["macro_f1"]},
        "test_other_schemes": other,
        "peak_gpu_gib": peak, "wall_seconds": time.time() - t_start,
    }
    with io.open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("TEST acc %.4f macroF1 %.4f | best epoch %d | %.1f min"
          % (ts["accuracy"], ts["macro_f1"], best["epoch"], (time.time() - t_start) / 60), flush=True)


if __name__ == "__main__":
    main()

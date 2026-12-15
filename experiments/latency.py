"""Latency and memory of the pruned encoder and of a full-vocabulary twin.

The twin scatters the pruned embedding rows back into the pretrained
250,002-row matrix, so both models share every weight except the unused rows
and compute the same function on in-vocabulary text. Every arm scores the
same held-out snapshots; batches group similar lengths, as in deployment.

    python experiments/latency.py --run sim_large_v1_s42
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common  # noqa: E402


def load_texts(ids, n):
    from agentstep.serialize import serialize
    rows, _ = common.load_sim()
    by_id = {r["id"]: r for r in rows}
    return [serialize(by_id[i], "v1") for i in ids[:n]]


def timed(model, tok, texts, device, batch, remap=None, repeats=3):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    runs = []
    with torch.inference_mode():
        for rep in range(repeats + 1):            # first pass warms up kernels and caches
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for s in range(0, len(order), batch):
                idx = order[s:s + batch]
                enc = tok([texts[i] for i in idx], truncation=True, max_length=384,
                          padding=True, return_tensors="pt")
                ids = enc["input_ids"]
                if remap is not None:
                    ids = torch.from_numpy(remap[ids.numpy()])
                model(input_ids=ids.to(device), attention_mask=enc["attention_mask"].to(device)).logits.cpu()
            if device == "cuda":
                torch.cuda.synchronize()
            if rep:
                runs.append((time.perf_counter() - t0) / len(texts))
    return statistics.median(runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="sim_large_v1_s42")
    ap.add_argument("--n_gpu", type=int, default=512)
    ap.add_argument("--n_cpu", type=int, default=32)
    args = ap.parse_args()
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    d = os.path.join(common.WORK, "runs", args.run)
    ids = json.load(io.open(os.path.join(d, "ids.json"), encoding="utf-8"))["test"]
    old_ids = json.load(io.open(os.path.join(d, "vocab_old_ids.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(os.path.join(d, "model"))
    remap = np.full(len(tok), old_ids.index(tok.unk_token_id), dtype=np.int64)
    for new, old in enumerate(old_ids):
        remap[old] = new

    pruned = AutoModelForSequenceClassification.from_pretrained(os.path.join(d, "model"), dtype=torch.float32)
    full = AutoModelForSequenceClassification.from_pretrained(
        "FacebookAI/xlm-roberta-large", num_labels=14, dtype=torch.float32)
    sd = {k: v for k, v in pruned.state_dict().items() if "word_embeddings" not in k}
    full.load_state_dict(sd, strict=False)
    with torch.no_grad():
        full.get_input_embeddings().weight[torch.tensor(old_ids)] = pruned.get_input_embeddings().weight
    count = lambda m: sum(p.numel() for p in m.parameters())

    texts_gpu = load_texts(ids, args.n_gpu)
    texts_cpu = texts_gpu[:args.n_cpu]
    out = {"run": args.run, "params_pruned": count(pruned), "params_full": count(full),
           "fp16_mb_pruned": count(pruned) * 2 / 2**20, "fp16_mb_full": count(full) * 2 / 2**20,
           "cpu": platform.processor(), "threads": torch.get_num_threads(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "n_gpu": len(texts_gpu), "n_cpu": len(texts_cpu), "rows": []}

    # agreement check on the timing sample: the twin must give the same answers
    with torch.inference_mode():
        enc = tok(texts_cpu, truncation=True, max_length=384, padding=True, return_tensors="pt")
        a = pruned(input_ids=torch.from_numpy(remap[enc["input_ids"].numpy()]),
                   attention_mask=enc["attention_mask"]).logits
        b = full(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
    out["twin_max_abs_logit_diff"] = float((a - b).abs().max())
    out["twin_argmax_agreement"] = float((a.argmax(1) == b.argmax(1)).float().mean())

    for name, model, rm in (("pruned", pruned, remap), ("full", full, None)):
        if torch.cuda.is_available():
            m = model.half().cuda()
            torch.cuda.reset_peak_memory_stats()
            for bs in (1, 8, 32, 64):
                s = timed(m, tok, texts_gpu, "cuda", bs, rm)
                out["rows"].append({"model": name, "device": "gpu_fp16", "batch": bs, "ms_per_snapshot": 1000 * s})
                print(name, "gpu", bs, "%.2f ms" % (1000 * s), flush=True)
            out["peak_gpu_mb_" + name] = torch.cuda.max_memory_allocated() / 2**20
            model = m.float().cpu()
            torch.cuda.empty_cache()
        for bs in (1, 8, 32):
            s = timed(model, tok, texts_cpu, "cpu", bs, rm, repeats=1)
            out["rows"].append({"model": name, "device": "cpu_fp32", "batch": bs, "ms_per_snapshot": 1000 * s})
            print(name, "cpu", bs, "%.1f ms" % (1000 * s), flush=True)
    common.save_json("latency", out)


if __name__ == "__main__":
    main()

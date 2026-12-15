"""A generative language model as next-action forecaster (reviewer comment R1.2).

The model receives the same serialized snapshot as the encoder, a list of the
14 actions as lettered options, and optionally five worked examples from the
fitting side, and answers with one letter. The forecast is the option letter
with the highest next-token probability, so every answer is valid and only one
forward pass is needed. That is the fastest way a generative model can forecast,
so the measured latency is a lower bound for generative forecasters.

    python experiments/llm_baseline.py --corpus real --split repo --n 1000
    python experiments/llm_baseline.py --corpus sim --split group --n 1000
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common  # noqa: E402
from common import ACTIONS  # noqa: E402

MEANING = {
    "read_file": "read one file", "grep_search": "search text in files",
    "list_directory": "list a folder", "glob_pattern": "match file names",
    "edit_file": "change part of a file", "write_file": "create a whole file",
    "apply_patch": "apply a patch", "run_bash": "run a shell command",
    "run_tests": "run tests", "lint_or_typecheck": "run a linter or type checker",
    "ask_user": "ask the user", "plan_task": "write a plan or think",
    "web_search": "search online", "respond_only": "reply in text only or finish",
}
OPTION_LETTERS = "ABCDEFGHIJKLMN"
MAX_CHARS = 4000


def llm_sample(ids: Sequence[str], labels: Sequence[int], n: int, seed: int = common.SEED,
               floor: int = 20) -> List[str]:
    """Deterministic test-side sample of size ``n``, stratified by label.

    Each label gets a share proportional to its frequency but at least ``floor``
    rows (or all of its rows if it has fewer), so rare actions are represented.
    """
    by = collections.defaultdict(list)
    for i, y in zip(ids, labels):
        by[y].append(i)
    for y in by:
        by[y].sort(key=lambda i: common.unit_hash(i, "llm", seed))
    total = len(ids)
    quota = {y: min(len(v), max(floor, round(n * len(v) / total))) for y, v in by.items()}
    order = sorted(by, key=lambda y: -len(by[y]))
    while sum(quota.values()) > n:
        for y in order:
            if sum(quota.values()) > n and quota[y] > min(len(by[y]), floor):
                quota[y] -= 1
    while sum(quota.values()) < n:
        for y in order:
            if sum(quota.values()) < n and quota[y] < len(by[y]):
                quota[y] += 1
    return [i for y in order for i in by[y][:quota[y]]]


def _options() -> str:
    return "\n".join("%s. %s: %s" % (OPTION_LETTERS[k], a, MEANING[a]) for k, a in enumerate(ACTIONS))


def build_prompt(text: str, shots: Sequence[Tuple[str, str]]) -> List[Dict[str, str]]:
    """Chat messages asking for the next action of a coding agent as one option letter."""
    system = ("You observe a coding agent working in a software repository. Given a snapshot of its "
              "state, forecast which kind of tool call the agent makes next. Options:\n" + _options() +
              "\nAnswer with the option letter only.")
    msgs = [{"role": "system", "content": system}]
    for t, a in shots:
        msgs.append({"role": "user", "content": "Snapshot:\n" + t[:MAX_CHARS]})
        msgs.append({"role": "assistant", "content": OPTION_LETTERS[ACTIONS.index(a)]})
    msgs.append({"role": "user", "content": "Snapshot:\n" + text[:MAX_CHARS]})
    return msgs


def chat_ids(tok, msgs):
    """Token ids (1 x length) of a chat prompt ending with the assistant turn header."""
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    return enc["input_ids"]


def pick_shots(fit, k: int = 5, seed: int = common.SEED):
    """k fitting rows with distinct labels, the most frequent labels first, chosen by hash."""
    freq = collections.Counter(e["label"] for e in fit)
    shots = []
    for y, _ in freq.most_common(k):
        cand = min((e for e in fit if e["label"] == y), key=lambda e: common.unit_hash(e["id"], "shot", seed))
        shots.append((cand["text"], ACTIONS[y]))
    return shots


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from baselines import load_examples
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["sim", "real"], default="real")
    ap.add_argument("--split", default="repo")
    ap.add_argument("--real_path", default=os.path.join(common.WORK, "real", "snapshots.jsonl"))
    ap.add_argument("--label", default="")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--shots", default="0,5")
    args = ap.parse_args()
    name = args.label or args.corpus

    ex = load_examples(args.corpus, args.split, args.real_path)
    fit = [e for e in ex if e["part"] == "fit"]
    test = [e for e in ex if e["part"] == "test"]
    keep = set(llm_sample([e["id"] for e in test], [e["label"] for e in test], args.n))
    sample = [e for e in test if e["id"] in keep]
    y = np.array([e["label"] for e in sample])

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="cuda:0",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    letter_ids = []
    for c in OPTION_LETTERS:
        t = tok.encode(c, add_special_tokens=False)
        assert len(t) == 1, c
        letter_ids.append(t[0])

    out = {"model": args.model, "corpus": name, "split": args.split, "n": len(sample),
           "ids": [e["id"] for e in sample], "labels": y.tolist(), "settings": {}}
    for k in [int(s) for s in args.shots.split(",")]:
        shots = pick_shots(fit, k) if k else []
        probs, times, ntok = [], [], []
        for j, e in enumerate(sample):
            ids_t = chat_ids(tok, build_prompt(e["text"], shots)).to("cuda:0")
            ntok.append(int(ids_t.shape[1]))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = model(input_ids=ids_t).logits[0, -1, letter_ids].float()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            probs.append(torch.softmax(logits, -1).cpu().numpy())
            if j % 200 == 0:
                print("%d-shot %d/%d  %.0f ms" % (k, j, len(sample), 1000 * np.median(times)), flush=True)
        probs = np.stack(probs)
        pred = probs.argmax(1)
        sc = common.evaluate(y, pred)
        top3 = float(np.mean([y[i] in np.argsort(-probs[i])[:3] for i in range(len(y))]))
        out["settings"]["%dshot" % k] = {
            "accuracy": sc["accuracy"], "macro_f1": sc["macro_f1"], "top3": top3,
            "latency_ms_median": 1000 * float(np.median(times)),
            "latency_ms_p90": 1000 * float(np.percentile(times, 90)),
            "prompt_tokens_median": float(np.median(ntok)), "probs": probs.tolist()}
        print("%d-shot: acc %.4f macroF1 %.4f top3 %.4f  latency %.0f ms"
              % (k, sc["accuracy"], sc["macro_f1"], top3, out["settings"]["%dshot" % k]["latency_ms_median"]),
              flush=True)
    common.save_json("llm_%s" % name, out)


if __name__ == "__main__":
    main()

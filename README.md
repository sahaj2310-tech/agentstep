# AgentStep

**Predict a coding agent's next action before it takes it.**

Give AgentStep a snapshot of an agent session — the workspace state, what the agent
has done so far, and what the user just asked — and it tells you which of 14 tool
actions comes next, with calibrated probabilities.

```console
$ agentstep predict -p "where is the retry logic defined?"

  grep_search     ██████████████                 48.7%
  list_directory  ██████████                     37.3%
  read_file       ███                            10.1%
  glob_pattern    █                               3.9%
```

Built on a fine-tuned **XLM-RoBERTa-large**, so it reads Korean and English prompts
equally well — the training corpus is 73% Korean. Held-out **macro-F1 0.783** across
all 14 actions.

---

## Install

```bash
git clone https://github.com/sahaj2310-tech/agentstep.git
cd agentstep
pip install -e .
```

Then drop the encoder weights into `models/encoder/` — see
[Getting the model weights](#getting-the-model-weights). Check everything is wired up:

```console
$ agentstep info
AgentStep 1.0.0
  model dir   /path/to/agentstep/models
  weights     present (626 MB)
  model       xlm-roberta-large, FGM adversarial training + distillation, vocab-pruned
  macro-F1    0.7826 (held-out)
  actions     14
  torch       2.14.0+cpu -> cpu
```

## Use it

### Python

```python
from agentstep import AgentStep

model = AgentStep()          # weights load on first predict, then stay cached

model.predict({"current_prompt": "where is the retry logic defined?"})
# 'grep_search'
```

Full distribution when you need confidence, not just a label:

```python
p = model.predict_proba(session)

p.action          # 'edit_file'
p.confidence      # 0.997
p.top(3)          # [('edit_file', 0.997), ('apply_patch', 0.003), ...]
p['run_tests']    # 4.1e-06
p == 'edit_file'  # True — compares as the action string
```

Batch methods take one padded forward pass instead of N. That is a win on GPU —
but measurably **not** on CPU, where batching is slower (see
[Performance](#performance)).

```python
actions = model.predict_batch(sessions)          # ['read_file', 'run_tests', ...]
probs   = model.predict_proba_batch(sessions)    # [Prediction, Prediction, ...]
```

If a prediction looks wrong, see exactly what the model saw:

```python
print(model.explain(session))
```

### Command line

```bash
agentstep predict examples/session.json      # bar chart for one snapshot
agentstep predict -p "run the linter"        # ad-hoc, no file needed
agentstep predict session.json --json        # machine-readable
agentstep predict session.json --show-input  # print the serialized model input

agentstep score sessions.jsonl -o out.csv    # batch scoring
agentstep score sessions.jsonl -o out.csv --probabilities   # + a column per action
agentstep score sessions.jsonl -o out.csv --labels truth.csv  # + accuracy & macro-F1

agentstep autolabel logs.jsonl -o labels.csv # derive labels from your own logs
agentstep info                               # model / environment status
agentstep actions                            # list the 14 actions
```

`predict` accepts `.json` (one object or a list), `.jsonl`, or `-` for stdin.

---

## Input format

Every field is optional. Missing keys are tolerated — `{"current_prompt": "..."}`
alone is valid input, and the model falls back on priors for whatever is absent.

```jsonc
{
  "id": "sess_example-step_04",              // optional; "<session>-step_<n>"
  "session_meta": {
    "user_tier": "pro",                      // free | pro | enterprise
    "language_pref": "en",                   // en | ko | mixed
    "budget_tokens_remaining": 88400,
    "turn_index": 4,
    "elapsed_session_sec": 612,
    "workspace": {
      "language_mix": {"py": 0.71, "yaml": 0.16, "md": 0.13},
      "loc": 24310,
      "git_dirty": true,
      "open_files": ["src/auth/session.py", "tests/test_auth.py"],
      "last_ci_status": "failed"             // passed | failed | none
    }
  },
  "history": [                               // oldest first
    {"role": "user", "content": "the auth tests started failing"},
    {"role": "assistant_action", "name": "run_tests",
     "args": {"target": "tests/test_auth.py"},
     "result_summary": "3 failed, 18 passed"}
  ],
  "current_prompt": "looks like token expiry is off by an hour — fix it"
}
```

### The 14 actions

| | | | |
|---|---|---|---|
| `read_file` | `grep_search` | `list_directory` | `glob_pattern` |
| `edit_file` | `write_file` | `apply_patch` | `run_bash` |
| `run_tests` | `lint_or_typecheck` | `ask_user` | `plan_task` |
| `web_search` | `respond_only` | | |

---

## How it works

**One snapshot → one text string → one classification.** The whole trick is in how
the snapshot gets flattened.

### 1. Serialization — [`agentstep/serialize.py`](agentstep/serialize.py)

A session snapshot is a nested dict of numbers, flags, file lists and message
history. `serialize()` turns it into a single tagged string:

```
[TIER] pro [LANG] en [TURN] 4 [CI] failed [GIT] dirty [BUDGET] mid [LOC] mid [ELAPSED] mid
[LM] py:0.71 yaml:0.16 md:0.13
[FILES] src/auth/session.py tests/test_auth.py
[HIST] run_tests(mixed) > read_file(ok) > grep_search(hit)
[LAST_USER] the auth tests started failing after my last change
[PROMPT] looks like the token expiry is off by an hour — fix it
```

Two decisions do the heavy lifting:

- **Numbers become buckets.** `budget_tokens_remaining: 88400` → `[BUDGET] mid`.
  A language model has no useful prior on the literal string `88400`, but `mid` is
  a token it can actually learn a decision boundary on.
- **Outcomes become tags.** A `result_summary` of `"3 failed, 18 passed"` collapses
  to `mixed`; `"7 matches in 2 files"` to `hit`; a clean run to `pass`. What matters
  for predicting the next action is *how it went*, not the exact counts — and the
  compression buys back tokens for the prompt, which is by far the strongest signal.

This function is frozen. It ran during training, so changing it shifts the input
distribution away from what the encoder was fitted on and quietly degrades accuracy
with no error. Four schemes (`v1`–`v4`) exist for retraining experiments; the
shipped model is `v1` and pins it.

### 2. Classification — [`agentstep/predictor.py`](agentstep/predictor.py)

The string goes through a fine-tuned **XLM-RoBERTa-large** (24 layers, 1024 hidden)
with a 14-way head. Two things worth knowing:

- **Adversarial training + distillation.** The encoder was fine-tuned with FGM
  (perturbing embeddings during training so the model can't lean on brittle
  surface cues), then distilled.
- **The vocabulary is pruned, so token IDs must be remapped.** The embedding matrix
  was cut from 250 002 rows to **8 629** — only the tokens this domain actually
  produces. That drops ~247M parameters: the model goes from ~560M to **312,738,830**,
  and the embedding table from 92% of the weights down to 2.8%. The *tokenizer* was
  left intact, so the IDs it emits don't match the pruned matrix. Every batch is
  translated through `vocab_remap.json` before the forward pass, with unknown IDs
  falling to `<unk>`. Get this wrong and you get confident nonsense, not an error.

Inference sorts inputs by length so each batch pads to a tight width, and uses fp16
on GPU.

### 3. Auto-labelling — [`agentstep/autolabel.py`](agentstep/autolabel.py)

A separate utility, not part of prediction. It exploits a structural property of
session logs:

> The action an agent took at step *n* is recorded in the `history` of that same
> session's step *n+d* snapshot — as the *d*-th-from-last `assistant_action`.

So given raw logs of complete sessions, you can **derive** the correct next-action
for most snapshots mechanically, with no annotator. When it returns an answer, that
answer is right by construction — measured at 100% precision on the training
corpus, covering ~86.5% of rows. Only the final snapshot of each session is unresolvable,
since nothing comes after it.

Use it to turn your own agent logs into a training or evaluation set:

```bash
agentstep autolabel my_logs.jsonl -o labels.csv
agentstep score my_logs.jsonl -o preds.csv --labels labels.csv
```

### Optional gradient-boosting model

[`agentstep/features.py`](agentstep/features.py) builds ~100 engineered features
(last/previous action one-hots, per-action counts, prompt lexical cues, CI/git/budget
flags) plus a TF-IDF → SVD text block, for an XGBoost model that can be blended with
the encoder. **It is off** — `model_config.json` sets `has_gbm: false`, because the
encoder alone scored higher. The code path stays so enabling a blend needs no new
code: train a GBM, drop `gbm.json` and `text_vectorizer.pkl` into `models/`, and set
`has_gbm: true` with `w_encoder` below 1.0.

---

## Repo layout

```
agentstep/
├── __init__.py        public API: AgentStep, Prediction, ALL_ACTIONS
├── predictor.py       the model — loading, batching, vocab remap
├── serialize.py       snapshot → text (frozen; matches training)
├── autolabel.py       derive labels from later steps of the same session
├── features.py        engineered features for the optional GBM
└── cli.py             the agentstep command
models/
├── model_config.json  action order, weights, feature switches
└── encoder/           fine-tuned weights + tokenizer
examples/
└── session.json       a complete, annotated input snapshot
```

## Getting the model weights

`models/encoder/model.safetensors` is 626 MB and is **not** in this repo — GitHub
caps files at 100 MB. Everything else the encoder needs (tokenizer, config,
vocab remap) *is* committed, so you only need that one file.

Place it at `models/encoder/model.safetensors`, or point AgentStep elsewhere:

```bash
export AGENTSTEP_MODEL_DIR=/path/to/models
# or
agentstep predict session.json --model-dir /path/to/models
```

`agentstep info` reports whether the weights were found.

## Dataset

The session corpus AgentStep was fitted on is **not** redistributed here.
The repo ships the code, the model configuration and the tokenizer, and
`examples/session.json` documents the input format completely — that is
enough to run predictions and to build your own corpus.

To train or evaluate on your own agent logs, point `autolabel` at them:

```bash
agentstep autolabel my_logs.jsonl -o labels.csv
agentstep score my_logs.jsonl -o preds.csv --labels labels.csv
```

## Performance

The shipped checkpoint holds 312,738,830 parameters, and that dominates everything
else. (Stock XLM-RoBERTa-large is ~560M; pruning the vocabulary removed ~247M
embedding parameters — see below.) Measured on CPU, no GPU on the test machine:

| | CPU |
|---|---|
| model load, once per process | ~11 s |
| one prediction | ~1.9 s |
| batch size 1 | 1.85 s per snapshot |
| batch size 4 | 1.89 s per snapshot |
| batch size 16 | 2.63 s per snapshot |
| batch size 32 | 2.78 s per snapshot |

Measured over the same 32 snapshots for every batch size.

**On CPU, batching makes it slower** — 50% slower at batch 32 than at batch 1.
A batch pads to its longest member, so short snapshots carry filler tokens through
all 24 layers, and a CPU gets no parallelism back in exchange. Length sorting
reduces the waste but cannot remove it. So on CPU, leave `batch_size=1`.

CPU is fine for interactive use and impractical for bulk either way — a few
thousand snapshots means hours. Use a GPU for that, where batching does pay off:

```bash
agentstep score sessions.jsonl -o out.csv --device cuda
```

On GPU the model runs in fp16 and batching pays off properly. Build one `AgentStep`
and reuse it either way — the 11 s load happens once, not per call.

The GPU claims here follow from how the hardware works; no GPU was available to
measure them. The CPU numbers above are measured.

## Requirements

Python ≥ 3.9, plus `torch`, `transformers`, `sentencepiece`, `numpy`.

```bash
pip install -e .            # runtime
pip install -e ".[gbm]"     # + scikit-learn/xgboost, only for the optional GBM
```

## License

MIT — see [LICENSE](LICENSE).

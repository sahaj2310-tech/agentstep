# Experiments for the IEEE Access manuscript

This folder reproduces every number, table and figure in
`Paper/IEEE_Access/main.tex`. Each script writes JSON into `experiments/results/`;
`make_numbers.py` turns those files into the LaTeX macros and table snippets the
manuscript reads, so the paper cannot quote a number that was not produced here.

## 1. Data

Neither corpus is redistributed.

| Corpus | Source | Where to put it |
|---|---|---|
| Simulated benchmark (70,000 labeled snapshots) | DACON, 2026 AI·SW-Centered University Digital Competition, AI track: https://dacon.io/competitions/official/236694 | `data/train.jsonl`, `data/train_labels.csv` |
| Real OpenHands trajectories (67,074 runs) | https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories (CC BY 4.0) | any folder; pass `--parquet` |
| Real SWE-agent trajectories (80,036 runs, 80,035 with at least one assistant turn; label-recovery check only) | https://huggingface.co/datasets/nebius/SWE-agent-trajectories (CC BY 4.0) | any folder; pass `--dir` |

## 2. Environment

Python 3.13, PyTorch 2.14.1 with CUDA 13.0, Transformers 5.16.1, scikit-learn 1.9.0,
XGBoost 3.4.1, NumPy 2.5.2, SciPy 1.18.1, Matplotlib 3.11.1, PyArrow. The encoders
are `FacebookAI/xlm-roberta-large` and `FacebookAI/xlm-roberta-base`.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv/Scripts/python -m pip install transformers==5.16.1 scikit-learn==1.9.0 xgboost==3.4.1 \
    numpy==2.5.2 scipy==1.18.1 matplotlib==3.11.1 sentencepiece pyarrow
# only for the Word export (step 14)
.venv/Scripts/python -m pip install pypandoc_binary==1.17 python-docx==1.2.0 pymupdf==2.0
```

Large intermediate files (parsed snapshots, logits, saved models) go to
`$AGENTSTEP_WORK` (default `~/.agentstep_work`).

Hardware used: one NVIDIA GeForce RTX 3060 (12 GB), Intel Core i5-14400F, 16 GB RAM,
Windows 11. On Windows, keep GPU memory below the card's capacity; allocations
beyond it spill to system memory and slow training sharply.

## 3. Order of the scripts

| Step | Command | Produces |
|---|---|---|
| 1 | `python experiments/corpus_profile.py` | `results/corpus_profile.json`: generator regularities of the simulated corpus |
| 2 | `python experiments/label_recovery.py` | `results/label_recovery_sim.json`: coverage curve, test-set and release audits |
| 3 | `python experiments/real_corpus.py --parquet <trajectories.parquet>` | `results/real_profile.json`, `$AGENTSTEP_WORK/real/snapshots.jsonl` |
| 4 | `python experiments/real_split_stats.py` | `results/real_split.json` |
| 5 | `python experiments/swe_agent_recovery.py --dir <folder>` | `results/swe_agent_recovery.json` |
| 6 | `python experiments/baselines.py --corpus sim --split group` (and `--split row`; `--corpus real --split repo`, `instance`, `traj`, `row`) | `results/baselines_*.json` |
| 7 | `bash experiments/run_queue.sh first`, then `second`, then `seeds` | encoder runs in `$AGENTSTEP_WORK/runs/<tag>/` |
| 8 | `python experiments/latency.py --run sim_large_v1_s42` | `results/latency.json` |
| 8b | `python experiments/pruning_check.py` | `results/pruning_check.json`: double-precision check that pruned and unpruned models train to identical logits |
| 9 | `python experiments/analyze.py` | `results/paper_numbers.json`: seed tables, bootstrap intervals, error and phase structure, phase-switch analysis, calibration, serialization coupling, split inflation (macro-F1, accuracy, and macro-F1 without actions under 0.1% of real turns), vocabulary transfer |
| 10 | `python experiments/figures.py` | `Paper/IEEE_Access/figures/*.pdf` |
| 11 | `python experiments/make_numbers.py` | `Paper/IEEE_Access/numbers.tex` and `tab_*.tex` |
| 12 | `python experiments/collect_runs.py` | `results/runs/<tag>/summary.json` (every argument, versions, split sizes, scores) and `train.log` for each encoder run |
| 13 | `python experiments/build_paper.py` | compiles the manuscript, writes the flattened `Paper/IEEE_Access/submission/`, and checks the submission rules |
| 14 | `python experiments/make_docx.py` | `Paper/AgentStep_IEEE_Access.docx`: the same manuscript as a Word file laid out like the PDF (IEEE Access page, two columns, editable equations). `Paper/AgentStep_IEEE_Access.pdf` is exported from this Word file (Save As PDF, PDF/A, so all fonts are embedded), which keeps the two submission files identical |
| 15 | `python experiments/make_supplement.py` | `Paper/Supplementary/`: the supplementary PDF (IEEE Access layout, every table generated from `results/`) and the code package `AgentStep_IEEE_Access_Code.zip` |

## 4. Splits

`common.py` defines the only split logic. A group key (session, or base scenario for
`sess_au_*` sessions; repository for real trajectories) goes to the test side when the
first eight hex digits of `sha256("42:test:<key>")` fall below 20% of the range, and to
the validation side when `sha256("42:val:<key>")` falls below 10%; all other keys are
used for fitting. The code asserts that no key crosses sides.

## 5. Encoder recipe

AdamW (0.9, 0.999, eps 1e-8), weight decay 0.01 except biases and layer norms, linear
warmup over 6% of updates then linear decay, peak learning rate 1e-5 (large) or 3e-5
(base), batch 16, gradient clipping 1.0, bfloat16 autocast, cross-entropy without class
weights, length-grouped batches, inputs truncated to 512 subwords for real trajectories and
for the transcript schemes v3 and v4 (384 otherwise), 3 epochs (2 for the large model on real trajectories,
with gradient checkpointing), best epoch chosen on validation macro-F1. Every run uses seed 42;
the base and large encoders on simulated sessions (scheme v1) and on the repository split of the
real trajectories, and the base encoder on their run split, are also trained with seeds 43 and 44.
Analyses that need the predictions of one model use the seed-42 run.
The vocabulary is pruned to the subwords of the fitting split before fine-tuning.

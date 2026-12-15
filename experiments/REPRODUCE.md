# Reproducing every number, table and figure

Every number in the manuscript is a LaTeX macro written by `make_numbers.py`
from a JSON file in `results/`. Each stage below writes the files that the
next stage reads. No data are redistributed; the public sources are listed in
the supplementary material.

## 1. Environment

- Python 3.13, PyTorch 2.14.1 (CUDA 13.0), Transformers 5.16.1,
  scikit-learn 1.9.0, XGBoost 3.4.1, PyArrow, PyMuPDF, openpyxl,
  bitsandbytes 0.51 and Accelerate 1.16 (LLM baseline only). Install with
  `pip install -r experiments/requirements.txt` (pinned versions).
- Hardware used: one NVIDIA GeForce RTX 3060 (12 GB) and an Intel Core
  i5-14400F with 16 GB of memory, under Windows 11.
- `AGENTSTEP_WORK` names a scratch folder for data, run outputs and logs.
  It defaults to `~/.agentstep_work`.
- `HF_HUB_OFFLINE=1` is set during training once the models are cached.

## 2. Data

| Corpus | Source | Where to put it |
|---|---|---|
| Simulated benchmark | competition training files `train.jsonl` and `train_labels.csv` | `data/` |
| OpenHands trajectories | `nebius/SWE-rebench-openhands-trajectories` (CC BY 4.0) | `$AGENTSTEP_WORK/raw/openhands/` |
| SWE-agent trajectories | `nebius/SWE-agent-trajectories` (CC BY 4.0) | `$AGENTSTEP_WORK/raw/sweagent/` |

    hf download nebius/SWE-rebench-openhands-trajectories --repo-type dataset --local-dir $AGENTSTEP_WORK/raw/openhands
    hf download nebius/SWE-agent-trajectories --repo-type dataset --local-dir $AGENTSTEP_WORK/raw/sweagent

## 3. Stages

| Step | Command | Writes | Time on the hardware above |
|---|---|---|---|
| Profile the simulated corpus | `python experiments/corpus_profile.py` | `results/corpus_profile.json` | 1 min |
| Label recovery on the simulated corpus | `python experiments/label_recovery.py` | `results/label_recovery_sim*.json` | 1 min |
| OpenHands corpus, profile and recovery | `python experiments/real_corpus.py --parquet $AGENTSTEP_WORK/raw/openhands/trajectories.parquet --issue_fraction 0.08` | `$AGENTSTEP_WORK/real/snapshots.jsonl`, `results/real_profile.json` | 10 min |
| Split statistics | `python experiments/real_split_stats.py` | `results/real_split.json` | 1 min |
| SWE-agent recovery | `python experiments/swe_agent_recovery.py --dir $AGENTSTEP_WORK/raw/sweagent/data` | `results/swe_agent_recovery.json` | 10 min |
| SWE-agent forecasting corpus | `python experiments/swe_agent_corpus.py --dir $AGENTSTEP_WORK/raw/sweagent/data` | `$AGENTSTEP_WORK/swe/snapshots.jsonl`, `results/swe_corpus_profile.json` | 10 min |
| SWE-agent corpus counts | `python experiments/swe_agent_corpus.py --dir $AGENTSTEP_WORK/raw/sweagent/data --profile_only` | `full_corpus` block of `results/swe_corpus_profile.json` | 5 min |
| Mapping validation sample | `python experiments/mapping_sample.py --parquet .../trajectories.parquet` | sample workbook, `results/mapping_profile.json` | 10 min |
| Mapping check against tool outputs | `python experiments/mapping_check.py --obs` | `results/mapping_check.json` | 30 min |
| Baselines (CPU) | `bash experiments/run_cpu_baselines.sh real`, then `swe`, then `sim` | `results/baselines_*.json`, `results/seqbase_*.json` | 6 to 10 h |
| Encoders (GPU) | `bash experiments/run_queue.sh first`, `second`, `seeds`, `rev_core`, then `bash experiments/run_queue_rest.sh` | `$AGENTSTEP_WORK/runs/<tag>/` | about 60 h |
| Pruning check (CPU) | `python experiments/pruning_check.py` | `results/pruning_check.json` | 20 min |
| LLM baseline (GPU) | `python experiments/llm_baseline.py --corpus real --split repo --n 1000` and `--corpus sim --split group --n 1000` (set `HF_HOME` to a drive with 16 GB free) | `results/llm_*.json` | 2 h |
| Latency | `python experiments/latency.py --run sim_large_long_s42` | `results/latency.json` | 15 min |
| Copy run summaries | `python experiments/collect_runs.py` | `results/runs/<tag>/` | seconds |
| Analyses | `python experiments/analyze.py`, then `python experiments/revision_analysis.py` | `results/paper_numbers.json`, `results/revision_analysis.json` | 10 min |
| Figures, numbers and manuscript | `python experiments/figures.py`, then `python experiments/build_paper.py` | `Paper/IEEE_Access/*`, flattened `submission/main.tex` | 2 min |
| Word file and supplement | `python experiments/make_docx.py`, then `python experiments/make_supplement.py` | `Paper/*.docx`, `Paper/Supplementary/` | 2 min |
| Response letter | `python experiments/make_response.py` | `Paper/Resubmission/Response_to_Reviewers.docx` | seconds |
| Highlighted changes | `python experiments/make_highlighted.py <previous.pdf> <revised.pdf> <out.pdf>` | the highlighted PDF | 1 min |

## 4. Run configuration

Every encoder run is one line of `run_queue.sh`. Its `summary.json` records every
argument, the software versions, the split sizes, the validation curve, the
selected checkpoint and the test scores. The recipe is in the Method section of
the paper and in the recipe table of the supplement.

Splits depend only on the grouping key and a salt (`--salt`, default 42), through
a SHA-256 hash, so they are identical on any machine. The shared-test leakage
conditions are defined in `leak_split.py`, and `tests/test_revision.py` checks
their invariants: one test set for every condition, equal training sizes, and
pools that contain only what their names say.

## 5. Tests

    python -m pytest tests/ -q -m "not slow"

`tests/test_revision.py` covers the split logic, the leakage conditions, the
sequence baselines, the LLM sample, the operating-curve functions, the
mapping validation, the SWE-agent parser, and the letter and highlight tools.

## 6. Known sources of variation

- GPU kernels are not bitwise deterministic, so repeated runs with the same
  seed can differ in near-tied predictions. Seed variation bounds this.
- In the pruned model, dropout masks are drawn from a shifted random stream.
  The CPU check in `pruning_check.py` confirms exactness in double precision.

"""Copy the configuration and training log of every finished encoder run into results/runs/.

Each run folder in $AGENTSTEP_WORK/runs/<tag>/ holds a summary.json with every
command-line argument, the software versions, the split sizes, and the scores;
the matching log in $AGENTSTEP_WORK/logs/<tag>.log holds the training curve.
Both are small, so they ship with the code; logits and model weights stay in
$AGENTSTEP_WORK. Absolute local paths are replaced by placeholders.

    python experiments/collect_runs.py
"""
from __future__ import annotations

import glob
import io
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

OUT = os.path.join(common.RESULTS, "runs")


def scrub(text: str) -> str:
    text = text.replace(common.WORK, "$AGENTSTEP_WORK").replace(common.WORK.replace("\\", "/"), "$AGENTSTEP_WORK")
    return re.sub(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\"']+", "~", text)


def main():
    runs = sorted(glob.glob(os.path.join(common.WORK, "runs", "*", "summary.json")))
    os.makedirs(OUT, exist_ok=True)
    for p in runs:
        tag = os.path.basename(os.path.dirname(p))
        if tag.startswith("smoke"):
            continue
        dst = os.path.join(OUT, tag)
        os.makedirs(dst, exist_ok=True)
        with io.open(p, encoding="utf-8") as f:
            summary = json.load(f)
        with io.open(os.path.join(dst, "summary.json"), "w", encoding="utf-8") as f:
            f.write(scrub(json.dumps(summary, indent=2, ensure_ascii=False)) + "\n")
        log = os.path.join(common.WORK, "logs", tag + ".log")
        if os.path.exists(log):
            with io.open(log, encoding="utf-8", errors="replace") as f:
                text = f.read()
            with io.open(os.path.join(dst, "train.log"), "w", encoding="utf-8") as f:
                f.write(scrub(text))
    for name in ("latency.log", "pruning_check.log"):
        src = os.path.join(common.WORK, "logs", name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, name))
    print("copied %d runs to %s" % (len(runs), OUT))


if __name__ == "__main__":
    main()

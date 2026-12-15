"""Command-line interface for AgentStep.

    agentstep predict session.json          one snapshot, probability bars
    agentstep predict -p "run the tests"    ad-hoc prompt, no file needed
    agentstep score sessions.jsonl -o out.csv   batch scoring
    agentstep autolabel sessions.jsonl      derive labels from later steps
    agentstep info                          model / environment status
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .serialize import ALL_ACTIONS, DEFAULT_SCHEME

# ---------------------------------------------------------------------------- #
# Output helpers
# ---------------------------------------------------------------------------- #
def _bar_glyphs():
    """Block characters, or ASCII on consoles that cannot encode them.

    Windows terminals still default to cp1252, where printing U+2588 raises
    UnicodeEncodeError mid-render. Ask the stream first rather than guessing.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        "█▕".encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return "#", "|"
    return "█", "▕"


def _color(enabled: bool):
    if not enabled:
        return lambda text, _code: text
    return lambda text, code: "\033[%sm%s\033[0m" % (code, text)


def _use_color(flag: Optional[bool]) -> bool:
    if flag is not None:
        return flag
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def _bars(prediction, top: int, colorize) -> str:
    """Render a probability distribution as a bar chart."""
    full, empty = _bar_glyphs()
    rows = prediction.top(max(top, 1))
    width = max(len(a) for a, _ in rows)
    lines = []
    for i, (action, prob) in enumerate(rows):
        filled = round(prob * 28)
        bar = full * filled if filled else empty
        code = "1;36" if i == 0 else "2"
        lines.append("  %s  %s  %5.1f%%"
                     % (colorize(action.ljust(width), code),
                        colorize(bar.ljust(28), code),
                        prob * 100))
    return "\n".join(lines)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit("error: %s line %d is not valid JSON: %s"
                                 % (path, n, e))
    return rows


def _parse_sessions(text: str, origin: str) -> List[Dict[str, Any]]:
    """Parse a blob that may be JSON (object or list) or JSONL.

    stdin has no filename to switch on, so try whole-document JSON first and fall
    back to line-by-line -- piping either shape should just work.
    """
    text = text.strip()
    if not text:
        return []
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        pass
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit("error: %s line %d is not valid JSON: %s"
                             % (origin, n, e))
    return rows


def _read_sessions(path: str) -> List[Dict[str, Any]]:
    """Load .jsonl (one snapshot per line) or .json (one object or a list)."""
    if path == "-":
        return _parse_sessions(sys.stdin.read(), "<stdin>")
    if not os.path.exists(path):
        raise SystemExit("error: no such file: %s" % path)
    if path.endswith(".jsonl"):
        return _read_jsonl(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def _load_model(args):
    """Build the predictor, failing fast with a readable message.

    check_ready() is what makes the error land here rather than as a traceback
    from inside the first batch -- construction alone touches no weights.
    """
    from .predictor import AgentStep, ModelNotFound
    try:
        model = AgentStep(model_dir=args.model_dir, device=args.device)
        model.check_ready()
        return model
    except (ModelNotFound, ValueError) as e:
        raise SystemExit("error: %s" % e)
    except ImportError as e:
        raise SystemExit("error: %s" % e)


# ---------------------------------------------------------------------------- #
# Commands
# ---------------------------------------------------------------------------- #
def cmd_predict(args) -> int:
    if args.prompt is not None:
        sessions = [{"current_prompt": args.prompt}]
    elif args.file:
        sessions = _read_sessions(args.file)
    else:
        raise SystemExit("error: give a session file or -p/--prompt "
                         "(see: agentstep predict --help)")

    if not sessions:
        raise SystemExit("error: no snapshots found")

    colorize = _color(_use_color(args.color))
    model = _load_model(args)

    if args.show_input:
        # Go through the model so the scheme shown is the one it actually uses.
        for s in sessions:
            print(colorize("--- model input " + "-" * 48, "2"))
            print(model.explain(s))
            print()

    predictions = model.predict_proba_batch(sessions)

    if args.json:
        out = [p.to_dict() for p in predictions]
        for s, d in zip(sessions, out):
            if s.get("id"):
                d["id"] = s["id"]
        # Always a list, even for one snapshot -- a caller parsing this should
        # never have to branch on how many rows the input happened to hold.
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    for s, p in zip(sessions, predictions):
        header = s.get("id") or (s.get("current_prompt") or "")[:60]
        if header:
            print(colorize(header, "2"))
        print(_bars(p, args.top, colorize))
        print()
    return 0


def cmd_score(args) -> int:
    sessions = _read_sessions(args.file)
    if not sessions:
        raise SystemExit("error: no snapshots found in %s" % args.file)

    model = _load_model(args)
    print("scoring %d snapshots on %s..." % (len(sessions), model.device),
          file=sys.stderr)
    predictions = model.predict_proba_batch(sessions, progress=True)

    out_path = args.output
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        header = ["id", "action"]
        if args.probabilities:
            header += ["confidence"] + list(ALL_ACTIONS)
        w.writerow(header)
        for s, p in zip(sessions, predictions):
            row = [s.get("id", ""), p.action]
            if args.probabilities:
                row += ["%.6f" % p.confidence]
                row += ["%.6f" % p.probabilities[a] for a in ALL_ACTIONS]
            w.writerow(row)
    print("wrote %d predictions to %s" % (len(predictions), out_path))

    if args.labels:
        _report_accuracy(args.labels, sessions, predictions)
    return 0


def _report_accuracy(labels_path: str, sessions, predictions) -> None:
    """Compare predictions against a `id,action` CSV and print macro-F1."""
    truth = {}
    with open(labels_path, encoding="utf-8") as f:
        r = csv.reader(f)
        head = next(r, None)
        if head and [h.strip().lower() for h in head[:2]] != ["id", "action"]:
            f.seek(0)
            r = csv.reader(f)
        for row in r:
            if len(row) >= 2:
                truth[row[0]] = row[1]

    pairs = [(truth[s["id"]], p.action)
             for s, p in zip(sessions, predictions)
             if s.get("id") in truth]
    if not pairs:
        print("no overlapping ids in %s -- skipping accuracy" % labels_path,
              file=sys.stderr)
        return

    correct = sum(1 for t, p in pairs if t == p)
    f1s = []
    for action in ALL_ACTIONS:
        tp = sum(1 for t, p in pairs if t == action and p == action)
        fp = sum(1 for t, p in pairs if t != action and p == action)
        fn = sum(1 for t, p in pairs if t == action and p != action)
        if tp == 0 and (fp or fn):
            f1s.append(0.0)
        elif tp:
            prec, rec = tp / (tp + fp), tp / (tp + fn)
            f1s.append(2 * prec * rec / (prec + rec))
    print("\nevaluated on %d labelled snapshots" % len(pairs))
    print("  accuracy  %.4f  (%d/%d)" % (correct / len(pairs), correct, len(pairs)))
    if f1s:
        print("  macro-F1  %.4f  (over %d present actions)"
              % (sum(f1s) / len(f1s), len(f1s)))


def cmd_autolabel(args) -> int:
    from .autolabel import autolabel

    sessions = _read_sessions(args.file)
    labels = autolabel(sessions)
    total = len(sessions)
    print("recovered %d/%d labels (%.1f%%)"
          % (len(labels), total, 100 * len(labels) / max(total, 1)),
          file=sys.stderr)

    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "action"])
            for s in sessions:
                sid = s.get("id")
                if sid in labels:
                    w.writerow([sid, labels[sid]])
        print("wrote %s" % args.output)
    else:
        for s in sessions:
            sid = s.get("id")
            if sid in labels:
                print("%s,%s" % (sid, labels[sid]))
    return 0


def cmd_info(args) -> int:
    from .predictor import DEFAULT_MODEL_DIR

    cfg = {}
    model_dir = os.path.abspath(args.model_dir or DEFAULT_MODEL_DIR)
    weights = os.path.join(model_dir, "encoder", "model.safetensors")

    print("AgentStep %s" % __version__)
    print("  model dir   %s" % model_dir)

    if os.path.exists(weights):
        size = os.path.getsize(weights) / 1e6
        print("  weights     present (%.0f MB)" % size)
    else:
        print("  weights     MISSING -- see README 'Getting the model weights'")

    cfg_path = os.path.join(model_dir, "model_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        print("  model       %s" % cfg.get("model", "unknown"))
        if cfg.get("macro_f1"):
            print("  macro-F1    %s (held-out)" % cfg["macro_f1"])

    print("  actions     %d" % len(ALL_ACTIONS))
    print("  scheme      %s" % cfg.get("serialization", DEFAULT_SCHEME))

    try:
        import torch
        dev = "cuda (%s)" % torch.cuda.get_device_name(0) \
            if torch.cuda.is_available() else "cpu"
        print("  torch       %s -> %s" % (torch.__version__, dev))
    except ImportError:
        print("  torch       NOT INSTALLED -- pip install torch transformers")
    try:
        import transformers
        print("  transformers %s" % transformers.__version__)
    except ImportError:
        pass
    return 0


def cmd_actions(args) -> int:
    for a in ALL_ACTIONS:
        print(a)
    return 0


# ---------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="agentstep",
        description="Predict a coding agent's next action from a session snapshot.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  agentstep predict examples/session.json
  agentstep predict -p "the auth tests are failing, take a look"
  agentstep predict session.json --json --top 14
  agentstep score data/test.jsonl -o predictions.csv
  agentstep score data/test.jsonl -o out.csv --labels data/train_labels.csv
  agentstep autolabel logs.jsonl -o labels.csv
  agentstep info
""")
    p.add_argument("--version", action="version",
                   version="agentstep %s" % __version__)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-dir", metavar="DIR",
                        help="directory holding encoder/ (default: ./models)")
    common.add_argument("--device", choices=["cpu", "cuda"],
                        help="force a device (default: cuda if available)")

    sub = p.add_subparsers(dest="command", metavar="<command>")

    sp = sub.add_parser("predict", parents=[common],
                        help="predict the next action for one or more snapshots")
    sp.add_argument("file", nargs="?",
                    help="a .json / .jsonl session file, or - for stdin")
    sp.add_argument("-p", "--prompt", metavar="TEXT",
                    help="predict from just a prompt, no file needed")
    sp.add_argument("-t", "--top", type=int, default=5, metavar="N",
                    help="how many actions to show (default: 5)")
    sp.add_argument("--json", action="store_true",
                    help="emit JSON instead of bars")
    sp.add_argument("--show-input", action="store_true",
                    help="also print the serialized text the model sees")
    sp.add_argument("--color", dest="color", action="store_true", default=None)
    sp.add_argument("--no-color", dest="color", action="store_false")
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("score", parents=[common],
                        help="batch-score a file of snapshots to CSV")
    sp.add_argument("file", help="a .jsonl file of snapshots")
    sp.add_argument("-o", "--output", default="predictions.csv",
                    help="output CSV path (default: predictions.csv)")
    sp.add_argument("--probabilities", action="store_true",
                    help="include a column per action")
    sp.add_argument("--labels", metavar="CSV",
                    help="an id,action CSV to score accuracy / macro-F1 against")
    sp.set_defaults(func=cmd_score)

    sp = sub.add_parser("autolabel",
                        help="derive true labels from later steps of the same session")
    sp.add_argument("file", help="a .jsonl file of snapshots")
    sp.add_argument("-o", "--output", metavar="CSV",
                    help="write id,action CSV (default: print to stdout)")
    sp.set_defaults(func=cmd_autolabel)

    sp = sub.add_parser("info", help="show model and environment status")
    sp.add_argument("--model-dir", metavar="DIR")
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("actions", help="list the 14 predictable actions")
    sp.set_defaults(func=cmd_actions)

    return p


def _make_output_utf8_safe() -> None:
    """Prompts and serialized text are multilingual; a cp1252 stdout would raise
    UnicodeEncodeError halfway through printing one. Prefer UTF-8, and if the
    stream refuses to switch, degrade to replacement characters rather than
    crashing on a prediction that was computed correctly."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def main(argv: Optional[List[str]] = None) -> int:
    _make_output_utf8_safe()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

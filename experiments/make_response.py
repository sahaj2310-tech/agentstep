"""Write Paper/Resubmission/Response_to_Reviewers.docx, in the IEEE Access response template, from response_source.txt.

The source holds, for every reviewer comment, the concern (quoted), the response,
and the action. Numbers are written as the macros of numbers.tex (\\NName) and
cross-references as \\ref{label}; both are resolved here from numbers.tex and
main.aux, so the letter quotes exactly the values and the section, table and
figure numbers of the revised manuscript. An unresolved macro or label stops
the script.

Source format (blank lines separate paragraphs inside a field):

    # Reviewer 1                      starts a reviewer
    ## R1.1 | Table 5 and Section VI-B   starts a comment: id and short title
    > concern text                    the concern, quoted
    RESPONSE: text                    the response
    ACTION: text                      the action, with locations
    @@ text                           a paragraph of the opening letter (before the first reviewer)

    python experiments/make_response.py
"""
from __future__ import annotations

import io
import os
import re
import sys

import docx
from docx.enum.text import WD_BREAK
from docx.shared import Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

PAPER = os.path.join(common.REPO, "Paper", "IEEE_Access")
OUTDIR = os.path.join(common.REPO, "Paper", "Resubmission")
SOURCE = os.path.join(OUTDIR, "response_source.txt")
OUT = os.path.join(OUTDIR, "Response_to_Reviewers.docx")
TEMPLATE = os.path.join(OUTDIR, "IEEE-Access-Response-to-Reviewers-template.docx")


def load_macros(path: str) -> dict:
    out = {}
    for line in io.open(path, encoding="utf-8"):
        m = re.match(r"\\newcommand\{\\(N[A-Za-z]+)\}\{(.*)\}\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def load_labels(path: str) -> dict:
    """Label to printed number, from the LaTeX aux file (\\newlabel{x}{{3}{5}...})."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in io.open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\\newlabel\{([^}]*)\}\{\{(?:\\mbox\s*\{)?([^}]*)\}", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def detex(s: str) -> str:
    """The LaTeX that macros and the source may contain, as plain text."""
    s = s.replace("{,}", ",").replace(r"\%", "%").replace(r"$\pm$", "\u00b1").replace("~", "\u00a0")
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "")
    return s


def render(text: str, macros: dict, labels: dict, missing: list) -> str:
    def mac(m):
        name = m.group(1)
        if name not in macros or macros[name] == "XX":
            missing.append(name)
            return "XX"
        return macros[name]

    def ref(m):
        lab = m.group(1)
        if lab not in labels:
            missing.append("ref:" + lab)
            return "??"
        return labels[lab]

    missing.extend("user:" + t for t in re.findall(r"\[\[([^\]]*)\]\]", text))
    text = re.sub(r"\\ref\{([^}]*)\}", ref, text)
    text = re.sub(r"\\(N[A-Za-z]+)(\{\})?", mac, text)
    return detex(text)


def parse(src: str):
    """Opening paragraphs and a list of (reviewer, [(id, title, concern, response, action)])."""
    opening, reviewers = [], []
    cur = None
    field = None
    for raw in src.splitlines():
        line = raw.rstrip()
        if line.startswith("%"):
            continue
        if line.startswith("# "):
            reviewers.append((line[2:].strip(), []))
            field = None
            continue
        if line.startswith("## "):
            cid, _, title = line[3:].partition("|")
            cur = {"id": cid.strip(), "title": title.strip(), "concern": [], "response": [], "action": []}
            reviewers[-1][1].append(cur)
            field = None
            continue
        if line.startswith("@@ "):
            opening.append(line[3:].strip())
            continue
        if line.startswith("> "):
            field = "concern"
            line = line[2:]
        elif line.startswith("RESPONSE:"):
            field = "response"
            line = line[len("RESPONSE:"):].strip()
            cur[field].append("")
        elif line.startswith("ACTION:"):
            field = "action"
            line = line[len("ACTION:"):].strip()
            cur[field].append("")
        if field is None or cur is None:
            continue
        if not line.strip():
            cur[field].append("")
            continue
        if not cur[field]:
            cur[field].append("")
        cur[field][-1] = (cur[field][-1] + " " + line.strip()).strip()
    for _, items in reviewers:
        for it in items:
            for k in ("concern", "response", "action"):
                it[k] = [p for p in it[k] if p]
    return opening, reviewers


ORIGINAL_TITLE = ("Next-Action Forecasting for Coding Agents: Label Recovery, Vocabulary Pruning, and Evaluation "
                  "Pitfalls on Simulated and Real Trajectories")
REVISED_TITLE = ("Evaluation Pitfalls in Next-Action Forecasting for Coding Agents: Evidence From Simulated and "
                 "Real Trajectories")
MANUSCRIPT_ID = "Access-2026-57542"
SIGNATURE = "Sahaj Sinha et al."
GREEN = RGBColor(0x00, 0x80, 0x00)


def _run(p, text, bold=False, italic=False, color=None):
    r = p.add_run(text)
    r.font.name, r.font.size = "Calibri", Pt(11)
    r.bold, r.italic = bold or None, italic or None
    if color is not None:
        r.font.color.rgb = color
    return r


def _set(p, parts):
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    for text, bold in parts:
        _run(p, text, bold)


def heading_of(cid: str) -> str:
    m = re.match(r"R(\d+)\.(\d+)$", cid)
    if m:
        return "Reviewer#%s, Concern # %s" % m.groups()
    m = re.match(r"R(\d+) Q(\d+)$", cid)
    if m:
        return "Reviewer#%s, Question # %s" % m.groups()
    raise ValueError("unknown comment id %r" % cid)


def write_docx(opening, reviewers, macros, labels, missing, out, template=None):
    """Fill the IEEE Access response template: header, cover letter, then concern, response, action."""
    d = docx.Document(template or TEMPLATE)
    P = d.paragraphs
    _set(P[0], [("Original Manuscript ID:", True), (" " + MANUSCRIPT_ID, False)])
    _set(P[1], [("Original Article Title: ", True), (ORIGINAL_TITLE, False)])
    rev = P[2].insert_paragraph_before()
    _run(rev, "Revised Article Title: ", True)
    _run(rev, REVISED_TITLE)
    for para in opening:
        q = P[12].insert_paragraph_before()
        q.paragraph_format.space_after = Pt(8)
        _run(q, render(para, macros, labels, missing))
    _set(P[15], [(SIGNATURE, False)])
    # drop the template's example concerns and its note to authors, and some of its blank spacer lines
    for p in [P[5], P[6], P[13]] + P[16:]:
        p._element.getparent().remove(p._element)
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    for _, items in reviewers:
        for it in items:
            h = d.add_paragraph()
            _run(h, heading_of(it["id"]) + (": " + it["title"] if it["title"] else ""), True, color=GREEN)
            for ptxt in it["concern"]:
                _run(d.add_paragraph(), render(ptxt, macros, labels, missing), italic=True)
            for key, label in (("response", "Author response: "), ("action", "Author action: ")):
                for j, ptxt in enumerate(it[key] or [""]):
                    p = d.add_paragraph()
                    if j == 0:
                        _run(p, label, True)
                    _run(p, render(ptxt, macros, labels, missing))
            d.add_paragraph()
    d.save(out)


def main():
    macros = load_macros(os.path.join(PAPER, "numbers.tex"))
    labels = load_labels(os.path.join(PAPER, "main.aux"))
    opening, reviewers = parse(io.open(SOURCE, encoding="utf-8").read())
    missing = []
    write_docx(opening, reviewers, macros, labels, missing, OUT)
    n = sum(len(i) for _, i in reviewers)
    print("wrote %s: %d comments" % (OUT, n))
    if missing:
        print("UNRESOLVED (%d): %s" % (len(set(missing)), ", ".join(sorted(set(missing)))))
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Assemble the files of the IEEE Access resubmission in Paper/Resubmission/final/.

Following the IEEE Access resubmission checklist:

    Main_Manuscript.docx           revised manuscript in Word ("Main Manuscript")
    Main_Manuscript.pdf            its PDF, exported by Word ("Main Manuscript - PDF")
    Highlighted_PDF.pdf            the PDF with every change highlighted in yellow ("Highlighted PDF")
    Response_to_Reviewers.docx     the response in the IEEE template ("Author's Response Files"), and its PDF
    Supplementary.zip              supplementary PDF and code package, as one .zip

Run after build_paper.py, make_docx.py, make_supplement.py, and make_response.py. The script stops
if a placeholder (XX or [[...]]) is left in the manuscript, the supplement, or the response.

    python experiments/package_resubmission.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import zipfile
from typing import List, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

PAPER = os.path.join(common.REPO, "Paper")
FINAL = os.path.join(PAPER, "Resubmission", "final")
# the first submission as sent, the baseline of the highlighted PDF
SUBMITTED_PDF = os.path.join(PAPER, "Resubmission", "submission1", "AgentStep_IEEE_Access.pdf")
PLACEHOLDER = re.compile(r"\bXX\b|\[\[[^\]]*\]\]")


def placeholder_tokens(text: str) -> List[str]:
    return PLACEHOLDER.findall(text)


def bundle_supplement(files: Sequence[str], out: str) -> List[str]:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for f in files:
            z.write(f, os.path.basename(f))
    return [os.path.basename(f) for f in files]


def word_to_pdf(docx_path: str, pdf_path: str) -> int:
    """Export a Word file to PDF with Word itself; returns the page count."""
    ps = ("$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          "try { $d = $w.Documents.Open('%s', $false, $true); $d.ExportAsFixedFormat('%s', 17); "
          "$d.ComputeStatistics(2); $d.Close(0) } finally { $w.Quit() }") % (docx_path, pdf_path)
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, check=True)
    return int(out.stdout.strip().splitlines()[-1])


def pdf_text(path: str) -> str:
    import fitz
    with fitz.open(path) as d:
        return "\n".join(p.get_text() for p in d)


def main():
    from make_highlighted import highlight
    os.makedirs(FINAL, exist_ok=True)
    main_docx = os.path.join(FINAL, "Main_Manuscript.docx")
    main_pdf = os.path.join(FINAL, "Main_Manuscript.pdf")
    shutil.copyfile(os.path.join(PAPER, "AgentStep_IEEE_Access.docx"), main_docx)
    pages = word_to_pdf(main_docx, main_pdf)
    print("main manuscript: %d pages" % pages)

    resp_docx = os.path.join(FINAL, "Response_to_Reviewers.docx")
    shutil.copyfile(os.path.join(PAPER, "Resubmission", "Response_to_Reviewers.docx"), resp_docx)
    print("response: %d pages" % word_to_pdf(resp_docx, os.path.join(FINAL, "Response_to_Reviewers.pdf")))

    print("highlighted:", highlight(SUBMITTED_PDF, main_pdf, os.path.join(FINAL, "Highlighted_PDF.pdf")))

    sup = os.path.join(PAPER, "Supplementary")
    names = bundle_supplement([os.path.join(sup, "AgentStep_IEEE_Access_Supplementary.pdf"),
                               os.path.join(sup, "AgentStep_IEEE_Access_Code.zip")],
                              os.path.join(FINAL, "Supplementary.zip"))
    print("supplementary zip:", names)

    bad = {}
    for label, path in (("manuscript", main_pdf), ("supplement", os.path.join(sup, names[0])),
                        ("response", os.path.join(FINAL, "Response_to_Reviewers.pdf"))):
        toks = placeholder_tokens(pdf_text(path))
        if toks:
            bad[label] = len(toks)
    if bad:
        print("PLACEHOLDERS LEFT:", bad)
        sys.exit(1)
    print("done:", sorted(os.listdir(FINAL)))


if __name__ == "__main__":
    main()

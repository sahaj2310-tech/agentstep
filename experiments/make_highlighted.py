"""Highlighted PDF for the resubmission: every changed word marked in yellow.

The words of the submitted PDF and of the revised PDF are compared in reading
order; every word of the revised PDF that is inserted or replaced (including a
changed punctuation mark attached to a word) receives a yellow highlight
annotation, as IEEE Access asks ("preferably with the yellow highlight tool
within the pdf"). Images that did not exist before are framed in yellow.

    python experiments/make_highlighted.py <old.pdf> <new.pdf> <out.pdf>
"""
from __future__ import annotations

import difflib
import hashlib
import sys
from typing import Sequence, Set


def changed_word_indices(old: Sequence[str], new: Sequence[str]) -> Set[int]:
    """Indices of words in ``new`` that are not matched to an identical word of ``old``."""
    sm = difflib.SequenceMatcher(a=list(old), b=list(new), autojunk=False)
    out = set()
    for tag, _, _, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "insert"):
            out.update(range(j1, j2))
    return out


def _words(doc):
    words = []
    for pno, page in enumerate(doc):
        for w in page.get_text("words", sort=True):
            words.append((pno, w[:4], w[4]))
    return words


def _image_hashes(doc):
    seen = {}
    for pno, page in enumerate(doc):
        for info in page.get_images(full=True):
            xref = info[0]
            try:
                h = hashlib.sha1(doc.extract_image(xref)["image"]).hexdigest()
            except Exception:
                continue
            for rect in page.get_image_rects(xref):
                seen.setdefault(h, []).append((pno, rect))
    return seen


def highlight(old_pdf: str, new_pdf: str, out_pdf: str) -> dict:
    import pymupdf
    old, new = pymupdf.open(old_pdf), pymupdf.open(new_pdf)
    ow, nw = _words(old), _words(new)
    idx = changed_word_indices([w[2] for w in ow], [w[2] for w in nw])
    by_page = {}
    for i in sorted(idx):
        pno, rect, _ = nw[i]
        by_page.setdefault(pno, []).append(pymupdf.Rect(rect))
    # keep each page object alive while its annotations are edited: an annotation
    # whose page was garbage-collected is no longer bound and cannot be changed
    pages = {}
    for pno, rects in by_page.items():
        page = pages.setdefault(pno, new[pno])
        annot = page.add_highlight_annot(rects)
        annot.set_colors(stroke=(1, 1, 0))
        annot.update()
    old_imgs = _image_hashes(old)
    new_frames = 0
    for h, places in _image_hashes(new).items():
        if h not in old_imgs:
            for pno, rect in places:
                page = pages.setdefault(pno, new[pno])
                a = page.add_rect_annot(rect)
                a.set_colors(stroke=(1, 0.85, 0))
                a.set_border(width=2)
                a.update()
                new_frames += 1
    new.save(out_pdf, garbage=3, deflate=True)
    return {"words_new": len(nw), "words_highlighted": len(idx), "new_images_framed": new_frames,
            "pages": new.page_count}


if __name__ == "__main__":
    print(highlight(*sys.argv[1:4]))

"""Export the manuscript to a Word file laid out like the PDF.

Reads the flattened submission source (Paper/IEEE_Access/submission/main.tex) and the labels that
LaTeX wrote to main.aux, replaces citations and cross-references with the numbers printed in the PDF,
converts the vector figures to PNG, and converts the result with pandoc, so the equations become
editable Word equations. The document is then laid out like the compiled PDF: the same page size,
margins, and two columns, a single-column title block, wide tables and figures across both columns,
the journal logo in the header and the page number in the footer, the rules of each LaTeX table,
numbered equations, and black text throughout. Word and LaTeX break lines differently, so line and
page breaks can differ slightly; the content is identical.

Run build_paper.py first, so that main.tex and main.aux are current.

Usage: python experiments/make_docx.py
"""
import copy
import os
import re
import subprocess
import sys
import tempfile

import docx
import fitz  # PyMuPDF
import pypandoc
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph
from docx.text.run import Run
from PIL import Image

# schema order of the children of w:pPr and w:tblPr; Word rejects files that break it
PPR_ORDER = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl", "numPr",
             "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap",
             "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd", "snapToGrid",
             "spacing", "ind", "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc", "textDirection",
             "textAlignment", "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange"]
RPR_ORDER = ["rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps", "strike", "dstrike", "outline",
             "shadow", "emboss", "imprint", "noProof", "snapToGrid", "vanish", "webHidden", "color", "spacing", "w",
             "kern", "position", "sz", "szCs", "highlight", "u", "effect", "bdr", "shd", "fitText", "vertAlign",
             "rtl", "cs", "em", "lang", "eastAsianLayout", "specVanish", "oMath"]
TBLPR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize",
               "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook",
               "tblCaption", "tblDescription"]


def no_hyphens(ppr):
    """LaTeX does not hyphenate titles, headings, or captions; neither should Word."""
    if ppr.find(qn("w:suppressAutoHyphens")) is None:
        ppr.append(OxmlElement("w:suppressAutoHyphens"))
        reorder(ppr, PPR_ORDER)


def reorder(parent, order):
    rank = {qn("w:" + t): i for i, t in enumerate(order)}
    kids = sorted(list(parent), key=lambda e: rank.get(e.tag, len(order)))
    for e in kids:
        parent.remove(e)
    for e in kids:
        parent.append(e)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(REPO, "Paper", "IEEE_Access")
SUB = os.path.join(PAPER, "submission")
OUT = os.path.join(REPO, "Paper", "AgentStep_IEEE_Access.docx")

# page geometry measured from the compiled PDF, in inches
PAGE_W, PAGE_H = 8.0, 10.875
MARGIN_L = MARGIN_R = 0.5
MARGIN_T, MARGIN_B = 0.86, 0.75
HEADER_DIST, FOOTER_DIST = 0.18, 0.36
COL_GAP = 0.28
TEXT_W = PAGE_W - MARGIN_L - MARGIN_R
COL_W = (TEXT_W - COL_GAP) / 2
LOGO_W = 1.27
SERIF, SANS, SANS_TITLE, MONO = "Times New Roman", "Arial", "Arial Narrow", "Courier New"
BLACK = RGBColor(0, 0, 0)
DXA = 1440  # twentieths of a point per inch


# ------------------------------------------------------------------ LaTeX helpers
def group(s, i):
    """Content of the brace group opening at s[i], and the index just after its closing brace."""
    assert s[i] == "{", s[i:i + 40]
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces near: " + s[i:i + 60])


def sub_cmd(s, name, fn, nargs=1):
    """Replace every \\name{a}...{z} (optionally starred) by fn(args)."""
    out, pos = [], 0
    pat = re.compile(r"\\" + name + r"(\*?)\s*(?=\{)")
    while True:
        m = pat.search(s, pos)
        if not m:
            out.append(s[pos:])
            return "".join(out)
        j, args = m.end(), []
        for _ in range(nargs):
            while s[j].isspace():
                j += 1
            a, j = group(s, j)
            args.append(a)
        out.append(s[pos:m.start()])
        out.append(fn(args))
        pos = j


def env_blocks(s, name):
    pat = re.compile(r"\\begin\{" + re.escape(name) + r"\}(.*?)\\end\{" + re.escape(name) + r"\}", re.S)
    return [(m.start(), m.end(), m.group(1)) for m in pat.finditer(s)]


def roman(n):
    out = ""
    for v, r in [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]:
        while n >= v:
            out, n = out + r, n - v
    return out


def labels_from_aux(path):
    out = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"\\newlabel\{([^}]+)\}\{\{(.*?)\}\{", line)
            if m:
                out[m.group(1)] = re.sub(r"\\mbox\s*", "", m.group(2)).replace("{", "").replace("}", "").strip()
    return out


def tabular_rules(tabular):
    """Rows above which \\hline is drawn and the \\cline segments (row, first column, last column)."""
    _, spec_end = group(tabular, tabular.index("{", len(r"\begin{tabular}")))
    inner = tabular[spec_end:tabular.rindex(r"\end{tabular}")]
    row, hlines, clines = 0, set(), []
    for m in re.finditer(r"\\\\|\\hline|\\cline\{(\d+)-(\d+)\}", inner):
        if m.group(0) == "\\\\":
            row += 1
        elif m.group(0) == r"\hline":
            hlines.add(row)
        else:
            clines.append((row, int(m.group(1)), int(m.group(2))))
    return {"rows": row, "hlines": hlines, "clines": clines}


# ------------------------------------------------------------------ source transformation
def transform(tex, labels, figdir):
    body = tex[tex.index(r"\begin{document}") + len(r"\begin{document}"):tex.index(r"\end{document}")]
    body = re.sub(r"(?m)^[ \t]*%.*\n", "", body)
    body = re.sub(r"(?<!\\)%[^\n]*", "", body)

    # front matter
    front = {}
    for name in ("title", "author", "corresp", "history", "doi"):
        m = re.search(r"\\" + name + r"\s*(?=\{)", body)
        if m:
            front[name], end = group(body, m.end())
            body = body[:m.start()] + body[end:]
    # every affiliation, in order, each on its own line
    front["address"] = []
    while True:
        m = re.search(r"\\address\[(\d+)\]\s*(?=\{)", body)
        if not m:
            break
        a, end = group(body, m.end())
        front["address"].append(r"\textsuperscript{%s}%s" % (m.group(1), a))
        body = body[:m.start()] + body[end:]
    (a0, a1, abstract), = env_blocks(body, "abstract")
    body = body[:a0] + body[a1:]
    (k0, k1, keywords), = env_blocks(body, "keywords")
    body = body[:k0] + body[k1:]
    body = re.sub(r"\\titlepgskip\s*=\s*-?\d+pt", "", body)
    body = body.replace(r"\maketitle", "").replace(r"\EOD", "")
    author = sub_cmd(front["author"], "uppercase", lambda a: a[0].upper())
    author = sub_cmd(author, "authorrefmark", lambda a: r"\textsuperscript{%s}" % a[0])

    body = body.replace(r"$\pm$", "±").replace(r"$\cdot$", "·")
    abstract = abstract.replace(r"$\pm$", "±")
    # drop cap: the first letter, then the rest of the first word in capitals
    body = sub_cmd(body, "PARstart", lambda a: "§DROP§%s§%s" % (a[0], a[1].upper()), nargs=2)

    # section numbers as printed: Roman numerals, subsections lettered afresh in each section
    out, pos, sec, subsec = [], 0, 0, 0
    for m in re.finditer(r"\\(sub)?section(\*?)\s*(?=\{)", body):
        if m.start() < pos:
            continue
        title, end = group(body, m.end())
        cmd = "subsection" if m.group(1) else "section"
        if m.group(2):
            heading = title
        elif cmd == "section":
            sec, subsec = sec + 1, 0
            heading = "%s. %s" % (roman(sec), title)
        else:
            subsec += 1
            heading = "%s. %s" % (chr(64 + subsec), title)
        out.append(body[pos:m.start()] + "\\%s*{%s}" % (cmd, heading))
        pos = end
    body = "".join(out) + body[pos:]

    # numbered equations: a marker after the formula becomes the number at the right edge of the column
    def equation(m):
        inner = m.group(1)
        lab = re.search(r"\\label\{([^}]+)\}", inner)
        inner = re.sub(r"\\label\{[^}]+\}", "", inner).strip()
        tag = r" \text{EQNUM%s}" % labels[lab.group(1)] if lab else ""
        return "\n\\[ %s%s \\]\n" % (inner, tag)

    body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", equation, body, flags=re.S)

    # citations in numerical order, as the cite package prints them
    keys = re.findall(r"\\bibitem\{([^}]+)\}", body)
    num = {k: i + 1 for i, k in enumerate(keys)}
    body = re.sub(r"\\cite\{([^}]+)\}",
                  lambda m: ", ".join("[%d]" % n for n in sorted(num[k.strip()] for k in m.group(1).split(","))),
                  body)

    # floats; wide ones are wrapped in markers that become single-column sections
    rules = []

    def float_block(kind, star, inner):
        cap_m = re.search(r"\\caption\s*(?=\{)", inner)
        caption, _ = group(inner, cap_m.end())
        n = labels[re.search(r"\\label\{([^}]+)\}", inner).group(1)]
        if kind == "table":
            t0 = inner.index(r"\begin{tabular}")
            t1 = inner.index(r"\end{tabular}") + len(r"\end{tabular}")
            tabular = inner[t0:t1]
            rules.append(tabular_rules(tabular))
            tabular = re.sub(r"\\cline\{[^}]*\}", "", tabular)
            note = ""
            fm = re.search(r"\\footnotesize\s*(?=\{)", inner[t1:])
            if fm:
                note, _ = group(inner[t1:], fm.end())
            block = "\n\\begin{table}\n\\caption{\\textbf{TABLE %s.} %s}\n%s\n\\end{table}\n" % (n, caption, tabular)
            if note:
                block += "\n§NOTE§ %s\n" % note.strip()
        else:
            src = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", inner).group(1)
            png = os.path.join(figdir, os.path.splitext(os.path.basename(src))[0] + ".png").replace("\\", "/")
            width = "%.2fin" % (TEXT_W if star else COL_W)
            block = ("\n\\begin{figure}\n\\centering\n\\includegraphics[width=%s]{%s}\n"
                     "\\caption{\\textbf{FIGURE %s.} %s}\n\\end{figure}\n" % (width, png, n, caption))
        if star:
            block = "\n\n§WIDE_START§\n\n" + block + "\n\n§WIDE_END§\n\n"
        return block

    pat = re.compile(r"\\begin\{(table|figure)(\*?)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\*?\}", re.S)
    body = pat.sub(lambda m: float_block(m.group(1), m.group(2) == "*", m.group(3)), body)

    body = re.sub(r"\\eqref\{([^}]+)\}", lambda m: "(%s)" % labels[m.group(1)], body)
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], body)
    body = re.sub(r"\\label\{[^}]+\}", "", body)
    body = re.sub(r"\\vspace\*?\{[^}]*\}", "", body)

    # an empty section (the acknowledgment is left for the supervisor) keeps one blank paragraph to type in
    body = re.sub(r"(\\section\*\{[^}]*\})\s*(?=\\section|\\begin\{thebibliography\})", "\\1\n\n§BLANK§\n\n", body)

    def bibliography(m):
        entries = re.split(r"\\bibitem\{[^}]+\}", m.group(1))[1:]
        items = "\n\n".join("§REF§[%d] %s" % (i + 1, e.strip()) for i, e in enumerate(entries))
        return "\\section*{References}\n\n" + items + "\n"

    body = re.sub(r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}", bibliography, body,
                  flags=re.S)
    body = re.sub(r"\\begin\{IEEEbiographynophoto\}\{([^}]*)\}(.*?)\\end\{IEEEbiographynophoto\}",
                  lambda m: "\n§BIO§ \\textbf{%s} %s\n" % (m.group(1), m.group(2).strip()), body, flags=re.S)
    # a biography with a photo keeps the photo's file name as a token for the Word pass
    body = re.sub(r"\\begin\{IEEEbiography\}\[\{\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}\}\]\{([^}]*)\}"
                  r"(.*?)\\end\{IEEEbiography\}",
                  lambda m: "\n§BIO§ §PHOTO:%s§ \\textbf{%s} %s\n" % (os.path.basename(m.group(1)), m.group(2),
                                                                     m.group(3).strip()), body, flags=re.S)

    head = "\n".join([
        r"\documentclass{article}",
        r"\usepackage{amsmath,amssymb}",
        r"\newcommand{\actn}[1]{\texttt{#1}}",
        r"\begin{document}",
        "",
        "§TITLE§ " + " ".join(front["title"].split()),
        "",
        "§AUTHORS§ " + author,
        "",
        "\n\n".join("§AFF§ " + a for a in front["address"]),
        "",
        "§CORR§ " + front.get("corresp", ""),
        "",
        r"§ABS§ \textbf{ABSTRACT} " + " ".join(abstract.split()),
        "",
        r"§KEY§ \textbf{INDEX TERMS} " + " ".join(keywords.split()),
        "",
        "§FRONT_END§",
        "",
    ])
    return head + body + "\n\n§EOD§\n\n\\end{document}\n", len(keys), rules


# ------------------------------------------------------------------ low-level Word helpers
def el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn("w:" + k), str(v))
    return e


def set_style_font(style, name, size=None, bold=None, italic=None, caps=None):
    f = style.font
    f.name = name
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attr), name)
    for theme in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(theme)) is not None:
            del fonts.attrib[qn(theme)]
    f.color.rgb = BLACK
    if size is not None:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if caps is not None:
        f.all_caps = caps


def all_runs(p):
    """Every run of a paragraph, including those inside hyperlinks, which p.runs leaves out."""
    return [Run(r, p) for r in p._p.iter(qn("w:r"))]


def font_runs(p, name=None, size=None, bold=None):
    """Set font, size, and color of all text and equation runs of a paragraph."""
    for r in all_runs(p):
        if name:
            r.font.name = name
            r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:cs"), name)
        if size:
            r.font.size = Pt(size)
        if bold is not None:
            r.font.bold = bold
        r.font.color.rgb = BLACK
    if size:
        for mr in p._p.iter(qn("m:r")):
            rpr = mr.find(qn("w:rPr"))
            if rpr is None:
                rpr = OxmlElement("w:rPr")
                mrpr = mr.find(qn("m:rPr"))
                mr.insert(0 if mrpr is None else list(mr).index(mrpr) + 1, rpr)
            for tag in ("w:sz", "w:szCs"):
                e = rpr.find(qn(tag))
                if e is None:
                    e = OxmlElement(tag)
                    rpr.append(e)
                e.set(qn("w:val"), str(int(size * 2)))


def strip_token(p, token):
    for r in all_runs(p):
        if token in r.text:
            r.text = r.text.replace(token + " ", "", 1).replace(token, "", 1)
            return


def fmt(p, align=None, before=0, after=0, first=0, left=0, keep_next=None, line=None):
    pf = p.paragraph_format
    if align is not None:
        p.alignment = align
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.first_line_indent, pf.left_indent = Inches(first), Inches(left)
    if keep_next is not None:
        pf.keep_with_next = keep_next
    if line is not None:
        pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        pf.line_spacing = Pt(line)


def add_tab_stop(p, inches):
    p.paragraph_format.tab_stops.add_tab_stop(Inches(inches))


def float_picture(p, path, width_in):
    """Put a picture at the start of a paragraph, floating at the column's left edge with the
    paragraph's text wrapped around it, as the photo of an author biography."""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls, qn
    r = p.add_run()
    r.add_picture(path, width=Inches(width_in))
    inline = r._r.find(".//" + qn("wp:inline"))
    ext = inline.find(qn("wp:extent"))
    doc_pr = inline.find(qn("wp:docPr"))
    graphic = inline.find(qn("a:graphic"))
    anchor = parse_xml(
        '<wp:anchor %s distT="0" distB="45720" distL="0" distR="91440" simplePos="0" relativeHeight="251659264" '
        'behindDoc="0" locked="0" layoutInCell="1" allowOverlap="0">'
        '<wp:simplePos x="0" y="0"/>'
        '<wp:positionH relativeFrom="column"><wp:posOffset>0</wp:posOffset></wp:positionH>'
        '<wp:positionV relativeFrom="paragraph"><wp:posOffset>0</wp:posOffset></wp:positionV>'
        '<wp:extent cx="%s" cy="%s"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
        '<wp:wrapSquare wrapText="right"/>'
        '<wp:docPr id="%s" name="%s"/><wp:cNvGraphicFramePr/></wp:anchor>'
        % (nsdecls("wp", "a", "pic", "r"), ext.get("cx"), ext.get("cy"), doc_pr.get("id"), doc_pr.get("name")))
    anchor.append(graphic)
    inline.getparent().replace(inline, anchor)
    # the run with the picture goes first, so the photo anchors at the top of the biography
    p._p.remove(r._r)
    ppr = p._p.pPr
    p._p.insert(1 if ppr is not None else 0, r._r)


def clear_floats(p):
    """End a paragraph with a text-wrapping break that clears floating pictures, so the next
    paragraph starts below a biography photo even when the biography is shorter than the photo.
    The document is also told not to stretch a justified line that ends in such a break."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "textWrapping")
    br.set(qn("w:clear"), "all")
    p.add_run()._r.append(br)
    settings = p.part.document.settings.element
    compat = settings.find(qn("w:compat"))
    if compat is None:
        compat = OxmlElement("w:compat")
        settings.append(compat)
    if compat.find(qn("w:doNotExpandShiftReturn")) is None:
        compat.insert(0, OxmlElement("w:doNotExpandShiftReturn"))


def leading_picture(p, path, height_pt, then_tab=True):
    """Insert an inline picture (and a tab) at the very start of a paragraph."""
    r = p.add_run()
    r.add_picture(path, height=Pt(height_pt))
    if then_tab:
        r.add_tab()
    ppr = p._p.pPr
    p._p.remove(r._r)
    p._p.insert(1 if ppr is not None else 0, r._r)


def set_cell_borders(tc, **edges):
    tcpr = tc.get_or_add_tcPr()
    old = tcpr.find(qn("w:tcBorders"))
    if old is not None:
        tcpr.remove(old)
    b = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        on = edges.get(edge, False)
        b.append(el("w:" + edge, val="single" if on else "nil", sz=4, space=0, color="000000"))
    # tcBorders follows tcW, gridSpan, vMerge in the schema
    anchor = None
    for tag in ("w:vMerge", "w:gridSpan", "w:tcW"):
        anchor = tcpr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addnext(b)
    else:
        tcpr.insert(0, b)


def table_props(tbl, width_dxa=None, cell_margin_dxa=50):
    tblpr = tbl.tblPr
    for tag in ("w:tblStyle", "w:tblW", "w:tblBorders", "w:tblLayout", "w:tblCellMar", "w:tblLook", "w:jc"):
        for e in tblpr.findall(qn(tag)):
            tblpr.remove(e)
    w = el("w:tblW", w=width_dxa or 0, type="dxa" if width_dxa else "auto")
    jc = el("w:jc", val="center")
    mar = OxmlElement("w:tblCellMar")
    for edge, v in (("top", 0), ("left", cell_margin_dxa), ("bottom", 0), ("right", cell_margin_dxa)):
        mar.append(el("w:" + edge, w=v, type="dxa"))
    layout = el("w:tblLayout", type="fixed" if width_dxa else "autofit")
    for e in (w, jc, layout, mar):
        tblpr.append(e)
    reorder(tblpr, TBLPR_ORDER)


def page_field_paragraph(p, align):
    p.alignment = align
    fmt(p, align)
    for kind, text in (("begin", None), ("instr", " PAGE "), ("separate", None), ("text", "1"), ("end", None)):
        r = p.add_run()
        r.font.name, r.font.size = SANS, Pt(7)
        if kind == "instr":
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = text
            r._r.append(it)
        elif kind == "text":
            r.text = text
        else:
            r._r.append(el("w:fldChar", fldCharType=kind))


def header_paragraph(p, image, align):
    p.alignment = align
    fmt(p, align)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.add_run().add_picture(image, width=Inches(LOGO_W))
    ppr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    bdr.append(el("w:bottom", val="single", sz=4, space=4, color="000000"))
    ppr.append(bdr)
    reorder(ppr, PPR_ORDER)


def sect_child_order(sp):
    order = ["headerReference", "footerReference", "footnotePr", "endnotePr", "type", "pgSz", "pgMar",
             "paperSrc", "pgBorders", "lnNumType", "pgNumType", "cols", "formProt", "vAlign", "noEndnote",
             "titlePg", "textDirection", "bidi", "rtlGutter", "docGrid", "printerSettings"]
    rank = {qn("w:" + t): i for i, t in enumerate(order)}
    kids = sorted(list(sp), key=lambda e: rank.get(e.tag, 99))
    for e in kids:
        sp.remove(e)
    for e in kids:
        sp.append(e)


def configure_sectpr(sp, cols, continuous, keep_headers):
    # footnotePr: pandoc restarts footnote numbers in each section; LaTeX numbers them continuously
    for tag in ("w:cols", "w:type", "w:footnotePr") + (() if keep_headers else ("w:headerReference",
                                                                                  "w:footerReference", "w:titlePg")):
        for e in sp.findall(qn(tag)):
            sp.remove(e)
    sp.append(el("w:cols", num=cols, space=int(COL_GAP * DXA)) if cols > 1 else el("w:cols", space=0))
    if continuous:
        sp.append(el("w:type", val="continuous"))
    sect_child_order(sp)


# ------------------------------------------------------------------ styles
def reference_doc(pandoc, path):
    with open(path, "wb") as f:
        f.write(subprocess.run([pandoc, "--print-default-data-file", "reference.docx"],
                               check=True, capture_output=True).stdout)
    d = docx.Document(path)
    st = d.styles
    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text", "Abstract", "Bibliography",
                 "Footnote Text", "Author", "Date", "Title", "Subtitle"):
        if name in st:
            set_style_font(st[name], SERIF, 10, bold=False, italic=False)
            pf = st[name].paragraph_format
            pf.space_before, pf.space_after = Pt(0), Pt(0)
            pf.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
            pf.line_spacing = Pt(12)
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pf.first_line_indent = Inches(0)
    st["Body Text"].paragraph_format.first_line_indent = Inches(0.14)
    # body text on a fixed 12 pt grid, like \baselineskip in LaTeX; lines with inline math would
    # otherwise grow taller. Equations, figures, and headers keep flexible spacing.
    for name in ("Body Text", "First Paragraph", "Compact"):
        st[name].paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        st[name].paragraph_format.line_spacing = Pt(12)
        # LaTeX also shrinks word spaces to fill justified lines and Word only stretches them, so
        # Word sets the same text in about 2% more lines; -0.1 pt tracking makes up the difference
        rpr = st[name].element.get_or_add_rPr()
        for e in rpr.findall(qn("w:spacing")):
            rpr.remove(e)
        rpr.append(el("w:spacing", val=-2))
        reorder(rpr, RPR_ORDER)
    for name in ("Captioned Figure", "Figure", "Header", "Footer"):
        if name in st:
            st[name].paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    set_style_font(st["Footnote Text"], SERIF, 8)
    st["Footnote Text"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    st["Footnote Text"].paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    for name, italic in (("Heading 1", False), ("Heading 2", True), ("Heading 3", True)):
        set_style_font(st[name], SANS, 9, bold=True, italic=italic, caps=True)
        pf = st[name].paragraph_format
        pf.space_before, pf.space_after = Pt(9 if name == "Heading 1" else 6), Pt(3)
        pf.keep_with_next = True
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        no_hyphens(st[name].element.get_or_add_pPr())
    for name in ("Table Caption", "Image Caption", "Caption"):
        if name in st:
            set_style_font(st[name], SANS, 7, bold=False, italic=False)
            pf = st[name].paragraph_format
            pf.space_before, pf.space_after = Pt(4), Pt(4)
            pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
            pf.first_line_indent = Inches(0)
            no_hyphens(st[name].element.get_or_add_pPr())
    st["Table Caption"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    st["Table Caption"].paragraph_format.keep_with_next = True
    st["Image Caption"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st["Image Caption"].paragraph_format.keep_with_next = False
    for name in ("Captioned Figure", "Figure"):
        if name in st:
            st[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            st[name].paragraph_format.keep_with_next = True
            st[name].paragraph_format.space_before = Pt(6)
    if "Source Code" in st:
        set_style_font(st["Source Code"], MONO, 7.5)
        st["Source Code"].paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    if "Verbatim Char" in st:
        set_style_font(st["Verbatim Char"], MONO, 10)
    if "Hyperlink" in st:
        st["Hyperlink"].font.color.rgb = BLACK
        st["Hyperlink"].font.underline = False
    d.save(path)


# ------------------------------------------------------------------ layout
def polish(path, rules, assets):
    d = docx.Document(path)
    paras = list(d.paragraphs)
    markers = []

    for p in paras:
        t = p.text
        if t.startswith("§TITLE§"):
            strip_token(p, "§TITLE§")
            font_runs(p, SANS_TITLE, 22, bold=True)
            fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=6, after=16, line=26, keep_next=True)
            no_hyphens(p._p.get_or_add_pPr())
        elif t.startswith("§AUTHORS§"):
            strip_token(p, "§AUTHORS§")
            font_runs(p, SANS, 10, bold=True)
            fmt(p, WD_ALIGN_PARAGRAPH.LEFT, after=1, keep_next=True)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        elif t.startswith("§AFF§"):
            strip_token(p, "§AFF§")
            font_runs(p, SERIF, 7)
            fmt(p, WD_ALIGN_PARAGRAPH.LEFT, after=3, keep_next=True)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        elif t.startswith("§CORR§"):
            strip_token(p, "§CORR§")
            font_runs(p, SERIF, 7.5)
            fmt(p, WD_ALIGN_PARAGRAPH.LEFT, after=20, keep_next=True)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        elif t.startswith("§ABS§") or t.startswith("§KEY§"):
            tok = t[:5]
            strip_token(p, tok)
            font_runs(p, SERIF, 10)
            label = next(r for r in all_runs(p) if r.text.strip())
            label.font.name, label.font.bold = SANS, True
            fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, after=14 if tok == "§ABS§" else 22, first=-0.13, left=0.13)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
            p.paragraph_format.line_spacing = Pt(12)
            add_tab_stop(p, 0.13)
            leading_picture(p, assets["bullet"], 14)
        elif t.startswith("§DROP§"):
            r0 = next(r for r in all_runs(p) if "§DROP§" in r.text)
            m = re.search(r"§DROP§(.)§", r0.text)
            letter = m.group(1)
            r0.text = r0.text.replace(m.group(0), "", 1)
            drop_cap(p, letter)
            fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY)
        elif t.startswith("§NOTE§"):
            strip_token(p, "§NOTE§")
            font_runs(p, SERIF, 7.5)
            fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=2, after=8)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        elif t.startswith("§REF§"):
            strip_token(p, "§REF§")
            font_runs(p, SERIF, 8)
            fmt(p, WD_ALIGN_PARAGRAPH.LEFT, after=0, first=-0.27, left=0.27)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            add_tab_stop(p, 0.27)
            label_tab(p)
        elif t.startswith("§BIO§"):
            strip_token(p, "§BIO§")
            photo = re.search(r"§PHOTO:([^§]+)§", p.text)
            if photo:
                strip_token(p, photo.group(0))
            font_runs(p, SERIF, 8)
            name = next(r for r in all_runs(p) if r.text.strip())
            name.font.name, name.font.bold = SANS, True
            fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, before=12, after=0)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            if photo:
                float_picture(p, os.path.join(PAPER, "figures", "authors", photo.group(1)), width_in=1.0)
                clear_floats(p)
        elif t.startswith("§EOD§"):
            strip_token(p, "§EOD§")
            fmt(p, WD_ALIGN_PARAGRAPH.RIGHT, before=4)
            p.add_run().add_picture(assets["eod"], width=Pt(14))
        elif t.startswith("§BLANK§"):
            strip_token(p, "§BLANK§")
            fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY)
        elif t.strip() in ("§FRONT_END§", "§WIDE_START§", "§WIDE_END§"):
            markers.append((p, t.strip()))
        elif p.style.name in ("Table Caption", "Image Caption", "Caption") and p.runs:
            font_runs(p, SANS, 7)
            all_runs(p)[0].font.bold = True
        elif p.style.name == "Source Code":
            # the serialization example, set like the LaTeX verbatim block at 8 pt
            font_runs(p, MONO, 8)
            fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=3, after=3)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        elif p.style.name.startswith("Heading"):
            font_runs(p)

    # data tables, in the order of the LaTeX source
    tables = list(d.tables)
    for t, rule in zip(tables, rules):
        format_table(t, rule)
    if len(tables) != len(rules):
        print("warning: %d tables in Word, %d in LaTeX" % (len(tables), len(rules)))

    number_equations(d)
    list_indents(d)
    page_setup(d, assets, markers)
    settings(d)
    fix_schema(d)
    d.save(path)


def set_properties(path, tex):
    """Title, authors, and keywords in the document properties, which submission systems and the PDF read."""
    title, _ = group(tex, re.search(r"\\title\s*(?=\{)", tex).end())
    author_src, _ = group(tex, re.search(r"\\author\s*(?=\{)", tex).end())
    names = re.findall(r"\\uppercase\{([^}]*)\}", author_src)
    (_, _, keywords), = env_blocks(tex, "keywords")
    d = docx.Document(path)
    cp = d.core_properties
    cp.title = " ".join(title.split())
    cp.author = "; ".join(names)
    cp.last_modified_by = names[0] if names else ""
    cp.subject = "IEEE Access"
    cp.keywords = " ".join(keywords.split()).rstrip(".")
    d.save(path)


def fix_schema(d):
    """Repair the few constructs that pandoc and python-docx write against the Office XML schema."""
    m = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
    root = d.element.body
    for rpr in root.iter(m + "rPr"):
        # normal text and a math style are alternatives; keep the normal-text flag
        if rpr.find(m + "nor") is not None:
            for sty in rpr.findall(m + "sty"):
                rpr.remove(sty)
    for mcpr in root.iter(m + "mcPr"):
        count, jc = mcpr.find(m + "count"), mcpr.find(m + "mcJc")
        if count is not None and jc is not None and list(mcpr).index(count) > list(mcpr).index(jc):
            mcpr.remove(count)
            jc.addprevious(count)
    for pgmar in root.iter(qn("w:pgMar")):
        for attr in ("w:header", "w:footer", "w:gutter"):
            if pgmar.get(qn(attr)) is None:
                pgmar.set(qn(attr), "0")


def drop_cap(p, letter):
    dc = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    ppr.append(el("w:framePr", dropCap="drop", lines=2, wrap="around", vAnchor="text", hAnchor="text"))
    ppr.append(el("w:spacing", before=0, after=0, line=480, lineRule="exact"))
    dc.append(ppr)
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rpr.append(el("w:rFonts", ascii=SERIF, hAnsi=SERIF, cs=SERIF))
    rpr.append(OxmlElement("w:b"))
    rpr.append(el("w:color", val="000000"))
    rpr.append(el("w:position", val=-3))
    rpr.append(el("w:sz", val=57))
    r.append(rpr)
    tx = OxmlElement("w:t")
    tx.text = letter
    r.append(tx)
    dc.append(r)
    p._p.addprevious(dc)


def label_tab(p):
    """Replace the space after the reference label [n] by a tab, for a hanging layout."""
    r = all_runs(p)[0]
    m = re.match(r"(\[\d+\]) (.*)", r.text, re.S)
    if not m:
        return
    r.text = m.group(1)
    r.add_tab()
    rest = copy.deepcopy(r._r)
    for e in list(rest):
        if e.tag != qn("w:rPr"):
            rest.remove(e)
    tx = OxmlElement("w:t")
    tx.set(qn("xml:space"), "preserve")
    tx.text = m.group(2)
    rest.append(tx)
    r._r.addnext(rest)


def format_table(t, rule):
    tbl = t._tbl
    wide = tbl.tblPr.find(qn("w:tblW")) is not None and tbl.tblPr.find(qn("w:tblW")).get(qn("w:type")) == "pct"
    table_props(tbl)
    if wide:
        tbl.tblPr.find(qn("w:tblW")).set(qn("w:type"), "pct")
        tbl.tblPr.find(qn("w:tblW")).set(qn("w:w"), "5000")
    rows = tbl.tr_lst
    n = len(rows)
    if rule["rows"] != n:
        print("warning: table rows differ (Word %d, LaTeX %d)" % (n, rule["rows"]))
    for i, tr in enumerate(rows):
        col = 1
        for tc in tr.tc_lst:
            span_el = tc.tcPr.find(qn("w:gridSpan")) if tc.tcPr is not None else None
            span = int(span_el.get(qn("w:val"))) if span_el is not None else 1
            top = i in rule["hlines"] or any(r == i and a <= col and col + span - 1 <= b for r, a, b in rule["clines"])
            bottom = i == n - 1 and n in rule["hlines"]
            set_cell_borders(tc, top=top, bottom=bottom, left=True, right=True)
            col += span
        for tc in tr.tc_lst:
            for pe in tc.findall(qn("w:p")):
                p = Paragraph(pe, t._parent)
                font_runs(p, size=8)
                pf = p.paragraph_format
                pf.space_before, pf.space_after = Pt(1), Pt(1)
                pf.first_line_indent = Inches(0)
                pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
                pf.keep_with_next = i < n - 1
        trpr = tr.get_or_add_trPr()
        for e in trpr.findall(qn("w:cantSplit")):
            trpr.remove(e)
        trpr.append(OxmlElement("w:cantSplit"))


def number_equations(d):
    for mt in list(d.element.body.iter(qn("m:t"))):
        if not (mt.text or "").startswith("EQNUM"):
            continue
        number = mt.text[len("EQNUM"):]
        anchor = mt
        while anchor is not None and anchor.tag != qn("w:p"):
            anchor = anchor.getparent()
        mr = mt.getparent()
        prev = mr.getprevious()
        mr.getparent().remove(mr)
        while prev is not None and prev.tag == qn("m:r") and not "".join(prev.itertext()).strip():
            nxt = prev.getprevious()
            prev.getparent().remove(prev)
            prev = nxt
        if anchor is None:
            continue
        table = d.add_table(rows=1, cols=3)
        tbl = table._tbl
        anchor.addprevious(tbl)
        total = int(COL_W * DXA)
        left, right = int(0.08 * DXA), int(0.3 * DXA)
        widths = [left, total - left - right, right]
        table_props(tbl, width_dxa=total, cell_margin_dxa=0)
        grid = tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(w))
        cells = table.rows[0].cells
        for c, w in zip(cells, widths):
            tcpr = c._tc.get_or_add_tcPr()
            tcw = tcpr.find(qn("w:tcW"))
            if tcw is None:
                tcw = OxmlElement("w:tcW")
                tcpr.insert(0, tcw)
            tcw.set(qn("w:w"), str(w))
            tcw.set(qn("w:type"), "dxa")
            set_cell_borders(c._tc)
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        mid = cells[1]._tc
        for pe in mid.findall(qn("w:p")):
            mid.remove(pe)
        mid.append(anchor)
        eq = Paragraph(anchor, cells[1])
        fmt(eq, WD_ALIGN_PARAGRAPH.CENTER, before=2, after=2)
        eq.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        num_p = cells[2].paragraphs[0]
        run = num_p.add_run("(%s)" % number)
        run.font.name, run.font.size, run.font.color.rgb = SERIF, Pt(10), BLACK
        fmt(num_p, WD_ALIGN_PARAGRAPH.RIGHT)
        fmt(cells[0].paragraphs[0])
        # the text after a formula continues its paragraph, so it is not indented
        nxt = tbl.getnext()
        if nxt is not None and nxt.tag == qn("w:p"):
            Paragraph(nxt, d._body).paragraph_format.first_line_indent = Inches(0)


def list_indents(d):
    try:
        numbering = d.part.numbering_part.element
    except (KeyError, NotImplementedError):
        return
    for lvl in numbering.iter(qn("w:lvl")):
        if lvl.get(qn("w:ilvl")) != "0":
            continue
        ppr = lvl.find(qn("w:pPr"))
        if ppr is None:
            ppr = OxmlElement("w:pPr")
            lvl.append(ppr)
        ind = ppr.find(qn("w:ind"))
        if ind is None:
            ind = OxmlElement("w:ind")
            ppr.append(ind)
        ind.set(qn("w:left"), str(int(0.2 * DXA)))
        ind.set(qn("w:hanging"), str(int(0.13 * DXA)))


def page_setup(d, assets, markers):
    sec = d.sections[0]
    sec.page_width, sec.page_height = Inches(PAGE_W), Inches(PAGE_H)
    sec.left_margin, sec.right_margin = Inches(MARGIN_L), Inches(MARGIN_R)
    sec.top_margin, sec.bottom_margin = Inches(MARGIN_T), Inches(MARGIN_B)
    sec.header_distance, sec.footer_distance = Inches(HEADER_DIST), Inches(FOOTER_DIST)
    sec.different_first_page_header_footer = True
    d.settings.odd_and_even_pages_header_footer = True
    header_paragraph(sec.first_page_header.paragraphs[0], assets["logo"], WD_ALIGN_PARAGRAPH.RIGHT)
    header_paragraph(sec.header.paragraphs[0], assets["logo_small"], WD_ALIGN_PARAGRAPH.RIGHT)
    header_paragraph(sec.even_page_header.paragraphs[0], assets["logo_small"], WD_ALIGN_PARAGRAPH.LEFT)
    page_field_paragraph(sec.first_page_footer.paragraphs[0], WD_ALIGN_PARAGRAPH.RIGHT)
    page_field_paragraph(sec.footer.paragraphs[0], WD_ALIGN_PARAGRAPH.RIGHT)
    page_field_paragraph(sec.even_page_footer.paragraphs[0], WD_ALIGN_PARAGRAPH.LEFT)

    body_sp = d.element.body.find(qn("w:sectPr"))
    for p, kind in markers:
        sp = copy.deepcopy(body_sp)
        if kind == "§FRONT_END§":
            configure_sectpr(sp, cols=1, continuous=False, keep_headers=True)
        else:
            configure_sectpr(sp, cols=2 if kind == "§WIDE_START§" else 1, continuous=True, keep_headers=False)
        for r in list(p._p.iter(qn("w:r"))):
            r.getparent().remove(r)
        fmt(p, line=1)
        ppr = p._p.get_or_add_pPr()
        rpr = OxmlElement("w:rPr")
        rpr.append(el("w:sz", val=2))
        ppr.append(rpr)
        ppr.append(sp)
        reorder(ppr, PPR_ORDER)
    configure_sectpr(body_sp, cols=2, continuous=True, keep_headers=False)


def settings(d):
    s = d.settings.element
    for tag in ("w:autoHyphenation", "w:consecutiveHyphenLimit", "w:hyphenationZone"):
        for e in s.findall(qn(tag)):
            s.remove(e)
    after = s.find(qn("w:defaultTabStop"))
    new = [el("w:autoHyphenation", val="true"), el("w:hyphenationZone", val=100)]
    if after is not None:
        for e in reversed(new):
            after.addnext(e)
    else:
        for e in new:
            s.insert(0, e)


# ------------------------------------------------------------------ main
def main():
    pandoc = pypandoc.get_pandoc_path()
    tex_path, aux_path = os.path.join(SUB, "main.tex"), os.path.join(SUB, "main.aux")
    for p in (tex_path, aux_path):
        if not os.path.exists(p):
            sys.exit("missing %s; run experiments/build_paper.py first" % p)
    with open(tex_path, encoding="utf-8") as f:
        tex = f.read()
    labels = labels_from_aux(aux_path)
    with tempfile.TemporaryDirectory() as tmp:
        figdir = os.path.join(tmp, "figures")
        os.makedirs(figdir)
        for name in os.listdir(os.path.join(SUB, "figures")):
            if name.endswith(".pdf"):
                pdf = fitz.open(os.path.join(SUB, "figures", name))
                pdf[0].get_pixmap(dpi=300).save(os.path.join(figdir, name[:-4] + ".png"))
        assets = {"logo": os.path.join(PAPER, "logo.png"), "logo_small": os.path.join(PAPER, "notaglinelogo.png"),
                  "bullet": os.path.join(PAPER, "bullet.png"), "eod": os.path.join(tmp, "eod.png")}
        Image.open(assets["bullet"]).rotate(90, expand=True).save(assets["eod"])
        src, nrefs, rules = transform(tex, labels, figdir)
        src_path = os.path.join(tmp, "word.tex")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(src)
        ref = os.path.join(tmp, "reference.docx")
        reference_doc(pandoc, ref)
        res = subprocess.run([pandoc, src_path, "-f", "latex", "-t", "docx", "-o", OUT, "--reference-doc", ref,
                              "--resource-path", tmp], capture_output=True, text=True, encoding="utf-8")
        if res.returncode != 0:
            sys.exit(res.stderr)
        warnings = [w for w in res.stderr.splitlines() if w.strip()]
        polish(OUT, rules, assets)
    set_properties(OUT, tex)
    d = docx.Document(OUT)
    leftover = [p.text[:80] for p in d.paragraphs if "§" in p.text or re.search(r"\\[a-zA-Z]+|EQNUM", p.text)]
    print("wrote %s: %d paragraphs, %d tables, %d images, %d references, %d sections" % (
        OUT, len(d.paragraphs), len(d.tables), len(d.inline_shapes), nrefs, len(d.sections)))
    for w in warnings[:20]:
        print("pandoc:", w)
    for t in leftover[:20]:
        print("check:", t)


if __name__ == "__main__":
    main()

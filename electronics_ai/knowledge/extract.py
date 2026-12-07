"""Text, tables, formulas, figure references and metadata from PDF and HTML documents.

Every extracted unit keeps the 1-based page it came from, so downstream collections can
cite "document sha256 + version + page" for any fact.
"""

from __future__ import annotations

import html
import os
import re
import subprocess
import tempfile
import unicodedata
from html.parser import HTMLParser

from . import pdf, poppler

EXTRACTOR_VERSION = "vortex-knowledge-extract-3"

CAPTION = re.compile(r"^\s*(Figure|Fig\.|Figura|Table|Tabela|Tab\.)\s*([A-Z]?\d+(?:[-.]\d+)*)\s*[.:\-–—]?\s*(.{0,160})", re.I)
SCHEMATIC = re.compile(r"(?i)schematic|esquem[aá]tic|circuit|application\s+(?:circuit|diagram)|typical\s+application|"
                       r"reference\s+design|implementation|connection\s+diagram|pcb\s+layout|layout\s+example")
BLOCK = re.compile(r"(?i)block\s+diagram|diagrama\s+de\s+blocos|functional\s+diagram")
EQ_NUMBER = re.compile(r"\(\s*\d{1,3}\s*\)\s*$")
MATHY = re.compile(r"[=≈≤≥∑∫√±×÷∂πΩµμλτω]|\b(?:sqrt|ln|log|exp)\b")
DOC_NUMBER = re.compile(r"\b(?:S[A-Z]{3}\d{3,4}[A-Z]?|"
                        r"TIDU[A-Z0-9]{3,5}|AN-?\d{3,5}[A-Z]?|UM\d{3,5}|DS\d{5,8}[A-Z]?|AN_\d{4}_[A-Z0-9_]+|"
                        r"AND\d{4}/?D?|ER\d{4}|MT-\d{3})\b")
REVISION = re.compile(r"\b(?:Rev(?:ision)?\.?|REV(?:ISION)?\.?|[Vv]ersion|Ver\.)\s*:?\s*([0-9]+(?:\.[0-9]+)*|[A-Z](?![A-Za-z]))")
COPYRIGHT_YEAR = re.compile(r"(?i)(?:copyright|©|\(c\))[^\n]{0,20}?(?:\d{4}\s*[-–]\s*)?(\d{4})")
REVISED = re.compile(r"(?i)\b(?:revised|revisado|updated|published|released)\b[^\n]{0,25}?\b((?:19|20)\d{2})\b")
YEAR = re.compile(r"\b(19[89]\d|20[0-4]\d)\b")


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[ \t ]+", " ", text)


# ---------------------------------------------------------------- PDF layout

class Line:
    __slots__ = ("y", "x", "x1", "size", "cells")

    def __init__(self, span):
        self.y, self.x, self.x1, self.size = span.y, span.x, span.x1, span.size
        self.cells = [[span]]

    def text(self, sep=" | "):
        return sep.join(" ".join(s.text.strip() for s in cell if s.text.strip()) for cell in self.cells).strip()


def columns(spans, width):
    """Split a two-column page at the gutter, else keep one column."""
    if len(spans) < 40 or not width:
        return [spans]
    best = None
    for frac in [i / 100 for i in range(35, 66)]:
        gx = width * frac
        crossing = sum(1 for s in spans if s.x < gx - 2 and s.x1 > gx + 2)
        left = sum(1 for s in spans if s.x1 <= gx)
        right = len(spans) - left - crossing
        if crossing <= 0.03 * len(spans) and min(left, right) >= 0.2 * len(spans):
            score = crossing - min(left, right) / len(spans)
            if best is None or score < best[0]:
                best = (score, gx)
    if best is None:
        return [spans]
    gx = best[1]
    full = [s for s in spans if s.x < gx - 2 and s.x1 > gx + 2]
    left = [s for s in spans if s.x1 <= gx + 2 and s not in full]
    right = [s for s in spans if s not in full and s not in left]
    return [full + left, right] if len(full) < 0.05 * len(spans) else [spans]


def lines_of(spans):
    out = []
    for s in sorted(spans, key=lambda s: (-round(s.y, 1), s.x)):
        line = out[-1] if out else None
        if line and abs(line.y - s.y) <= 0.5 * max(1.0, min(line.size, s.size)):
            gap = s.x - line.x1
            if gap > 1.6 * max(line.size, s.size):
                line.cells.append([s])
            else:
                line.cells[-1].append(s)
            line.x1 = max(line.x1, s.x1)
        else:
            out.append(Line(s))
    for line in out:
        for cell in line.cells:
            cell.sort(key=lambda s: s.x)
    return out


def tables_of(lines, page):
    """Runs of ≥3 consecutive lines with ≥3 aligned cells form a table."""
    tables, run = [], []

    def close():
        if len(run) >= 3:
            rows = [[" ".join(s.text.strip() for s in cell).strip() for cell in line.cells] for line in run]
            tables.append({"page": page, "rows": rows, "columns": max(len(r) for r in rows)})

    for line in lines:
        if len(line.cells) >= 3 and (not run or abs(len(line.cells) - len(run[-1].cells)) <= 2):
            run.append(line)
        else:
            close()
            run = [line] if len(line.cells) >= 3 else []
    close()
    return tables


def formulas_of(lines, page):
    out = []
    for line in lines:
        text = line.text(" ")
        words = re.findall(r"[A-Za-z]{4,}", text)
        if 3 <= len(text) <= 160 and MATHY.search(text) and "=" in text and len(words) <= 6:
            out.append({"page": page, "text": text, "numbered": bool(EQ_NUMBER.search(text))})
        elif EQ_NUMBER.search(text) and MATHY.search(text) and len(words) <= 8:
            out.append({"page": page, "text": text, "numbered": True})
    return out


def captions_of(lines, page):
    figures, tables = [], []
    for line in lines:
        text = line.text(" ")
        m = CAPTION.match(text)
        if not m or len(text) > 220 or re.search(r"\.{5,}|…{2,}", text):
            continue  # table-of-contents entries carry dot leaders
        if re.match(r"^(shows|is|are|illustrates|depicts|mostra|apresenta|and|e)\b", m.group(3).strip(), re.I):
            continue  # a sentence that mentions the figure, not its caption
        kind = m.group(1).lower()
        entry = {"page": page, "label": f"{m.group(1).title()} {m.group(2)}", "caption": m.group(3).strip()}
        if kind.startswith(("tab",)):
            tables.append(entry)
        else:
            entry["kind"] = "schematic" if SCHEMATIC.search(text) else "block-diagram" if BLOCK.search(text) else "figure"
            figures.append(entry)
    return figures, tables


def extract_pdf(data: bytes, max_pages=2000):
    doc = pdf.Document(data)
    info = doc.info()
    pages = doc.pages()
    reader = pdf.PageReader(doc)
    out_pages, tables, formulas, figures, table_captions = [], [], [], [], []
    errors = 0
    for i, page in enumerate(pages[:max_pages], start=1):
        box = doc.resolve(page.get("CropBox") or page.get("MediaBox")) or [0, 0, 612, 792]
        try:
            width = float(doc.resolve(box[2])) - float(doc.resolve(box[0]))
        except (TypeError, ValueError, IndexError):
            width = 612.0
        try:
            spans, images, paths = reader.read(page)
        except (pdf.PDFError, RecursionError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError):
            errors += 1
            spans, images, paths = [], [], 0
        page_lines = []
        for col in columns(spans, width):
            page_lines += lines_of(col)
        text = "\n".join(line.text() for line in page_lines)
        figs, tcaps = captions_of(page_lines, i)
        figures += figs
        table_captions += tcaps
        tables += tables_of(page_lines, i)
        formulas += formulas_of(page_lines, i)
        big = [im for im in images if im.get("w", 0) * im.get("h", 0) > 2500]
        out_pages.append({"page": i, "text": normalize(text), "chars": len(text), "images": len(big),
                          "vector_paths": paths, "lines": len(page_lines)})
    unmapped = sum(f.unmapped for f in reader.fonts.values())
    try:
        outline = doc.outline()
    except (pdf.PDFError, RecursionError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        outline = []
    return {"format": "pdf", "extractor": EXTRACTOR_VERSION, "info": info, "page_count": len(pages),
            "pages": out_pages, "tables": tables, "table_captions": table_captions, "formulas": formulas,
            "figures": figures, "outline": outline, "encrypted": doc.encrypted,
            "errors": {"pages_failed": errors, "unmapped_glyphs": unmapped}}


def join_words(words):
    """Join poppler words; glue touching words and mark smaller, touching words as subscripts (V_IN)."""
    out = ""
    for i, w in enumerate(words):
        if i:
            prev = words[i - 1]
            gap, h, ph = w[0] - prev[2], w[3] - w[1], prev[3] - prev[1]
            if gap < 0.8 and h < 0.85 * ph and w[3] > prev[3] - 0.15 * ph:
                out += "_"
            elif gap >= 0.8 or not (prev[4][-1:].isalnum() and w[4][:1].isalnum()):
                out += " " if gap >= 0.8 else ""
        out += w[4]
    return out


def block_formulas(blocks, page):
    """A numbered equation whose numerator/denominator sit on separate lines is kept as one formula."""
    out = []
    for texts in [[join_words(line) for block in blocks for line in block]]:  # page reading order
        for i, text in enumerate(texts):
            if not EQ_NUMBER.search(text):
                continue
            start = i
            while start > 0 and i - start < 5 and (len(texts[start - 1]) <= 40 or "=" in texts[start - 1]):
                start -= 1
                if "=" in texts[start]:
                    break  # the line with "=" opens the equation
            if start < i and any(MATHY.search(t) for t in texts[start:i + 1]):
                out.append({"page": page, "text": " ⏎ ".join(texts[start:i + 1])[:300], "numbered": True,
                            "lines": i + 1 - start})
    return out


class _PLine:
    """A poppler text line, shaped like ``Line`` for the caption and formula detectors."""
    __slots__ = ("words",)

    def __init__(self, words):
        self.words = words

    def text(self, sep=" "):
        return join_words(self.words)


OCR_MAX_PAGES = int(os.environ.get("VORTEX_OCR_MAX_PAGES", "400"))  # CPU bound: ~2-4 s per page


def extract_pdf_poppler(data: bytes, max_pages=2000):
    with tempfile.NamedTemporaryFile(suffix=".pdf") as handle:
        handle.write(data)
        handle.flush()
        path = handle.name
        meta = poppler.info(path)
        try:
            raster = poppler.images(path)
        except (RuntimeError, subprocess.TimeoutExpired):
            raster = {}
        out_pages, tables, formulas, figures, table_captions = [], [], [], [], []
        ocr_ok, ocr_done, ocr_conf = poppler.ocr_available(), 0, []
        for number, width, height, blocks in poppler.bbox_pages(path, 1, min(max_pages, int(meta.get("Pages", max_pages) or max_pages))):
            page_ocr = None
            text_chars = sum(len(w[4]) for block in blocks for line in block for w in line)
            if text_chars < 40 and ocr_ok and ocr_done < OCR_MAX_PAGES and (raster.get(number) or not blocks):
                try:  # scanned page: no usable text layer, so read the rendered page
                    ocr_blocks, conf = poppler.ocr_page(path, number)
                    ocr_done += 1
                    if sum(len(w[4]) for b in ocr_blocks for l in b for w in l) > text_chars:
                        blocks, page_ocr = ocr_blocks, round(conf, 1)
                        ocr_conf.append(conf)
                except (RuntimeError, subprocess.TimeoutExpired):
                    pass
            text = "\n".join("\n".join(join_words(line) for line in block) for block in blocks)
            plines = [_PLine(line) for block in blocks for line in block]
            spans = [pdf.Span(w[0], height - w[3], w[2], max(1.0, w[3] - w[1]), w[4], "") for line in
                     (l for block in blocks for l in block) for w in line]
            figs, tcaps = captions_of(plines, number)
            figures += figs
            table_captions += tcaps
            tables += tables_of(lines_of(spans), number)
            stacked = block_formulas(blocks, number)
            numbered = {f["text"].split(" ⏎ ")[-1] for f in stacked}
            formulas += stacked + [f for f in formulas_of(plines, number) if f["text"] not in numbered]
            big = [im for im in raster.get(number, []) if im[0] * im[1] >= 10000 and im[2] != "smask"]
            out_pages.append({"page": number, "text": normalize(text), "chars": len(text), "images": len(big),
                              "vector_paths": 0, "lines": len(plines), **({"ocr_confidence": page_ocr} if page_ocr is not None else {})})
    outline, info = [], {k: meta[k] for k in ("Title", "Author", "Subject", "Keywords", "Creator", "Producer",
                                               "CreationDate", "ModDate") if meta.get(k)}
    try:
        doc = pdf.Document(data)
        outline = doc.outline()
    except (pdf.PDFError, RecursionError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        pass
    replacement = sum(p["text"].count("\ufffd") for p in out_pages)
    return {"format": "pdf", "extractor": EXTRACTOR_VERSION, "backend": poppler.version(), "info": info,
            "page_count": int(meta.get("Pages") or len(out_pages)), "pages": out_pages, "tables": tables,
            "table_captions": table_captions, "formulas": formulas, "figures": figures, "outline": outline,
            "encrypted": meta.get("Encrypted", "no").startswith("yes"),
            "errors": {"pages_failed": 0, "unmapped_glyphs": replacement},
            **({"ocr": {"engine": poppler.ocr_version(), "pages": len(ocr_conf), "dpi": poppler.OCR_DPI,
                        "mean_confidence": round(sum(ocr_conf) / len(ocr_conf), 1)}} if ocr_conf else {})}


# ---------------------------------------------------------------- HTML

class _HTML(HTMLParser):
    SKIP = {"script", "style", "noscript", "nav", "header", "footer", "svg", "form", "button", "aside"}
    BLOCKS = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "br", "section", "article", "dt", "dd",
              "caption", "figcaption", "table", "blockquote"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip, self.title, self.in_title = [], 0, "", False
        self.headings, self.tables, self.figures, self.links = [], [], [], []
        self.table, self.row, self.cell, self.heading, self.caption = None, None, None, None, None
        self.math = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in self.SKIP:
            self.skip += 1
        if tag == "title":
            self.in_title = True
        if tag == "a" and a.get("href"):
            self.links.append(a["href"])
        if tag in ("h1", "h2", "h3", "h4"):
            self.heading = [tag, ""]
        if tag == "table":
            self.table = []
        if tag == "tr" and self.table is not None:
            self.row = []
        if tag in ("td", "th") and self.row is not None:
            self.cell = ""
        if tag in ("figcaption", "caption"):
            self.caption = ""
        if tag == "img" and a.get("alt"):
            self.figures.append({"label": "img", "caption": a.get("alt", "")[:160], "src": a.get("src", "")[:300]})
        if tag == "math":
            self.math += 1
            self.parts.append(" [math] ")
        if tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag == "title":
            self.in_title = False
        if tag in ("h1", "h2", "h3", "h4") and self.heading:
            self.headings.append({"level": int(tag[1]), "title": " ".join(self.heading[1].split())[:200]})
            self.heading = None
        if tag in ("td", "th") and self.cell is not None and self.row is not None:
            self.row.append(" ".join(self.cell.split()))
            self.cell = None
        if tag == "tr" and self.row is not None and self.table is not None:
            if self.row:
                self.table.append(self.row)
            self.row = None
        if tag == "table" and self.table is not None:
            if len(self.table) >= 2:
                self.tables.append({"page": None, "rows": self.table, "columns": max(len(r) for r in self.table)})
            self.table = None
        if tag in ("figcaption", "caption") and self.caption is not None:
            text = " ".join(self.caption.split())
            if text:
                kind = "schematic" if SCHEMATIC.search(text) else "block-diagram" if BLOCK.search(text) else "figure"
                self.figures.append({"label": tag, "caption": text[:160], "kind": kind})
            self.caption = None
        if tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        if self.skip:
            return
        self.parts.append(data)
        if self.heading is not None:
            self.heading[1] += data
        if self.cell is not None:
            self.cell += data
        if self.caption is not None:
            self.caption += data


def extract_html(data: bytes, encoding=None):
    text = data.decode(encoding or "utf-8", errors="replace")
    parser = _HTML()
    try:
        parser.feed(text)
        parser.close()
    except (AssertionError, ValueError):
        pass
    body = re.sub(r"\n\s*\n+", "\n\n", normalize("".join(parser.parts))).strip()
    lines = [l for l in body.splitlines() if l.strip()]
    formulas = [{"page": None, "text": l.strip(), "numbered": bool(EQ_NUMBER.search(l))} for l in lines
                if "=" in l and MATHY.search(l) and len(l) <= 160 and len(re.findall(r"[A-Za-z]{4,}", l)) <= 6]
    return {"format": "html", "extractor": EXTRACTOR_VERSION, "info": {"Title": html.unescape(parser.title.strip())},
            "page_count": 1, "pages": [{"page": 1, "text": body, "chars": len(body), "images": len(parser.figures),
                                        "vector_paths": 0, "lines": len(lines)}],
            "tables": parser.tables, "table_captions": [], "formulas": formulas, "figures": parser.figures,
            "outline": [{"title": h["title"], "level": h["level"] - 1, "page": None} for h in parser.headings],
            "links": parser.links, "math_elements": parser.math, "encrypted": False,
            "errors": {"pages_failed": 0, "unmapped_glyphs": 0}}


def extract(data: bytes, content_type: str):
    if data[:5] == b"%PDF-" or "pdf" in (content_type or ""):
        if poppler.available() and os.environ.get("VORTEX_PDF_BACKEND", "poppler") == "poppler":
            try:
                return extract_pdf_poppler(data)
            except (RuntimeError, subprocess.TimeoutExpired, OSError) as error:
                result = extract_pdf(data)  # pure-Python fallback, recorded in the result
                result["backend_fallback"] = f"{type(error).__name__}: {str(error)[:200]}"
                return result
        result = extract_pdf(data)
        result["backend"] = "vortex-pure-python"
        return result
    if (content_type or "").startswith("application/x-kicad-symbol"):
        return extract_kicad_symbols(data)
    if (content_type or "").startswith(("text/x-rst", "text/markdown", "text/plain")):
        return extract_text(data, content_type)
    if "html" in (content_type or "") or data.lstrip()[:1] == b"<":
        charset = re.search(r"charset=([\w-]+)", content_type or "")
        return extract_html(data, charset.group(1) if charset else None)
    raise ValueError(f"Unsupported content type: {content_type}")


# ---------------------------------------------------------------- reStructuredText / Markdown

RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+:.])\1{2,}\s*$")
MD_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
DIRECTIVE = re.compile(r"^\.\.\s+([\w-]+)::\s*(.*)$")


def extract_text(data: bytes, content_type: str):
    """Documentation sources (ESP-IDF, Zephyr, KiCad, hardware READMEs). One "page" per top-level section,
    so every chunk still points to a stable anchor; math, tables, figures and code blocks are kept."""
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    rst = "rst" in content_type
    lines = text.split("\n")
    sections, current, title, headings = [], [], "", []
    formulas, figures, tables, table_rows = [], [], [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        heading = None
        if rst and line.strip() and RST_UNDERLINE.match(nxt) and len(nxt.strip()) >= len(line.strip()) - 1 \
                and not RST_UNDERLINE.match(line):
            heading, skip = line.strip(), 2
        elif not rst and MD_HEADING.match(line):
            heading, skip = MD_HEADING.match(line).group(2), 1
        if heading:
            if current and any(l.strip() for l in current[1:]):  # a heading alone does not make a page
                sections.append(current)
            current = [heading]
            headings.append((heading, len(sections) + 1))
            title = title or heading
            i += skip
            continue
        directive = DIRECTIVE.match(line.strip()) if rst else None
        page = len(sections) + 1
        if directive and directive.group(1) == "math" or (not rst and line.strip() == "$$"):
            body, i = [], i + 1
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()) and lines[i].strip() != "$$":
                if lines[i].strip() and not lines[i].strip().startswith(":"):
                    body.append(lines[i].strip())
                i += 1
            if not rst:
                i += 1
            if body:
                formulas.append({"text": " ⏎ ".join(body), "page": page, "numbered": False, "lines": len(body)})
                current.append(" ".join(body))
            continue
        if directive and directive.group(1) in ("figure", "image", "blockdiag", "seqdiag", "wavedrom"):
            caption, j = "", i + 1
            while j < len(lines) and (lines[j].startswith((" ", "\t")) or not lines[j].strip()):
                if lines[j].strip() and not lines[j].strip().startswith(":") and not caption:
                    caption = lines[j].strip()
                j += 1
            figures.append({"label": directive.group(1), "caption": caption[:200] or directive.group(2)[:200],
                            "page": page, "kind": "block-diagram" if "diag" in directive.group(1) else "figure",
                            "src": directive.group(2)[:300]})
        piped = line.strip().startswith("|") and line.strip().endswith("|")
        if piped and not set(line.strip()) <= set("|-:=+ "):
            table_rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif piped:
            pass  # header separator row of a Markdown table
        elif table_rows:
            if len(table_rows) >= 2:
                tables.append({"page": page, "rows": table_rows, "columns": max(map(len, table_rows))})
            table_rows = []
        for inline in re.findall(r":math:`([^`]+)`|(?<!\$)\$([^$\n]{3,80})\$(?!\$)", line):
            expr = inline[0] or inline[1]
            if re.search(r"[=<>]|\\frac|\^", expr):
                formulas.append({"text": expr, "page": page, "numbered": False, "lines": 1})
        current.append(line)
        i += 1
    if table_rows and len(table_rows) >= 2:
        tables.append({"page": len(sections) + 1, "rows": table_rows, "columns": max(map(len, table_rows))})
    if current and any(l.strip() for l in current[1:]):
        sections.append(current)
    pages = []
    for number, section in enumerate(sections, start=1):
        body = normalize("\n".join(section))
        pages.append({"page": number, "text": body, "chars": len(body), "images": 0, "vector_paths": 0,
                      "lines": len(section)})
    outline = [{"title": h, "page": min(n, max(1, len(sections))), "level": 1} for h, n in headings][:500]
    return {"format": "rst" if rst else "markdown" if "markdown" in content_type else "text",
            "extractor": EXTRACTOR_VERSION, "backend": "vortex-text", "info": {"Title": title[:200]} if title else {},
            "page_count": len(pages), "pages": pages, "tables": tables, "table_captions": [], "formulas": formulas,
            "figures": figures, "outline": outline, "encrypted": False,
            "errors": {"pages_failed": 0, "unmapped_glyphs": 0}}


# ---------------------------------------------------------------- KiCad symbol libraries (component pinouts)

SYM_START = re.compile(r'^\t\(symbol "([^"]+)"', re.M)
SYM_PROP = re.compile(r'\(property "([^"]+)" "((?:[^"\\]|\\.)*)"')
SYM_PIN = re.compile(r'\(pin (\w+) \w+[\s\S]*?\(name "((?:[^"\\]|\\.)*)"[\s\S]*?\(number "((?:[^"\\]|\\.)*)"')
SYM_EXTENDS = re.compile(r'\(extends "([^"]+)"\)')


def extract_kicad_symbols(data: bytes, per_page=25):
    """A ``.kicad_sym`` library becomes one record per part: description, keywords, footprint, datasheet link and
    the pin table (number, name, electrical type), which feeds pinout questions in the SFT collection."""
    text = data.decode("utf-8", errors="replace")
    starts = [m for m in SYM_START.finditer(text)]
    parts, tables = [], []
    for i, match in enumerate(starts):
        body = text[match.start(): starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        props = {k: v.replace('\\"', '"') for k, v in SYM_PROP.findall(body)}
        pins = sorted({(num, name, kind) for kind, name, num in SYM_PIN.findall(body)},
                      key=lambda p: (len(p[0]), p[0]))
        parent = SYM_EXTENDS.search(body)
        parts.append((match.group(1), props, pins, parent.group(1) if parent else None))
    pages = []
    for start in range(0, len(parts), per_page):
        lines = []
        number = start // per_page + 1
        for name, props, pins, parent in parts[start:start + per_page]:
            desc = props.get("Description") or props.get("ki_description") or ""
            line = f"{name}: {desc}".strip()
            if props.get("ki_keywords"):
                line += f" Keywords: {props['ki_keywords']}."
            if props.get("Footprint"):
                line += f" Footprint: {props['Footprint']}."
            if props.get("ki_fp_filters"):
                line += f" Footprint filters: {props['ki_fp_filters']}."
            if props.get("Datasheet") and props["Datasheet"] != "~":
                line += f" Datasheet: {props['Datasheet']}."
            if parent:
                line += f" Same symbol and pinout as {parent}."
            if pins:
                visible = [p for p in pins if p[1] not in ("~", "")] or pins
                line += " Pins: " + ", ".join(f"{n} {nm} ({k})" for n, nm, k in visible) + "."
                tables.append({"page": number, "caption": f"Pinout of {name}", "columns": 3,
                               "rows": [["Pin", "Name", "Type"]] + [list(p) for p in pins]})
            lines.append(line)
        body = normalize("\n".join(lines))
        pages.append({"page": number, "text": body, "chars": len(body), "images": 0, "vector_paths": 0,
                      "lines": len(lines)})
    return {"format": "kicad_sym", "extractor": EXTRACTOR_VERSION, "backend": "vortex-kicad-sym",
            "info": {"Title": f"KiCad symbol library ({len(parts)} parts)"}, "page_count": len(pages), "pages": pages,
            "tables": tables, "table_captions": [], "formulas": [], "figures": [],
            "outline": [{"title": p[0], "page": i // per_page + 1, "level": 1} for i, p in enumerate(parts)][:2000],
            "encrypted": False, "errors": {"pages_failed": 0, "unmapped_glyphs": 0}}


# ---------------------------------------------------------------- metadata

def identify(result, url=""):
    """Document number, revision and year from metadata, first pages and URL."""
    head = "\n".join(p["text"] for p in result["pages"][:2])[:6000]
    title = (result["info"].get("Title") or "").strip()
    in_url = set(DOC_NUMBER.findall(url.upper().replace("/", " ").replace(".PDF", " ")))
    numbers = DOC_NUMBER.findall(" ".join([title, head])) + sorted(in_url)
    ti = re.compile(r"^(S[A-Z]{3}\d{3,4})([A-Z]?)$")
    stems = [ti.match(n).group(1) if ti.match(n) else n for n in numbers]
    url_stems = {ti.match(n).group(1) if ti.match(n) else n for n in in_url}
    # deterministic choice: a number present in the URL, then the most frequent, then the first seen
    number = min(dict.fromkeys(stems), key=lambda n: (n not in url_stems, -stems.count(n), stems.index(n))) \
        if stems else None
    revision = None
    suffixes = sorted({ti.match(n).group(2) for n in numbers if ti.match(n) and ti.match(n).group(1) == number} - {""})
    if suffixes:
        revision = suffixes[-1]  # TI encodes the revision as the trailing letter of the literature number
    if revision is None:
        m = REVISION.search(head[:3000])
        revision = m.group(1) if m else None
    revised = [int(y) for y in REVISED.findall(head[:6000])]
    stamped = {int(y) for y in COPYRIGHT_YEAR.findall(head)}
    years = revised or [int(y) for y in YEAR.findall(head[:4000]) if int(y) not in stamped] or \
        [int(y) for y in YEAR.findall(result["info"].get("CreationDate", "")[:6])] or sorted(stamped)
    if not title or len(title) < 6 or title.lower().endswith((".doc", ".pdf", ".indd")):
        first = [l for l in head.splitlines() if 12 <= len(l.strip()) <= 140]
        title = first[0].strip() if first else title
    return {"title": title[:200], "doc_number": number, "revision": revision, "year": max(years) if years else None}

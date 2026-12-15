"""Poppler backend: professional-grade PDF text, layout, images and page renders.

Uses a portable poppler-utils (``.cache/poppler`` or ``$VORTEX_POPPLER``), never a system
install. Each call runs in a subprocess with a timeout and memory/CPU limits because the
PDFs are untrusted. ``pdftotext -bbox-layout`` gives poppler's reading order (flows,
blocks, lines) plus word boxes; the word boxes feed the existing table/formula/caption
logic of ``extract.py``. The pure-Python reader remains the fallback.
"""

from __future__ import annotations

import html
import os
import re
import resource
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(os.environ.get("VORTEX_POPPLER", Path(__file__).resolve().parents[2] / ".cache" / "poppler"))
BIN = ROOT / "usr" / "bin"
LIB = ROOT / "usr" / "lib" / "x86_64-linux-gnu"
VERSION = None

PAGE = re.compile(r'<page width="([\d.]+)" height="([\d.]+)">(.*?)</page>', re.S)
BLOCK = re.compile(r"<block [^>]*>(.*?)</block>", re.S)
LINE = re.compile(r"<line [^>]*>(.*?)</line>", re.S)
WORD = re.compile(r'<word xMin="([\d.-]+)" yMin="([\d.-]+)" xMax="([\d.-]+)" yMax="([\d.-]+)">(.*?)</word>', re.S)


def available():
    return (BIN / "pdftotext").is_file()


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))


def run(tool, *args, timeout=600, binary=False):
    env = {"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": str(LIB), "LANG": "C.UTF-8"}
    done = subprocess.run([str(BIN / tool), *map(str, args)], capture_output=True, timeout=timeout, env=env,
                          preexec_fn=_limits, check=False)
    if done.returncode not in (0,):
        raise RuntimeError(f"{tool} exited {done.returncode}: {done.stderr[-300:].decode(errors='replace')}")
    return done.stdout if binary else done.stdout.decode("utf-8", errors="replace")


def version():
    global VERSION
    if VERSION is None:
        env = {"LD_LIBRARY_PATH": str(LIB)}
        out = subprocess.run([str(BIN / "pdftotext"), "-v"], capture_output=True, env=env, timeout=30)
        VERSION = (out.stderr + out.stdout).decode(errors="replace").splitlines()[0].strip()
    return VERSION


def info(path):
    out = {}
    for line in run("pdfinfo", "-enc", "UTF-8", path, timeout=120).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            out[key.strip()] = value.strip()
    return out


def images(path):
    """pdfimages -list → per-page list of (width, height, type) for embedded raster images."""
    pages = {}
    for line in run("pdfimages", "-list", path, timeout=300).splitlines()[2:]:
        cols = line.split()
        if len(cols) >= 6 and cols[0].isdigit():
            pages.setdefault(int(cols[0]), []).append((int(cols[3]), int(cols[4]), cols[2]))
    return pages


def bbox_pages(path, first=None, last=None):
    """Yield (page_no, width, height, blocks) where blocks = [[ [ (x0,y0,x1,y1,text), ... ] per line ]]."""
    args = ["-bbox-layout", "-enc", "UTF-8"]
    if first:
        args += ["-f", first]
    if last:
        args += ["-l", last]
    text = run("pdftotext", *args, path, "-", timeout=900)
    for number, m in enumerate(PAGE.finditer(text), start=first or 1):
        blocks = []
        for b in BLOCK.finditer(m.group(3)):
            lines = []
            for l in LINE.finditer(b.group(1)):
                words = [(float(x0), float(y0), float(x1), float(y1), html.unescape(w))
                         for x0, y0, x1, y1, w in WORD.findall(l.group(1))]
                if words:
                    lines.append(words)
            if lines:
                blocks.append(lines)
        yield number, float(m.group(1)), float(m.group(2)), blocks


def render_page(path, page, out_png, dpi=110):
    """Render one page to PNG (for schematic figures in the multimodal collection)."""
    with tempfile.TemporaryDirectory() as tmp:
        run("pdftoppm", "-f", page, "-l", page, "-r", dpi, "-png", "-singlefile", path, Path(tmp) / "p", timeout=300)
        Path(tmp, "p.png").replace(out_png)
    return out_png


# ---------------------------------------------------------------- OCR (portable Tesseract 4.1)

TESS_ROOT = Path(os.environ.get("VORTEX_TESSERACT", Path(__file__).resolve().parents[2] / ".cache" / "tesseract"))
TESS_BIN = TESS_ROOT / "usr" / "bin" / "tesseract"
TESSDATA = TESS_ROOT / "usr" / "share" / "tesseract-ocr" / "4.00" / "tessdata"
TESS_LIB = TESS_ROOT / "usr" / "lib" / "x86_64-linux-gnu"
OCR_DPI = 200


def ocr_available():
    return TESS_BIN.is_file() and (TESSDATA / "eng.traineddata").is_file() and available()


def ocr_version():
    env = {"LD_LIBRARY_PATH": f"{TESS_LIB}:{LIB}"}
    out = subprocess.run([str(TESS_BIN), "--version"], capture_output=True, env=env, timeout=30)
    return (out.stdout + out.stderr).decode(errors="replace").splitlines()[0].strip()


def ocr_page(path, page, lang="eng", dpi=OCR_DPI):
    """Render one page and OCR it. Returns (blocks, mean_confidence) with word boxes in PDF points,
    in the same shape as ``bbox_pages`` so tables, formulas and captions reuse the same logic."""
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "p.png"
        run("pdftoppm", "-f", page, "-l", page, "-r", dpi, "-gray", "-png", "-singlefile", path, Path(tmp) / "p",
            timeout=300)
        env = {"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": f"{TESS_LIB}:{LIB}", "TESSDATA_PREFIX": str(TESSDATA),
               "OMP_THREAD_LIMIT": "1", "LANG": "C.UTF-8"}
        done = subprocess.run([str(TESS_BIN), str(png), "-", "-l", lang, "--psm", "3", "tsv"], capture_output=True,
                              timeout=600, env=env, preexec_fn=_limits, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"tesseract exited {done.returncode}: {done.stderr[-300:].decode(errors='replace')}")
    scale = 72.0 / dpi
    blocks, confs, current = {}, [], None
    for row in done.stdout.decode("utf-8", errors="replace").splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) < 12 or cols[0] != "5" or not cols[11].strip():
            continue
        conf = float(cols[10])
        if conf < 0:
            continue
        x, y, w, h = (int(v) * scale for v in cols[6:10])
        key = (int(cols[2]), int(cols[3]), int(cols[4]))  # block, paragraph, line
        blocks.setdefault(key[:1], {}).setdefault(key, []).append((x, y, x + w, y + h, cols[11]))
        confs.append(conf)
    ordered = [[words for _, words in sorted(lines.items())] for _, lines in sorted(blocks.items())]
    return ordered, (sum(confs) / len(confs) if confs else 0.0)

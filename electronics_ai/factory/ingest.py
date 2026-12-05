"""Licensed source registry, bounded ingestion and structured extraction."""

import csv
import io
import json
import re
import shutil
import subprocess
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlsplit

from pydantic import Field, model_validator

from ..benchmark_data import StrictModel, file_sha, write_json

LIMIT = 8 * 1024 * 1024


class Permissions(StrictModel):
    training: Literal["allowed", "denied", "review"]
    redistribution: Literal["allowed", "with_attribution", "denied", "review"]
    rag: Literal["allowed", "denied", "review"]


class Source(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]+$")
    name: str
    author: str
    url: str | None
    kind: Literal["html", "markdown", "json", "jsonl", "csv", "pdf", "netlist",
                  "kicad", "python", "spice", "image", "internal"]
    version: str
    domain: str
    license: str | None
    status: Literal["approved", "quarantine", "rejected"]
    published: str | None
    sha256: str | None = Field(pattern=r"^[a-f0-9]{64}$")
    provenance: str
    extraction: str
    permissions: Permissions
    evidence: dict[str, str]

    @model_validator(mode="after")
    def check_license(self):
        if self.url and urlsplit(self.url).scheme != "https":
            raise ValueError("Remote sources require HTTPS")
        if self.status == "approved" and (not self.license or not self.evidence):
            raise ValueError("An approved source requires licensing evidence")
        return self

    def authorize(self, purpose):
        if self.status != "approved" or getattr(self.permissions, purpose) != "allowed":
            raise PermissionError(f"{self.id}: aquisição para {purpose} bloqueada")


def sources(path):
    rows = [Source.model_validate(row) for row in json.loads(path.read_text(encoding="utf-8"))]
    results = {row.id: row for row in rows}
    if not results or len(results) != len(rows):
        raise ValueError("Source registry is empty or contains duplicate IDs")
    return results


class SameHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old, new = urlsplit(req.full_url), urlsplit(newurl)
        if new.scheme != "https" or new.hostname != old.hostname or new.port != old.port:
            raise ValueError("Cross-origin redirect in licensed acquisition")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Blocks(HTMLParser):
    TEXT_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "caption", "tr", "figcaption"}
    IGNORED = {"script", "style", "nav", "noscript", "svg"}

    def __init__(self, base):
        super().__init__(convert_charrefs=True)
        self.base = base
        self.ignored = 0
        self.active = None
        self.buffer = []
        self.section = ""
        self.items = []

    def flush(self):
        text = " ".join("".join(self.buffer).split())
        if text:
            kind = self.active or "text"
            if kind.startswith("h") and kind[1:].isdigit():
                self.section = text
                kind = "heading"
            self.items.append({"kind": kind, "section": self.section, "text": text})
        self.active, self.buffer = None, []

    def handle_starttag(self, tag, attrs):
        if tag in self.IGNORED:
            self.ignored += 1
        if self.ignored:
            return
        attrs = dict(attrs)
        if tag in self.TEXT_TAGS and self.active != "tr":
            self.flush()
            self.active = tag
        if tag in {"td", "th"} and self.active == "tr":
            self.buffer.append(" ǀ ")
        if tag == "img" and attrs.get("src"):
            self.items.append({"kind": "figure_reference", "section": self.section,
                               "text": attrs.get("alt", ""), "url": urljoin(self.base, attrs["src"])})
        if tag == "a" and attrs.get("href"):
            self.items.append({"kind": "link", "section": self.section,
                               "text": "", "url": urljoin(self.base, attrs["href"])})

    def handle_endtag(self, tag):
        if tag in self.IGNORED and self.ignored:
            self.ignored -= 1
            return
        if not self.ignored and tag == self.active:
            self.flush()

    def handle_data(self, data):
        if not self.ignored:
            self.buffer.append(data)


def extract(path, kind, base=""):
    if kind == "image":
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
            return [{"kind": "image", "section": "", "text": "",
                     "width": image.width, "height": image.height, "format": image.format}], ["Pixels and metadata only; no OCR."]
    if kind == "pdf":
        executable = shutil.which("pdftotext")
        if executable is None:
            raise RuntimeError("PDF text extraction needs pdftotext in this environment.")
        result = subprocess.run([executable, "-layout", str(path.resolve()), "-"], capture_output=True,
                                timeout=30, check=True, encoding="utf-8")
        rows = [{"kind": "page", "section": str(i), "text": page.strip()}
                for i, page in enumerate(result.stdout.split("\f"), 1) if page.strip()]
        return rows, ["Layout text only. Figures, OCR and exact table geometry require review."]
    text = path.read_text(encoding="utf-8")
    if kind == "html":
        parser = Blocks(base)
        parser.feed(text)
        parser.close()
        parser.flush()
        return parser.items, ["Linked figures recorded as references; no linked media was fetched.",
                              "HTML whitespace and styling normalized. Formula layout requires review."]
    if kind == "json":
        return [{"kind": "record", "section": "", "data": json.loads(text)}], []
    if kind == "jsonl":
        return [{"kind": "record", "section": str(i), "data": json.loads(row)}
                for i, row in enumerate(text.splitlines(), 1)], []
    if kind == "csv":
        return [{"kind": "record", "section": str(i), "data": row}
                for i, row in enumerate(csv.DictReader(io.StringIO(text)), 2)], []
    if kind == "markdown":
        paragraphs = re.split(r"\n\s*\n", text)
        return [{"kind": "text", "section": str(i), "text": row}
                for i, row in enumerate(paragraphs, 1) if row.strip()], []
    if kind in {"netlist", "kicad", "python", "spice"}:
        return [{"kind": "artifact_source", "section": "", "text": text}], ["Raw structured source; no execution or simulation."]
    raise ValueError(f"Unsupported ingestion format: {kind}")


def acquire(source, destination, purpose, local=None):
    source.authorize(purpose)
    if local is None:
        if source.url is None:
            raise ValueError("This source requires a local artifact")
        opener = urllib.request.build_opener(SameHost())
        request = urllib.request.Request(source.url, headers={"User-Agent": "ElectronicsAI-Research/1"})
        with opener.open(request, timeout=30) as response:
            data = response.read(LIMIT + 1)
            acquired_url = response.geturl()
            headers = {k: response.headers.get(k) for k in ("ETag", "Last-Modified", "Content-Type")}
    else:
        with local.open("rb") as file:
            data = file.read(LIMIT + 1)
        acquired_url, headers = None, {}
    if len(data) > LIMIT or not data:
        raise ValueError("Acquisition is empty or exceeds the 8 MiB limit")
    destination.mkdir(parents=True, exist_ok=False)
    raw = destination / f"raw.{source.kind}"
    raw.write_bytes(data)
    digest = file_sha(raw)
    if source.sha256 and source.sha256 != digest:
        raise ValueError(f"Source SHA-256 mismatch for {source.id}")
    blocks, warnings = extract(raw, source.kind, source.url or "")
    evidence = "\n".join(block.get("text", "") for block in blocks)
    for marker in ("marker", "version_marker"):
        if source.evidence.get(marker) and source.evidence[marker].casefold() not in evidence.casefold():
            raise ValueError(f"Source no longer matches reviewed evidence: {marker}")
    write_json(destination / "document.json", {
        "source_id": source.id, "source_sha256": digest, "version": source.version, "license": source.license,
        "source_url": source.url, "acquired_url": acquired_url, "headers": headers, "purpose": purpose,
        "blocks": blocks, "warnings": warnings,
    })
    return digest

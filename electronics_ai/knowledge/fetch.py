"""Polite HTTP acquisition: robots.txt, per-host rate limits, conditional requests, size caps.

The client identifies itself with a generic research User-Agent (no personal data),
honours robots.txt (a 401/403 on robots.txt means "disallow all", 404 means "allow"),
Crawl-delay and Retry-After, and never follows a redirect to a host that robots.txt
disallows. Bodies are streamed with a hard byte cap.
"""

from __future__ import annotations

import gzip
import threading
import time
import urllib.robotparser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

USER_AGENT = "VORTEX-Knowledge/0.1 (local research crawler; respects robots.txt)"
ALLOWED_TYPES = ("application/pdf", "text/html", "application/xhtml+xml", "application/xml", "text/xml",
                 "application/json", "application/x-gzip", "application/gzip", "application/octet-stream")

LOCAL_TYPES = {".pdf": "application/pdf", ".html": "text/html", ".htm": "text/html", ".rst": "text/x-rst",
               ".md": "text/markdown", ".txt": "text/plain", ".adoc": "text/plain",
               ".kicad_sym": "application/x-kicad-symbol"}


class Disallowed(Exception):
    pass


class HostState:
    def __init__(self):
        self.lock = threading.Lock()
        self.next_at = 0.0
        self.robots = None
        self.delay = None


class Client:
    def __init__(self, min_interval=2.0, timeout=60, max_bytes=200 << 20, sleep=time.sleep, session=None):
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
        self.min_interval, self.timeout, self.max_bytes = min_interval, timeout, max_bytes
        self.hosts, self.guard, self.sleep = {}, threading.Lock(), sleep
        self.overrides = {}
        self.rfc9309_hosts = set()  # hosts whose 401/403 on robots.txt is read as "unavailable" (RFC 9309 §2.3.1.3)
        self.workdir = Path(".")
        self.local_roots = []  # folders whose files may be read through file:// URLs (git checkouts, manual inbox)

    def host(self, url):
        key = urlsplit(url).netloc.lower()
        with self.guard:
            return self.hosts.setdefault(key, HostState())

    def set_interval(self, netloc, seconds):
        self.overrides[netloc.lower()] = max(seconds, self.overrides.get(netloc.lower(), 0))

    def robots(self, url):
        state = self.host(url)
        if state.robots is None:
            parts = urlsplit(url)
            robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
            parser = urllib.robotparser.RobotFileParser(robots_url)
            try:
                self._wait(url, robots=True)
                response = self.session.get(robots_url, timeout=self.timeout)
                if response.status_code in (401, 403):
                    if parts.netloc.lower() in self.rfc9309_hosts:
                        parser.allow_all = True
                    else:
                        parser.disallow_all = True
                elif response.status_code >= 400:
                    parser.allow_all = True
                else:
                    parser.parse(response.text.splitlines())
            except requests.RequestException:
                parser.disallow_all = True  # cannot verify permission: do not crawl
            state.robots = parser
            delay = parser.crawl_delay(USER_AGENT) or parser.crawl_delay("*")
            state.delay = float(delay) if delay else None
        return state.robots

    def local(self, url, limit):
        path = Path(url[len("file://"):]).resolve()
        if not any(path.is_relative_to(Path(root).resolve()) for root in self.local_roots):
            raise Disallowed(url)
        if not path.is_file():
            return {"status": 404, "url": url, "headers": {}, "body": b"", "not_modified": False}
        if path.stat().st_size > limit:
            return {"status": 413, "url": url, "headers": {}, "body": b"", "not_modified": False, "error": "too large"}
        ctype = LOCAL_TYPES.get(path.suffix.lower(), "application/octet-stream")
        return {"status": 200, "url": url, "headers": {"Content-Type": ctype}, "body": path.read_bytes(),
                "not_modified": False}

    def allowed(self, url):
        return self.robots(url).can_fetch(USER_AGENT, url)

    def interval(self, url):
        state = self.host(url)
        return max(self.min_interval, state.delay or 0.0, self.overrides.get(urlsplit(url).netloc.lower(), 0.0))

    def _wait(self, url, robots=False):
        state = self.host(url)
        with state.lock:
            now = time.monotonic()
            if state.next_at > now:
                self.sleep(state.next_at - now)
            state.next_at = time.monotonic() + (self.min_interval if robots else self.interval(url))

    def get(self, url, etag=None, last_modified=None, accept=ALLOWED_TYPES, max_bytes=None, retries=3):
        """Returns dict(status, url, headers, body, not_modified). Raises Disallowed."""
        limit = max_bytes or self.max_bytes
        if url.startswith("file://"):
            return self.local(url, limit)
        current = url
        for attempt in range(retries + 1):
            for _ in range(6):  # manual redirects so every hop is checked against robots.txt
                if not self.allowed(current):
                    raise Disallowed(current)
                self._wait(current)
                headers = {}
                if etag:
                    headers["If-None-Match"] = etag
                if last_modified:
                    headers["If-Modified-Since"] = last_modified
                response = self.session.get(current, headers=headers, timeout=self.timeout, stream=True,
                                            allow_redirects=False)
                if response.status_code in (301, 302, 303, 307, 308) and response.headers.get("Location"):
                    current = urljoin(current, response.headers["Location"])
                    response.close()
                    continue
                break
            else:
                raise requests.TooManyRedirects(url)
            if response.status_code == 304:
                return {"status": 304, "url": current, "headers": dict(response.headers), "body": b"", "not_modified": True}
            if response.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = response.headers.get("Retry-After")
                response.close()
                self.sleep(min(600.0, float(wait) if wait and wait.isdigit() else 10.0 * 2 ** attempt))
                continue
            ctype = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if response.status_code >= 400:
                response.close()
                return {"status": response.status_code, "url": current, "headers": dict(response.headers), "body": b"",
                        "not_modified": False}
            if accept and ctype and not ctype.startswith(accept):
                response.close()
                return {"status": 415, "url": current, "headers": dict(response.headers), "body": b"",
                        "not_modified": False, "error": f"content-type {ctype}"}
            declared = int(response.headers.get("Content-Length") or 0)
            if declared > limit:
                response.close()
                return {"status": 413, "url": current, "headers": dict(response.headers), "body": b"",
                        "not_modified": False, "error": f"too large ({declared} bytes)"}
            chunks, size = [], 0
            for chunk in response.iter_content(1 << 16):
                size += len(chunk)
                if size > limit:
                    response.close()
                    return {"status": 413, "url": current, "headers": dict(response.headers), "body": b"",
                            "not_modified": False, "error": "too large"}
                chunks.append(chunk)
            body = b"".join(chunks)
            if current.endswith(".gz") and body[:2] == b"\x1f\x8b":
                body = gzip.decompress(body)
            return {"status": response.status_code, "url": current, "headers": dict(response.headers), "body": body,
                    "not_modified": False}
        return {"status": 599, "url": current, "headers": {}, "body": b"", "not_modified": False, "error": "retries"}

    def post_json(self, url, payload, retries=6):
        """JSON POST to a metadata API (batch lookups), with the same robots, interval and back-off rules as get()."""
        for attempt in range(retries + 1):
            if not self.allowed(url):
                raise Disallowed(url)
            self._wait(url)
            response = self.session.post(url, json=payload, timeout=self.timeout)
            if response.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = response.headers.get("Retry-After")
                self.sleep(min(600.0, float(wait) if wait and wait.isdigit() else 10.0 * 2 ** min(attempt, 4)))
                continue
            return {"status": response.status_code, "url": url, "headers": dict(response.headers),
                    "body": response.content}
        return {"status": 599, "url": url, "headers": {}, "body": b"", "error": "retries"}

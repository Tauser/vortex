"""Discovery adapters: turn a catalog entry into candidate document URLs.

Adapters only read public index material (seed lists, sitemaps, link pages, publisher
APIs) through the polite client. Each candidate carries the adapter's metadata, e.g. the
publisher-declared license of an OpenStax book.
"""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

from .fetch import Disallowed



class _Links(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links, self._a, self._text = [], None, ""

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._a, self._text = dict(attrs).get("href"), ""

    def handle_data(self, data):
        if self._a is not None:
            self._text += data

    def handle_endtag(self, tag):
        if tag == "a" and self._a:
            self.links.append((self._a, " ".join(self._text.split())[:200]))
            self._a = None


def links(html, base):
    parser = _Links()
    try:
        parser.feed(html)
    except (AssertionError, ValueError):
        pass
    return [(urljoin(base, href.split("#")[0]), text) for href, text in parser.links if href and not href.startswith(("mailto:", "javascript:"))]


def matches(url, adapter):
    include = adapter.get("include")
    exclude = adapter.get("exclude")
    return (not include or re.search(include, url)) and not (exclude and re.search(exclude, url))


def seeds(source, client, log):
    for item in source["adapter"].get("seeds", []):
        entry = item if isinstance(item, dict) else {"url": item}
        yield {"url": entry["url"], "hint": entry.get("kind"), "meta": {k: v for k, v in entry.items() if k != "url"}}


def finalize(url, extra, source, client, log):
    """Resolve a landing page to its document (optional) and attach landing title and license evidence."""
    adapter = source["adapter"]
    meta = dict(extra)
    target, landing = (url, None)
    if adapter.get("resolve"):
        target, landing = resolve(url, adapter["resolve"], client)
        if not target:
            log({"event": "discover-unresolved", "source": source["id"], "url": url})
            return None
        meta["landing"] = url
        title = re.search(r"(?is)<title[^>]*>(.*?)</title>", landing or "")
        if title:
            meta["landing_title"] = " ".join(title.group(1).split())[:200]
        if adapter.get("landing_license"):
            hit = re.search(adapter["landing_license"], landing or "")
            if hit:  # the license statement lives on the publisher's landing page, not inside the file
                meta["license_evidence"] = {"url": url, "match": landing[max(0, hit.start() - 80):hit.end() + 80]}
    return {"url": target, "hint": adapter.get("kind"), "meta": meta}


def sitemap(source, client, log):
    adapter = source["adapter"]
    queue, seen, found, pool = list(adapter["sitemaps"]), set(), 0, []
    limit = adapter.get("max_candidates", 500)
    while queue and (adapter.get("sample") or len(pool) < limit):
        url = queue.pop(0)
        if url in seen or len(seen) > adapter.get("max_sitemaps", 40):
            continue
        seen.add(url)
        try:
            response = client.get(url, max_bytes=60 << 20)
        except Disallowed:
            log({"event": "discover-disallowed", "source": source["id"], "url": url})
            continue
        if response["status"] != 200:
            log({"event": "discover-error", "source": source["id"], "url": url, "status": response["status"]})
            continue
        try:
            root = ET.fromstring(response["body"])
        except ET.ParseError:
            continue
        tag = lambda n: n.tag.rsplit("}", 1)[-1]  # some publishers (TI) omit the sitemap namespace
        loc_of = lambda n: next((c.text for c in n if tag(c) == "loc"), None)
        for node in (n for n in root.iter() if tag(n) == "sitemap"):
            loc = loc_of(node)
            if loc and re.search(adapter.get("follow", "."), loc):
                queue.append(loc.strip())
        for node in (n for n in root.iter() if tag(n) == "url"):
            loc = (loc_of(node) or "").strip()
            if loc and matches(loc, adapter):
                pool.append((loc, next((c.text for c in node if tag(c) == "lastmod"), None)))
                if not adapter.get("sample") and len(pool) >= limit:
                    break
    if adapter.get("sample") == "hash":  # deterministic, unbiased subset instead of the first N alphabetically
        pool.sort(key=lambda item: hashlib.sha256(f"{source['id']}:{item[0]}".encode()).hexdigest())
    for loc, lastmod in pool:
        if found >= limit:
            break
        item = finalize(loc, {"lastmod": lastmod}, source, client, log)
        if item:
            found += 1
            yield item


def link_pages(source, client, log):
    adapter = source["adapter"]
    seen, found = set(), 0
    for index in adapter["pages"]:
        try:
            response = client.get(index, max_bytes=20 << 20)
        except Disallowed:
            log({"event": "discover-disallowed", "source": source["id"], "url": index})
            continue
        if response["status"] != 200:
            log({"event": "discover-error", "source": source["id"], "url": index, "status": response["status"]})
            continue
        html = response["body"].decode("utf-8", errors="replace")
        for url, text in links(html, response["url"]):
            if url in seen or not matches(url, adapter):
                continue
            if adapter.get("same_host", True) and urlsplit(url).netloc != urlsplit(index).netloc:
                continue
            seen.add(url)
            item = finalize(url, {"anchor": text, "index": index}, source, client, log)
            if not item:
                continue
            found += 1
            yield item
            if found >= adapter.get("max_candidates", 200):
                return


def resolve(url, pattern, client):
    """Follow one landing page to the first link matching ``pattern`` (e.g. the PDF of a resource page)."""
    try:
        response = client.get(url, max_bytes=10 << 20)
    except Disallowed:
        return None, None
    if response["status"] != 200:
        return None, None
    html = response["body"].decode("utf-8", errors="replace")
    for target, _ in links(html, response["url"]):
        if re.search(pattern, target):
            return target, html
    return None, html


def openstax(source, client, log):
    adapter = source["adapter"]
    response = client.get(adapter["api"], max_bytes=20 << 20)
    if response["status"] != 200:
        log({"event": "discover-error", "source": source["id"], "url": adapter["api"], "status": response["status"]})
        return
    wanted = re.compile(adapter.get("titles", "."), re.I)
    for book in json.loads(response["body"]).get("items", []):
        title = book.get("title", "")
        pdf_url = book.get("high_resolution_pdf_url") or book.get("low_resolution_pdf_url")
        if not pdf_url or not wanted.search(title) or book.get("book_state") not in (None, "live"):
            continue
        yield {"url": pdf_url, "hint": "book", "meta": {"title": title, "license_name": book.get("license_name"),
                                                         "license_url": book.get("license_url"),
                                                         "license_version": book.get("license_version")}}


ADAPTERS = {"seeds": seeds, "sitemap": sitemap, "links": link_pages, "openstax": openstax}


def openstax_license(meta):
    name = (meta.get("license_name") or "").lower()
    url = (meta.get("license_url") or "").lower()
    if "attribution" in name and "noncommercial" not in name and "sharealike" not in name and "/by/4.0" in url:
        return "CC-BY-4.0"
    if "by-nc-sa/4.0" in url:
        return "CC-BY-NC-SA-4.0"
    return None


def discover(source, client, log):
    adapter = ADAPTERS.get(source["adapter"]["type"])
    if adapter is None:
        return
    yield from adapter(source, client, log)

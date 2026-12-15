"""Discovery adapters: turn a catalog entry into candidate document URLs.

Adapters only read public index material (seed lists, sitemaps, link pages, publisher
APIs) through the polite client. Each candidate carries the adapter's metadata, e.g. the
publisher-declared license of an OpenStax book.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from difflib import SequenceMatcher
from pathlib import Path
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
        if adapter.get("title_include") and not re.search(adapter["title_include"], meta.get("landing_title", "")):
            log({"event": "discover-off-topic", "source": source["id"], "url": url, "title": meta.get("landing_title")})
            return None
        if adapter.get("rewrite"):  # e.g. an OMP viewer URL → its download URL
            target = re.sub(adapter["rewrite"][0], adapter["rewrite"][1], target)
        if adapter.get("license_from_landing"):  # per-document license declared by the publisher on its own page
            cc = re.search(r"creativecommons\.org/licenses/(by(?:-nc)?(?:-sa|-nd)?)/(\d\.\d)", landing or "")
            if cc:
                meta.update(license=f"cc-{cc.group(1)}", license_version=cc.group(2), metadata_authoritative=True,
                            license_source="publisher-landing-page")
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


def git_checkout(repo, ref, paths, folder):
    """Shallow, sparse clone of the documentation folders of a public repository (the publisher's own channel)."""
    import subprocess
    env = {"PATH": "/usr/bin:/bin", "GIT_TERMINAL_PROMPT": "0", "HOME": str(folder.parent)}
    git = lambda *args, cwd=None: subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True,
                                                 timeout=1800, check=True).stdout.strip()
    if not (folder / ".git").is_dir():
        folder.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "--depth", "1", "--filter=blob:none", "--sparse", *(["--branch", ref] if ref else []), repo, str(folder))
    git("sparse-checkout", "set", "--no-cone", *paths, cwd=folder)
    return git("rev-parse", "HEAD", cwd=folder)


def git_repo(source, client, log):
    adapter = source["adapter"]
    found = 0
    for repo in adapter["repos"]:
        name = repo["url"].rstrip("/").removesuffix(".git").rsplit("/", 2)
        folder = Path(client.workdir) / "git" / source["id"] / f"{name[-2]}__{name[-1]}"
        try:
            commit = git_checkout(repo["url"], repo.get("ref"), repo["paths"], folder)
        except Exception as error:  # noqa: BLE001 - recorded, discovery continues with other repositories
            log({"event": "discover-error", "source": source["id"], "url": repo["url"], "error": str(error)[:300]})
            continue
        web = repo.get("web", repo["url"].removesuffix(".git") + "/blob/" + commit + "/")
        files = sorted(f for f in folder.rglob("*") if f.is_file() and ".git" not in f.parts)
        for path in files:
            rel = path.relative_to(folder).as_posix()
            if not re.search(adapter.get("include", "."), rel) or (adapter.get("exclude") and re.search(adapter["exclude"], rel)):
                continue
            if path.stat().st_size < adapter.get("min_bytes", 600):
                continue
            yield {"url": f"file://{path}", "hint": repo.get("kind", adapter.get("kind")),
                   "meta": {"repo": repo["url"], "commit": commit, "path": rel, "web_url": web + rel,
                            "repo_license": repo.get("license")}}
            found += 1
            if found >= adapter.get("max_candidates", 5000):
                return


def inbox(source, client, log):
    """Files the owner downloaded through an authorized manual channel (e.g. vendor sites that forbid robots)."""
    folder = Path(client.workdir) / "inbox" / source["id"]
    folder.mkdir(parents=True, exist_ok=True)
    sidecar = folder / "_meta.json"  # optional per-file metadata (license, DOI, OpenAlex id) keyed by file name
    extra = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
    channel = source["adapter"].get("acquired_by", "manual")
    for path in sorted(f for f in folder.rglob("*") if f.is_file() and f != sidecar):
        yield {"url": f"file://{path.resolve()}", "hint": source["adapter"].get("kind"),
               "meta": {**extra.get(path.name, {}), "channel": channel, "file": path.name}}


def _host_ok(url, adapter):
    host = urlsplit(url or "").netloc.lower()
    return host if host in adapter.get("fetch_hosts", {}) else None


def openalex(source, client, log):
    """Scholarly works from the OpenAlex API (CC0 metadata). Each work becomes a catalogued reference; it is a fetch
    candidate only when an open-access location with an accepted license is served by a host whose terms were
    reviewed (``fetch_hosts``). Everything else stays a reference: no request is made to unreviewed hosts."""
    adapter = source["adapter"]
    licenses, per_topic = set(adapter.get("licenses", ["cc-by"])), adapter.get("per_topic", 300)
    select = "id,doi,title,publication_year,type,language,primary_topic,locations,best_oa_location,cited_by_count"
    # numbered pages: without an API key OpenAlex answers 401 to cursor pagination beyond the first page
    # "base": false skips the general pass (already catalogued by another source) and keeps only the filtered passes
    passes = ([("", per_topic)] if adapter.get("base", True) else []) + [(f",{extra['filter']}", extra.get("per_topic", per_topic)) for extra in adapter.get("passes", [])]
    for topic in adapter["topics"]:
      for extra, cap in passes:
        number, seen = 0, 0
        while seen < cap:
            number += 1
            url = (f"{adapter['api']}?filter=primary_topic.id:{topic},{adapter.get('filter', 'is_oa:true')}{extra}"
                   f"&sort={adapter.get('sort', 'cited_by_count:desc')}&per-page=200&select={select}&page={number}")
            page = None
            for _ in range(3):  # a connection cut mid-body arrives as truncated JSON: ask for the page again
                response = client.get(url, max_bytes=50 << 20)
                if response["status"] != 200:
                    break
                try:
                    page = json.loads(response["body"])
                    break
                except ValueError:
                    log({"event": "discover-truncated", "source": source["id"], "url": url, "bytes": len(response["body"])})
            if page is None:
                log({"event": "discover-error", "source": source["id"], "url": url, "status": response["status"]})
                break
            if not page["results"]:
                break
            for work in page["results"]:
                if seen >= cap:
                    break
                seen += 1
                meta = {"openalex": work["id"], "doi": work.get("doi"), "title": (work.get("title") or "")[:300],
                        "year": work.get("publication_year"), "type": work.get("type"), "topic": topic,
                        "topic_name": (work.get("primary_topic") or {}).get("display_name"),
                        "cited_by": work.get("cited_by_count")}
                chosen = None
                for loc in work.get("locations") or []:
                    host = _host_ok(loc.get("pdf_url"), adapter)
                    if loc.get("is_oa") and loc.get("pdf_url") and loc.get("license") in licenses and host:
                        chosen = (loc, host)
                        break
                if chosen:
                    loc, host = chosen
                    yield {"url": loc["pdf_url"], "hint": adapter.get("kind", "article"),
                           "meta": {**meta, "license": loc["license"], "license_source": "openalex-location",
                                    "host": host, "landing": loc.get("landing_page_url"),
                                    "metadata_authoritative": adapter["fetch_hosts"][host].get("metadata_authoritative", False)}}
                else:
                    best = work.get("best_oa_location") or {}
                    yield {"url": work.get("doi") or work["id"], "hint": adapter.get("kind", "article"), "status": "reference",
                           "meta": {**meta, "license": best.get("license"), "oa_url": best.get("pdf_url") or best.get("landing_page_url"),
                                    "not_fetched": "no open location on a reviewed host with an accepted license"}}


def doaj(source, client, log):
    """DOAJ article search (CC0 metadata, 2 requests/s). Same fetch rule as OpenAlex: reviewed hosts only."""
    adapter = source["adapter"]
    licenses = {l.lower() for l in adapter.get("licenses", ["CC BY"])}
    for query in adapter["queries"]:
        for page in range(1, adapter.get("pages", 3) + 1):
            from urllib.parse import quote
            url = f"{adapter['api']}/{quote(query)}?page={page}&pageSize=100"
            response = client.get(url, max_bytes=20 << 20)
            if response["status"] != 200:
                log({"event": "discover-error", "source": source["id"], "url": url, "status": response["status"]})
                break
            results = json.loads(response["body"]).get("results", [])
            if not results:
                break
            for article in results:
                bib = article.get("bibjson", {})
                doi = next((i.get("id") for i in bib.get("identifier", []) if i.get("type", "").lower() == "doi"), None)
                lic = next((l.get("type") for l in bib.get("license", []) if l.get("type")), None) or \
                    next((l.get("type") for l in bib.get("journal", {}).get("license", []) if l.get("type")), None)
                links_ = [l.get("url") for l in bib.get("link", []) if l.get("type") == "fulltext" and l.get("url")]
                meta = {"doaj": article.get("id"), "doi": doi, "title": (bib.get("title") or "")[:300],
                        "year": bib.get("year"), "journal": bib.get("journal", {}).get("title"), "license": lic,
                        "query": query}
                target = next((u for u in links_ if _host_ok(u, adapter) and u.lower().endswith(".pdf")), None)
                if target and (lic or "").lower() in licenses:
                    host = _host_ok(target, adapter)
                    yield {"url": target, "hint": "article", "meta": {**meta, "license_source": "doaj", "host": host,
                                                                      "metadata_authoritative": False}}
                else:
                    yield {"url": f"https://doi.org/{doi}" if doi else (links_[0] if links_ else f"doaj:{article.get('id')}"),
                           "hint": "article", "status": "reference", "meta": {**meta, "oa_url": links_[0] if links_ else None,
                                                                              "not_fetched": "host not reviewed or license not accepted"}}


def arxiv_license(url):
    """Policy label for the license URL recorded by arXiv OAI-PMH. No URL means arXiv's default non-exclusive licence."""
    url = (url or "").lower()
    if "publicdomain/zero" in url:
        return "cc0"
    match = re.search(r"creativecommons\.org/licenses/([a-z-]+)/", url)
    return f"cc-{match.group(1)}" if match else "arxiv-nonexclusive"


def _norm_title(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


def arxiv_match(source, client, log):
    """Authorized second copy of works catalogued only as references because their publisher blocks robots.
    DOIs go in batches to the Semantic Scholar API, which returns the arXiv id when one exists. arXiv OAI-PMH gives
    the per-paper license and title (checked against the reference), and the PDF comes from arxiv.org/pdf, whose
    robots.txt allows it (export.arxiv.org disallows everything and is never used)."""
    adapter = source["adapter"]
    hosts, suffixes = set(adapter.get("hosts", [])), tuple(adapter.get("host_suffixes", []))
    db = sqlite3.connect(f"file:{Path(client.workdir) / 'knowledge.sqlite3'}?mode=ro", uri=True)
    try:
        works = []
        for (meta,) in db.execute("SELECT meta FROM urls WHERE status='reference'").fetchall():
            meta = json.loads(meta or "{}")
            host = urlsplit(meta.get("oa_url") or "").netloc
            if meta.get("doi") and (host in hosts or (suffixes and host.endswith(suffixes))):
                works.append(meta)
    finally:
        db.close()
    batch, minimum = adapter.get("batch", 500), adapter.get("min_title_similarity", 0.85)
    for start in range(0, len(works), batch):
        chunk = works[start:start + batch]
        ids = ["DOI:" + work["doi"].split("doi.org/")[-1] for work in chunk]
        response = client.post_json(f"{adapter['lookup']}?fields=externalIds,title", {"ids": ids})
        if response["status"] != 200:
            log({"event": "discover-error", "source": source["id"], "url": adapter["lookup"], "status": response["status"]})
            continue
        for work, found in zip(chunk, json.loads(response["body"])):
            arxiv_id = ((found or {}).get("externalIds") or {}).get("ArXiv")
            if not arxiv_id:
                continue
            record = client.get(f"{adapter['oai']}?verb=GetRecord&identifier=oai:arXiv.org:{arxiv_id}&metadataPrefix=arXiv")
            if record["status"] != 200:
                log({"event": "discover-error", "source": source["id"], "url": arxiv_id, "status": record["status"]})
                continue
            xml = record["body"].decode("utf-8", "replace")
            title = re.search(r"<title>(.*?)</title>", xml, re.S)
            similarity = SequenceMatcher(None, _norm_title(title.group(1) if title else ""),
                                         _norm_title(work.get("title"))).ratio()
            if similarity < minimum:
                log({"event": "arxiv-title-mismatch", "source": source["id"], "arxiv": arxiv_id, "similarity": round(similarity, 3)})
                continue
            license_url = re.search(r"<license>(.*?)</license>", xml)
            meta = {key: value for key, value in work.items() if key not in ("oa_url", "not_fetched")}
            yield {"url": f"https://arxiv.org/pdf/{arxiv_id}", "hint": adapter.get("kind", "article"),
                   "meta": {**meta, "arxiv": arxiv_id, "license": arxiv_license(license_url.group(1) if license_url else None),
                            "license_url": license_url.group(1) if license_url else None, "license_source": "arxiv-oai",
                            "host": "arxiv.org", "metadata_authoritative": True, "published_copy": work.get("oa_url"),
                            "title_similarity": round(similarity, 3)}}


ADAPTERS = {"seeds": seeds, "sitemap": sitemap, "links": link_pages, "openstax": openstax, "git": git_repo,
            "inbox": inbox, "openalex": openalex, "doaj": doaj,
            "arxiv_match": arxiv_match}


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

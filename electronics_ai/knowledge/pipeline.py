"""VORTEX Knowledge Pipeline · resumable acquisition of real technical documents.

    .venv/bin/python -m electronics_ai.knowledge.pipeline runs/knowledge-pilot run --limit 100 --workers 6

Stages (each idempotent, checkpointed in ``knowledge.sqlite3``):

    discover → select → fetch → extract → dedup → route → export → report

``--limit`` is the cumulative number of selected documents, so a pilot of 100 is extended
to 1,000 or 10,000 by re-running with a larger limit in the same directory. Only CPU is
used; CUDA is hidden at import time. Raw documents and extractions stay in the run folder
(ignored by Git) and nothing is published.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import fcntl
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from urllib.parse import urlsplit

from . import analyze, catalog, poppler
from .store import Store

PIPELINE_VERSION = "vortex-knowledge-pipeline-1"
COLLECTIONS = ("rag", "cpt", "sft", "multimodal", "quarantine")
CHUNK_CHARS = 1600
RENDERS_PER_DOC = 8


# ---------------------------------------------------------------- discover / select

def stage_discover(store, sources, client, refresh=False):
    for source in sources:
        key = f"discovered:{source['id']}"
        if store.meta(key) and not refresh:
            continue
        count = 0
        try:
            from .discover import discover
            for item in discover(source, client, store.log):
                with store.db:
                    cur = store.db.execute(
                        "INSERT INTO urls(url,source,hint,meta,discovered,status) VALUES (?,?,?,?,?,?) ON CONFLICT(url) DO "
                        "UPDATE SET hint=excluded.hint, meta=excluded.meta WHERE urls.source=excluded.source",
                        (item["url"], source["id"], item.get("hint"), json.dumps(item.get("meta") or {}), time.time(),
                         item.get("status", "pending")))
                count += cur.rowcount
        except Exception as error:  # discovery of one source must not stop the run
            store.log({"event": "discover-failed", "source": source["id"], "error": f"{type(error).__name__}: {error}"[:300]})
            print(f"discover {source['id']}: failed ({type(error).__name__})", flush=True)
            continue
        store.meta(key, {"at": time.time(), "new": count})
        store.log({"event": "discovered", "source": source["id"], "new": count})
        print(f"discover {source['id']}: {count} new candidates", flush=True)
    # a scholarly work catalogued as a bare reference that has since gained an authorized PDF (new reviewed host,
    # another source) is counted once: the reference row is dropped, the candidate keeps the full metadata
    with store.db:
        dropped = store.db.execute(
            "DELETE FROM urls WHERE status='reference' AND json_extract(meta,'$.openalex') IN "
            "(SELECT json_extract(meta,'$.openalex') FROM urls WHERE status!='reference' "
            "AND json_extract(meta,'$.openalex') IS NOT NULL)").rowcount
    if dropped:
        store.log({"event": "references-promoted", "count": dropped})
        print(f"discover: {dropped} references now have an authorized PDF", flush=True)


def stage_select(store, sources, limit, per_source=None, max_share=0.3):
    """Diversified, cumulative selection: round-robin over sources, then over kinds inside a source."""
    already = store.db.execute("SELECT COUNT(*) FROM urls WHERE selected=1").fetchone()[0]
    want = max(0, limit - already)
    if not want:
        return 0
    pools = {}
    for source in sources:
        rows = store.db.execute("SELECT url,hint FROM urls WHERE source=? AND selected=0 AND status='pending' ORDER BY discovered,url",
                                (source["id"],)).fetchall()
        by_kind = defaultdict(list)
        for url, hint in rows:
            by_kind[hint or ""].append(url)
        order = []
        while any(by_kind.values()):
            for kind in sorted(by_kind):
                if by_kind[kind]:
                    order.append(by_kind[kind].pop(0))
        taken = store.db.execute("SELECT COUNT(*) FROM urls WHERE source=? AND selected=1", (source["id"],)).fetchone()[0]
        cap = (per_source or {}).get(source["id"], source.get("pilot_quota"))
        if cap is not None:
            scale = max(1.0, limit / 100.0)
            order = order[:max(0, int(cap * scale) - taken)]
        pools[source["id"]] = order
    chosen = []
    while len(chosen) < want and any(pools.values()):
        for sid in sorted(pools):
            if pools[sid] and len(chosen) < want:
                chosen.append(pools[sid].pop(0))
    # fill: quotas are shares, not hard caps; leftovers go round-robin, no source above max_share of the target
    counts = Counter(sid for sid, in store.db.execute("SELECT source FROM urls WHERE selected=1"))
    picked = set(chosen)
    for url in chosen:
        counts[store.db.execute("SELECT source FROM urls WHERE url=?", (url,)).fetchone()[0]] += 1
    rest = {s["id"]: [u for (u,) in store.db.execute("SELECT url FROM urls WHERE source=? AND selected=0 AND status='pending' "
                                                     "ORDER BY discovered,url", (s["id"],)) if u not in picked] for s in sources}
    cap = max(1, int(max_share * limit))
    while len(chosen) < want and any(rest[s] and counts[s] < cap for s in rest):
        for sid in sorted(rest):
            if rest[sid] and counts[sid] < cap and len(chosen) < want:
                chosen.append(rest[sid].pop(0))
                counts[sid] += 1
    with store.db:
        store.db.executemany("UPDATE urls SET selected=1 WHERE url=?", [(u,) for u in chosen])
    store.log({"event": "selected", "count": len(chosen), "target": limit})
    print(f"select: +{len(chosen)} (target {limit})", flush=True)
    return len(chosen)


# ---------------------------------------------------------------- fetch

def stage_fetch(store, sources, client, max_attempts=3):
    by_id = {s["id"]: s for s in sources}
    rows = store.db.execute("SELECT url,source,etag,last_modified FROM urls WHERE selected=1 AND "
                            "(status='pending' OR (status='error' AND attempts<?) "
                            # too large (413) is retried: the size cap is catalog configuration and may have been raised
                            "OR (status='rejected' AND http_status=413 AND attempts<?)) ORDER BY rowid",
                            (max_attempts, max_attempts)).fetchall()
    for source in sources:
        interval = source.get("rate", {}).get("min_interval_s")
        if interval:
            for url, sid, _, _ in rows:
                if sid == source["id"]:
                    client.set_interval(urlsplit(url).netloc, float(interval))
    groups = defaultdict(list)
    for row in rows:
        groups[urlsplit(row[0]).netloc].append(row)
    lock = threading.Lock()
    done = Counter()

    def host_worker(items):
        from .fetch import Disallowed
        for url, sid, etag, modified in items:
            source = by_id.get(sid)
            if source is None:
                continue
            limit = int(source.get("max_mb", 120)) << 20
            try:
                response = client.get(url, etag=etag, last_modified=modified, max_bytes=limit)
                error = response.get("error")
            except Disallowed as blocked:
                with lock, store.db:
                    store.db.execute("UPDATE urls SET status='disallowed',error=?,attempts=attempts+1 WHERE url=?",
                                     (f"robots.txt disallows {blocked}", url))
                    store.log({"event": "robots-disallowed", "url": url})
                    done["disallowed"] += 1
                continue
            except Exception as failure:  # network errors are retried on the next run
                with lock, store.db:
                    store.db.execute("UPDATE urls SET status='error',error=?,attempts=attempts+1 WHERE url=?",
                                     (f"{type(failure).__name__}: {failure}"[:300], url))
                    done["error"] += 1
                continue
            headers = {k.lower(): v for k, v in response["headers"].items()}
            ctype = headers.get("content-type", "").split(";")[0].strip().lower()
            with lock:
                if response["not_modified"]:
                    with store.db:
                        store.db.execute("UPDATE urls SET status='unchanged',fetched=?,attempts=attempts+1 WHERE url=?",
                                         (time.time(), url))
                    done["unchanged"] += 1
                    continue
                if response["status"] != 200 or not response["body"]:
                    status = "error" if response["status"] >= 500 or response["status"] == 599 else "rejected"
                    with store.db:
                        store.db.execute("UPDATE urls SET status=?,http_status=?,final_url=?,error=?,attempts=attempts+1 "
                                         "WHERE url=?", (status, response["status"], response["url"],
                                                         error or f"HTTP {response['status']}", url))
                    done[status] += 1
                    continue
                body = response["body"]
                if body[:5] == b"%PDF-":
                    ctype = "application/pdf"
                digest = store.put_blob(body, ctype)
                exists = store.db.execute("SELECT url FROM documents WHERE sha256=?", (digest,)).fetchone()
                with store.db:
                    store.db.execute(
                        "UPDATE urls SET status=?,http_status=?,final_url=?,content_type=?,etag=?,last_modified=?,"
                        "sha256=?,bytes=?,fetched=?,attempts=attempts+1,error=NULL WHERE url=?",
                        ("duplicate-content" if exists else "fetched", response["status"], response["url"], ctype,
                         headers.get("etag"), headers.get("last-modified"), digest, len(body), time.time(), url))
                    if not exists:
                        store.db.execute("INSERT INTO documents(sha256,source,url,status,updated) VALUES (?,?,?,?,?)",
                                         (digest, sid, url, "fetched", time.time()))
                store.log({"event": "fetched", "url": url, "sha256": digest, "bytes": len(body), "type": ctype,
                           "duplicate_of_url": exists[0] if exists else None})
                done["fetched" if not exists else "duplicate-content"] += 1
                if sum(done.values()) % 10 == 0:
                    print(f"fetch: {dict(done)}", flush=True)

    with ThreadPoolExecutor(max_workers=min(16, max(1, len(groups)))) as pool:
        list(pool.map(host_worker, groups.values()))
    print(f"fetch: {dict(done)}", flush=True)
    return done


# ---------------------------------------------------------------- extract

def _extract_job(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root, digest, url, hint, kinds, ctype, title_hint = args
    from .extract import extract, identify
    from .store import Store as _S
    started = time.time()
    try:
        path = Path(root) / "blobs" / digest[:2] / digest[2:4] / digest
        result = extract(path.read_bytes(), ctype or "")
        ident = identify(result, url)
        if title_hint and title_hint.startswith("!"):
            ident["title"] = title_hint[1:]
        elif title_hint and (not ident["title"] or len(ident["title"].split()) < 3):
            ident["title"] = title_hint
        text = "\n".join(p["text"] for p in result["pages"])
        primary, scores = analyze.domains(text, ident["title"])
        qc = analyze.quality(result)
        summary = {
            **ident, "language": analyze.language(text), "domain": primary, "domain_scores": scores,
            "kind": analyze.doc_type(text, ident["title"], hint, result["page_count"], tuple(kinds)),
            "pages": result["page_count"], "chars": len(text), "quality": qc,
            "text_sha256": hashlib.sha256(analyze.normalized_text(text).encode()).hexdigest(),
            "simhash": analyze.simhash(text), "seconds": round(time.time() - started, 2),
        }
        result["identity"] = ident
        stored = _S.__new__(_S)
        stored.root = Path(root)
        rel = _S.put_extraction(stored, digest, result)
        return digest, summary, rel, None
    except Exception as error:
        return digest, None, None, f"{type(error).__name__}: {error}"[:400]


def stage_extract(store, sources, workers):
    by_id = {s["id"]: s for s in sources}
    rows = store.db.execute(
        "SELECT d.sha256,d.url,u.hint,u.meta,d.source,b.content_type FROM documents d JOIN urls u ON u.url=d.url "
        "JOIN blobs b ON b.sha256=d.sha256 WHERE d.status='fetched'").fetchall()
    jobs = []
    for digest, url, hint, meta, sid, ctype in rows:
        meta = json.loads(meta or "{}")
        kinds = by_id[sid]["kinds"] if sid in by_id else []
        curated = meta.get("title") or meta.get("landing_title")  # publisher API or landing page title
        jobs.append((str(store.root), digest, url, hint, kinds, ctype, ("!" + curated) if curated else meta.get("anchor")))
    if not jobs:
        return 0
    done = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(_extract_job, job) for job in jobs]
        for future in as_completed(futures):
            digest, summary, rel, error = future.result()
            with store.db:
                if error:
                    store.db.execute("UPDATE documents SET status='failed',error=?,updated=? WHERE sha256=?",
                                     (error, time.time(), digest))
                else:
                    store.db.execute(
                        "UPDATE documents SET status='extracted',title=?,doc_number=?,revision=?,year=?,kind=?,domain=?,"
                        "language=?,pages=?,chars=?,text_sha256=?,simhash=?,quality=?,extraction=?,error=NULL,updated=? "
                        "WHERE sha256=?",
                        (summary["title"], summary["doc_number"], summary["revision"], summary["year"], summary["kind"],
                         summary["domain"], summary["language"], summary["pages"], summary["chars"],
                         summary["text_sha256"], str(summary["simhash"]), json.dumps(
                             {**summary["quality"], "domain_scores": summary["domain_scores"],
                              "seconds": summary["seconds"]}), rel, time.time(), digest))
            store.log({"event": "extracted" if not error else "extract-failed", "sha256": digest, "error": error})
            done += 1
            if done % 10 == 0:
                print(f"extract: {done}/{len(jobs)}", flush=True)
    print(f"extract: {done}/{len(jobs)}", flush=True)
    return done


# ---------------------------------------------------------------- dedup and versions

def revision_key(revision, year):
    rev = revision or ""
    if re.fullmatch(r"[A-Z]", rev):
        value = ord(rev) - 64
    elif re.fullmatch(r"\d+(?:\.\d+)*", rev):
        value = tuple(int(x) for x in rev.split("."))
        return (year or 0, value)
    else:
        value = 0
    return (year or 0, (value,))


def stage_dedup(store, sources, max_distance=3):
    publisher = {s["id"]: s["publisher"] for s in sources}
    rows = store.db.execute("SELECT sha256,source,text_sha256,simhash,doc_number,revision,year FROM documents "
                            "WHERE status='extracted' ORDER BY rowid").fetchall()
    for digest, sid, text_sha, sim, number, revision, year in rows:
        duplicate = None
        prior = store.db.execute("SELECT sha256 FROM documents WHERE text_sha256=? AND sha256<>? AND status IN "
                                 "('deduped','routed','exported') LIMIT 1", (text_sha, digest)).fetchone()
        if prior:
            duplicate = (prior[0], "identical-text")
        else:
            value = int(sim)
            for band, part in analyze.bands(value):
                for (other,) in store.db.execute("SELECT sha256 FROM simbands WHERE band=? AND value=? AND sha256<>?",
                                                 (band, part, digest)):
                    other_sim = store.db.execute("SELECT simhash FROM documents WHERE sha256=?", (other,)).fetchone()
                    if other_sim and analyze.hamming(value, int(other_sim[0])) <= max_distance:
                        duplicate = (other, f"near-duplicate (simhash distance ≤ {max_distance})")
                        break
                if duplicate:
                    break
        group = f"{publisher.get(sid, sid)}:{number}" if number else None
        with store.db:
            store.db.executemany("INSERT OR IGNORE INTO simbands VALUES (?,?,?)",
                                 [(b, v, digest) for b, v in analyze.bands(int(sim))])
            store.db.execute("UPDATE documents SET status=?,duplicate_of=?,version_group=?,updated=? WHERE sha256=?",
                             ("deduped", duplicate[0] if duplicate else None, group, time.time(), digest))
        if duplicate:
            store.log({"event": "duplicate", "sha256": digest, "of": duplicate[0], "reason": duplicate[1]})
    # newest revision of each version group supersedes the others (kept, traceable)
    for (group,) in store.db.execute("SELECT DISTINCT version_group FROM documents WHERE version_group IS NOT NULL").fetchall():
        members = store.db.execute("SELECT sha256,revision,year FROM documents WHERE version_group=? AND duplicate_of IS NULL",
                                   (group,)).fetchall()
        if len(members) < 2:
            continue
        latest = max(members, key=lambda m: revision_key(m[1], m[2]))[0]
        with store.db:
            for sha, _, _ in members:
                store.db.execute("UPDATE documents SET superseded_by=? WHERE sha256=?", (None if sha == latest else latest, sha))


# ---------------------------------------------------------------- route

def decide(doc_quality, perms, duplicate, superseded, has_figures):
    """Collections for one document and the quarantine reasons, from QC and permissions."""
    reasons, chosen = [], []
    if duplicate:
        return [], ["duplicate"]
    if not doc_quality["passed"]:
        reasons.append("quality:" + ",".join(doc_quality["flags"]))
    if perms["store"][0] != "allowed":
        reasons.append(f"license:store={perms['store'][0]}")
    if not reasons:
        for purpose in ("rag", "cpt", "sft"):
            if perms[purpose][0] == "allowed":
                chosen.append(purpose)
            else:
                reasons.append(f"license:{purpose}={perms[purpose][0]}")
        if has_figures:
            if perms["multimodal"][0] == "allowed":
                chosen.append("multimodal")
            else:
                reasons.append(f"license:multimodal={perms['multimodal'][0]}")
    if superseded and "cpt" in chosen:
        chosen.remove("cpt")  # older revisions stay available for RAG with their version, not for pretraining
        reasons.append("superseded-revision:excluded-from-cpt")
    if not chosen:
        chosen = ["quarantine"]
    return chosen, reasons


def stage_route(store, sources, human):
    by_id = {s["id"]: s for s in sources}
    rows = store.db.execute("SELECT d.sha256,d.source,d.quality,d.duplicate_of,d.superseded_by,d.revision,u.meta "
                            "FROM documents d JOIN urls u ON u.url=d.url WHERE d.status IN ('deduped','routed')").fetchall()
    counts = Counter()
    for digest, sid, quality_json, duplicate, superseded, revision, meta in rows:
        source = by_id[sid]
        result = store.read_extraction(digest)
        text = "\n".join(p["text"] for p in result["pages"])
        meta = json.loads(meta or "{}")
        from .discover import openstax_license
        metadata_license = openstax_license(meta) if source["adapter"]["type"] == "openstax" else None
        trust = source["license"].get("document_license") == "trusted-metadata"
        if source["adapter"]["type"] in ("openalex", "doaj", "arxiv_match") or source["license"].get("document_license") == "per-document":
            # per-work license from the index metadata; trusted only when the document itself carries a CC BY notice,
            # or when the hosting repository is the authoritative licence registry (arXiv records the author's choice)
            metadata_license = catalog.SCHOLARLY_LICENSES.get((meta.get("license") or "").lower().replace(" ", "-"))
            trust = bool(metadata_license) and (meta.get("metadata_authoritative") or
                                                 bool(catalog.OPEN_NOTICE[0][0].search(text) or catalog.OPEN_NOTICE[1][0].search(text)))
        perms, findings = catalog.document_permissions(
            catalog.source_permissions(source, human, revision), text, metadata_license, trust, human.get("use_profile"))
        pattern = source["license"].get("verify_pattern")
        if pattern and source["license"].get("verified") and not re.search(pattern, text[:30000] + text[-30000:]) \
                and not meta.get("license_evidence"):
            findings.append({"restriction": "declared license notice not found in document"})
            perms = {p: (catalog.lower(v[0], "review"), v[1] + "+notice-missing") for p, v in perms.items()}
        perms = catalog.apply_owner_override(perms, human)
        quality = json.loads(quality_json)
        has_figures = bool(result["figures"]) or any(p["images"] for p in result["pages"])
        chosen, reasons = decide(quality, perms, duplicate, superseded, has_figures)
        with store.db:
            store.db.execute("UPDATE documents SET status='routed',permissions=?,findings=?,collections=?,updated=? "
                             "WHERE sha256=?", (json.dumps(perms), json.dumps({"notices": findings, "reasons": reasons}),
                                                json.dumps(chosen), time.time(), digest))
        counts.update(chosen)
    print(f"route: {dict(counts)}", flush=True)
    return counts


# ---------------------------------------------------------------- export

def chunks(result, digest, size=CHUNK_CHARS):
    """Page-anchored chunks for retrieval; each chunk records its page span and section."""
    outline = sorted((o for o in result.get("outline", []) if o.get("page")), key=lambda o: o["page"])
    out, buf, start_page = [], [], None

    def section(page):
        current = None
        for o in outline:
            if o["page"] <= page:
                current = o["title"]
        return current

    def emit(end_page):
        text = "\n".join(buf).strip()
        if len(text) >= 80:
            cid = hashlib.sha256(f"{digest}:{start_page}:{len(out)}".encode()).hexdigest()[:24]
            out.append({"chunk_id": cid, "pages": [start_page, end_page], "section": section(start_page),
                        "chars": len(text), "text": text})

    for page in result["pages"]:
        number = page["page"]
        for para in re.split(r"\n(?=\S)", page["text"]):
            if not para.strip():
                continue
            if start_page is None:
                start_page = number
            if sum(len(b) + 1 for b in buf) + len(para) > size and buf:
                emit(number if not buf else last)
                buf, start_page = [], number
            buf.append(para)
            last = number
    if buf:
        emit(last)
    return out


class Shards:
    def __init__(self, folder: Path, prefix: str, limit=50000):
        self.folder, self.prefix, self.limit = folder, prefix, limit
        self.index, self.count, self.stream, self.total = 0, 0, None, 0
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob(f"{prefix}-*.jsonl"):
            old.unlink()

    def write(self, record):
        if self.stream is None or self.count >= self.limit:
            if self.stream:
                self.stream.close()
            self.stream = (self.folder / f"{self.prefix}-{self.index:05d}.jsonl").open("w", encoding="utf-8")
            self.index, self.count = self.index + 1, 0
        self.stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.count += 1
        self.total += 1

    def close(self):
        if self.stream:
            self.stream.close()


def stage_export(store, sources, catalog_digest):
    by_id = {s["id"]: s for s in sources}
    out = store.root / "collections"
    writers = {name: Shards(out / name, "documents") for name in COLLECTIONS}
    rag_chunks, cpt_text = Shards(out / "rag", "chunks"), Shards(out / "cpt", "text")
    mm_refs, sft_units = Shards(out / "multimodal", "figures"), Shards(out / "sft", "units")
    ledger = Shards(out / "ledger", "permissions")  # one line per document: why each purpose is (not) allowed
    rows = store.db.execute("SELECT d.sha256,d.source,d.url,u.final_url,d.title,d.doc_number,d.revision,d.year,d.kind,"
                            "d.domain,d.language,d.pages,d.chars,d.quality,d.permissions,d.findings,d.collections,"
                            "d.duplicate_of,d.superseded_by,d.version_group,u.fetched,u.etag,u.last_modified,"
                            "u.http_status FROM documents d JOIN urls u ON u.url=d.url WHERE d.status IN ('routed','exported') "
                            "ORDER BY d.rowid").fetchall()
    dropped = 0
    for row in rows:
        (digest, sid, url, final_url, title, number, revision, year, kind, domain, lang, pages, chars, quality,
         perms, findings, chosen, duplicate, superseded, group, fetched, etag, modified, http) = row
        perms, chosen = json.loads(perms), json.loads(chosen)
        source = by_id[sid]
        record = {
            "sha256": digest, "source": sid, "publisher": source["publisher"], "url": url, "final_url": final_url,
            "title": title, "doc_number": number, "revision": revision, "year": year, "kind": kind, "domain": domain,
            "language": lang, "pages": pages, "chars": chars,
            "quality": {k: v for k, v in json.loads(quality).items() if k != "seconds"},  # timing is not reproducible
            "permissions": {p: {"level": v[0], "basis": v[1]} for p, v in perms.items()},
            "findings": json.loads(findings), "duplicate_of": duplicate, "superseded_by": superseded,
            "version_group": group, "license": source["license"], "terms_url": source["terms"].get("url"),
            "acquisition": {"fetched_at": fetched, "etag": etag, "last_modified": modified, "http_status": http,
                            "pipeline": PIPELINE_VERSION, "catalog_sha256": catalog_digest},
        }
        for name in chosen:
            writers[name].write(record)
        adapter = source["adapter"]
        ledger.write({"sha256": digest, "source": sid, "doc_number": number, "revision": revision, "url": final_url or url,
                      "channel": adapter.get("previous", adapter)["type"] if adapter["type"] == "disabled" else adapter["type"],
                      "source_active": adapter["type"] != "disabled",
                      "acquired_by": adapter.get("acquired_by"),
                      "purposes": record["permissions"], "collections": chosen,
                      "evidence": {"license": source["license"].get("spdx"), "license_verified": source["license"].get("verified"),
                                   "terms_url": source["terms"].get("url"), "terms_summary": source["terms"].get("summary"),
                                   "notices": record["findings"].get("notices", []) if isinstance(record["findings"], dict) else []},
                      "catalog_sha256": catalog_digest})
        if perms["store"][0] == "denied":
            store.drop_blob(digest)
            dropped += 1
            continue
        if not set(chosen) & {"rag", "cpt", "sft", "multimodal"}:
            continue
        result = store.read_extraction(digest)
        anchor = {"sha256": digest, "source": sid, "revision": revision, "url": final_url or url}
        if "rag" in chosen:
            for chunk in chunks(result, digest):
                rag_chunks.write({**anchor, "title": title, "doc_number": number, "kind": kind, "domain": domain,
                                  "language": lang, **chunk})
        if "cpt" in chosen:
            cpt_text.write({**anchor, "title": title, "pages": [{"page": p["page"], "text": p["text"]}
                                                              for p in result["pages"]]})
        if "sft" in chosen:
            for formula in result["formulas"]:
                sft_units.write({**anchor, "type": "formula", **formula})
            for table in result["tables"]:
                sft_units.write({**anchor, "type": "table", **table})
        if "multimodal" in chosen:
            rendered = {}
            for figure in result["figures"]:
                record = {**anchor, **figure}
                page = figure.get("page")
                if poppler.available() and page and figure.get("kind") in ("schematic", "block-diagram") \
                        and (page in rendered or len(rendered) < RENDERS_PER_DOC):
                    if page not in rendered:
                        target = out / "multimodal" / "renders" / f"{digest[:16]}-p{page:04d}.png"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            poppler.render_page(store.blob_path(digest), page, target)
                            rendered[page] = str(target.relative_to(out))
                        except (RuntimeError, OSError, subprocess.TimeoutExpired):
                            rendered[page] = None
                    record["render"] = rendered[page]
                mm_refs.write(record)
        with store.db:
            store.db.execute("UPDATE documents SET status='exported' WHERE sha256=?", (digest,))
    totals = {name: w.total for name, w in writers.items()}
    totals.update(rag_chunks=rag_chunks.total, cpt_documents=cpt_text.total, multimodal_figures=mm_refs.total,
                  sft_units=sft_units.total, ledger=ledger.total, raw_dropped_by_policy=dropped)
    for w in [*writers.values(), rag_chunks, cpt_text, mm_refs, sft_units, ledger]:
        w.close()
    (out / "manifest.json").write_text(json.dumps({"pipeline": PIPELINE_VERSION, "catalog_sha256": catalog_digest,
                                                   "totals": totals, "files": {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*.jsonl"))}}, indent=2))
    print(f"export: {totals}", flush=True)
    return totals


# ---------------------------------------------------------------- report

def stage_report(store, sources, started):
    db = store.db
    q = lambda sql, *a: db.execute(sql, a).fetchall()
    urls = dict(q("SELECT status,COUNT(*) FROM urls WHERE selected=1 GROUP BY 1"))
    docs = q("SELECT source,kind,domain,language,pages,chars,quality,collections,findings,duplicate_of,superseded_by,"
             "status,error FROM documents")
    per_source = defaultdict(Counter)
    kinds, domains, langs, colls, reasons, flags, notices = Counter(), Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    pages = chars = 0
    seconds = []
    for sid, kind, domain, lang, npages, nchars, quality, chosen, findings, dup, sup, status, error in docs:
        per_source[sid][status] += 1
        if status == "failed":
            reasons["extraction-failed"] += 1
            continue
        kinds[kind] += 1
        domains[domain] += 1
        langs[lang] += 1
        pages += npages or 0
        chars += nchars or 0
        quality = json.loads(quality or "{}")
        seconds.append(quality.get("seconds", 0))
        flags.update(quality.get("flags", []))
        for c in json.loads(chosen or "[]"):
            colls[c] += 1
            per_source[sid][f"collection:{c}"] += 1
        f = json.loads(findings or "{}")
        reasons.update(r.split("=")[0] if r.startswith("license") else r.split(":")[0] for r in f.get("reasons", []))
        notices.update(next(iter(n.values())) for n in f.get("notices", []))
    report = {
        "pipeline": PIPELINE_VERSION, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.time() - started, 1),
        "discovered": db.execute("SELECT COUNT(*) FROM urls").fetchone()[0],
        "catalog": {"references_only": db.execute("SELECT COUNT(*) FROM urls WHERE status='reference'").fetchone()[0],
                    "fetch_candidates": db.execute("SELECT COUNT(*) FROM urls WHERE status<>'reference'").fetchone()[0],
                    "by_source": dict(q("SELECT source,COUNT(*) FROM urls GROUP BY 1 ORDER BY 2 DESC"))},
        "selected": db.execute("SELECT COUNT(*) FROM urls WHERE selected=1").fetchone()[0],
        "url_status": urls, "documents": len(docs), "pages": pages, "chars": chars,
        "extract_seconds": {"total": round(sum(seconds), 1), "max": max(seconds or [0])},
        "kinds": dict(kinds), "domains": dict(domains), "languages": dict(langs), "collections": dict(colls),
        "quarantine_reasons": dict(reasons), "quality_flags": dict(flags), "notices": dict(notices),
        "per_source": {k: dict(v) for k, v in sorted(per_source.items())},
        "errors": [dict(zip(("url", "status", "error"), r)) for r in
                   q("SELECT url,status,error FROM urls WHERE selected=1 AND status NOT IN ('fetched','unchanged') LIMIT 200")],
    }
    store.meta("report", report)
    (store.root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ("selected", "documents", "pages", "collections", "url_status")}), flush=True)
    return report


# ---------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("run", "discover", "select", "fetch", "extract", "dedup", "route", "export",
                                          "report"))
    parser.add_argument("--limit", type=int, default=100, help="cumulative number of selected documents")
    parser.add_argument("--sources", nargs="*", help="restrict to these source ids")
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 17))
    parser.add_argument("--refresh", action="store_true", help="re-run discovery for already discovered sources")
    parser.add_argument("--catalog", type=Path, default=catalog.CATALOG)
    parser.add_argument("--decisions", type=Path, default=catalog.DECISIONS)
    parser.add_argument("--reextract", action="store_true", help="re-run extraction and routing on stored blobs")
    parser.add_argument("--min-interval", type=float, default=2.0, help="minimum seconds between requests per host")
    args = parser.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CUDA must stay hidden")
    started = time.time()
    data, human, digest = catalog.load(args.catalog, args.decisions)
    sources = [s for s in data["sources"] if s["adapter"]["type"] != "disabled" and
               (not args.sources or s["id"] in args.sources)]
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another pipeline process holds {args.output / '.lock'}")
    store = Store(args.output)
    store.meta("catalog_sha256", digest)
    store.log({"event": "start", "stage": args.stage, "argv": sys.argv[1:], "catalog_sha256": digest})
    from .fetch import Client
    client = Client(min_interval=args.min_interval)
    client.workdir = store.root
    client.local_roots = [store.root / "git", store.root / "inbox"]
    for source in sources:
        client.rfc9309_hosts.update(h.lower() for h in source.get("robots", {}).get("rfc9309_hosts", []))
    if args.reextract:
        with store.db:
            store.db.execute("UPDATE documents SET status='fetched',duplicate_of=NULL,superseded_by=NULL,collections=NULL")
            store.db.execute("DELETE FROM simbands")
        store.log({"event": "reextract"})
    try:
        stages = ["discover", "select", "fetch", "extract", "dedup", "route", "export", "report"] \
            if args.stage == "run" else [args.stage]
        if "route" in stages and store.meta("routed_catalog_sha256") != digest:
            # catalog or license decisions changed: every routed document must be re-evaluated, not only new ones
            with store.db:
                store.db.execute("UPDATE documents SET status='routed' WHERE status='exported'")
            store.log({"event": "reroute-all", "catalog_sha256": digest})
        for name in stages:
            if name == "discover":
                stage_discover(store, sources, client, args.refresh)
            elif name == "select":
                stage_select(store, sources, args.limit)
            elif name == "fetch":
                stage_fetch(store, sources, client)
            elif name == "extract":
                stage_extract(store, data["sources"], args.workers)
            elif name == "dedup":
                stage_dedup(store, data["sources"])
            elif name == "route":
                stage_route(store, data["sources"], human)
                store.meta("routed_catalog_sha256", digest)
            elif name == "export":
                stage_export(store, data["sources"], digest)
            elif name == "report":
                stage_report(store, data["sources"], started)
            store.log({"event": "stage-done", "stage": name})
    finally:
        store.close()
        lock.close()


if __name__ == "__main__":
    main()

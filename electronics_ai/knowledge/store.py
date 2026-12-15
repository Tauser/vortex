"""Durable state of a Knowledge Pipeline run: SQLite queue + content-addressed blob store.

Designed for hundreds of thousands of documents per run: every table is keyed and
indexed, blobs are sharded by hash prefix, writes are committed per item so any stage can
be interrupted and resumed, and nothing is held in memory across items.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS urls (
  url TEXT PRIMARY KEY, source TEXT NOT NULL, hint TEXT, meta TEXT, discovered REAL NOT NULL,
  selected INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
  http_status INTEGER, final_url TEXT, content_type TEXT, etag TEXT, last_modified TEXT, sha256 TEXT,
  bytes INTEGER, fetched REAL, error TEXT
);
CREATE INDEX IF NOT EXISTS urls_status ON urls(selected, status, source);
CREATE TABLE IF NOT EXISTS blobs (sha256 TEXT PRIMARY KEY, path TEXT NOT NULL, bytes INTEGER NOT NULL,
  content_type TEXT, first_seen REAL NOT NULL, kept INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS documents (
  sha256 TEXT PRIMARY KEY, source TEXT NOT NULL, url TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'fetched',
  title TEXT, doc_number TEXT, revision TEXT, year INTEGER, kind TEXT, domain TEXT, language TEXT,
  pages INTEGER, chars INTEGER, text_sha256 TEXT, simhash TEXT, duplicate_of TEXT, version_group TEXT,
  superseded_by TEXT, quality TEXT, permissions TEXT, findings TEXT, collections TEXT, extraction TEXT,
  error TEXT, updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_status ON documents(status);
CREATE INDEX IF NOT EXISTS documents_text ON documents(text_sha256);
CREATE INDEX IF NOT EXISTS documents_version ON documents(version_group);
CREATE TABLE IF NOT EXISTS simbands (band INTEGER NOT NULL, value INTEGER NOT NULL, sha256 TEXT NOT NULL,
  PRIMARY KEY (band, value, sha256));
"""


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "knowledge.sqlite3", timeout=60, check_same_thread=False)  # guarded by the fetch lock
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self.events = (self.root / "events.jsonl").open("a", encoding="utf-8")

    def log(self, record):
        self.events.write(json.dumps({"t": round(time.time(), 3), **record}, ensure_ascii=False) + "\n")
        self.events.flush()

    def meta(self, key, value=None):
        if value is None:
            row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return json.loads(row[0]) if row else None
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value, sort_keys=True)))
        return value

    # blobs -------------------------------------------------------------
    def blob_path(self, digest, suffix=""):
        return self.root / "blobs" / digest[:2] / digest[2:4] / (digest + suffix)

    def put_blob(self, body: bytes, content_type: str):
        digest = hashlib.sha256(body).hexdigest()
        path = self.blob_path(digest)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(body)
            tmp.replace(path)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO blobs VALUES (?,?,?,?,?,1)",
                            (digest, str(path.relative_to(self.root)), len(body), content_type, time.time()))
        return digest

    def read_blob(self, digest):
        return self.blob_path(digest).read_bytes()

    def drop_blob(self, digest):
        path = self.blob_path(digest)
        if path.exists():
            path.unlink()
        with self.db:
            self.db.execute("UPDATE blobs SET kept=0 WHERE sha256=?", (digest,))

    def put_extraction(self, digest, result):
        path = self.blob_path(digest, ".extract.json.gz")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(json.dumps(result, ensure_ascii=False).encode(), 6))
        tmp.replace(path)
        return str(path.relative_to(self.root))

    def read_extraction(self, digest):
        return json.loads(gzip.decompress(self.blob_path(digest, ".extract.json.gz").read_bytes()))

    def close(self):
        self.events.close()
        self.db.close()

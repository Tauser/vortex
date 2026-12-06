"""CPU-parallel, resumable industrial dataset production backed by indexes and Parquet."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

from pydantic import model_validator

from ..benchmark_data import file_sha, phrase, write_json
from ..hardware import Monitor
from .examples import Example, ORIGINAL, numerical
from .industrial_screen import ProtectedEncoder, normalize_prompt
from .pipeline import read_jsonl, tokenizer_for_export, validate_release
from .quality import Screening, canonical_hash, holdouts, shape, tokenizer_audit
from .semantic import ENCODER

ROOT = Path("datasets/factory/industrial")
PILOT = Path("datasets/factory/v1")
MODULES = ("industrial_circuits", "industrial_logic", "industrial_embedded", "industrial_workflows",
           "industrial_diagnostics", "industrial_simulated")
CHUNK = 24
BLOCK_AT = 0.955


class IndustrialExample(Example):
    @model_validator(mode="after")
    def check_conversation(self):
        roles = [entry.role for entry in self.messages]
        if self.task_type == "tool_use":
            expected = ["user"] + ["assistant", "tool"] * ((len(roles) - 2) // 2) + ["assistant"]
            if roles != expected or not self.tools or not self.tool_failure_behavior:
                raise ValueError("Trajectory has invalid native chat roles")
            if any(not self.messages[i].tool_calls for i in range(1, len(roles)-1, 2)):
                raise ValueError("An intermediate assistant turn is missing its structured action")
        elif roles != ["user", "assistant"]:
            raise ValueError("Text example must have one user and one assistant turn")
        if self.messages[-1].content != self.expected_answer or not self.expected_answer.strip():
            raise ValueError("Response differs from expected final answer")
        if bool(self.media) != (self.task_type == "multimodal") or not self.evidence or not self.origin_group:
            raise ValueError("Invalid evidence, media, or origin group")
        return self


def jsonx(item):
    return json.dumps(item, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def batches(stream, size=CHUNK):
    stream = iter(stream)
    while part := list(islice(stream, size)):
        yield part


def seed_rows(tier):
    validate_release(PILOT / "release", PILOT)
    for row in read_jsonl(PILOT / "release/approved.jsonl"):
        yield {**row, "industrial_pilot": True}
    for name in MODULES:
        module = import_module(f".{name}", __package__)
        yield from module.candidates(tier)


def validate_candidate(raw):
    original = raw.pop("industrial_pilot", False)
    signature = raw.pop("industrial_signature", None)
    expected_id = raw["id"]
    try:
        row = raw if "messages" in raw else numerical(raw)
        if row["id"] != expected_id or row["sources"] != [ORIGINAL] and not original:
            raise ValueError("Provenance scope does not cover this candidate")
        if row["validation_result"] != "approved" or row["quality"] != "verified":
            raise ValueError("Candidate is not technically approved")
        current = row.get("split") if original else None
        clean = {**row, "split": None, "sha256": None}
        record = IndustrialExample.model_validate(clean).model_dump(exclude_none=True)
        return record, original, current, canonical_hash(signature) if signature is not None else None, None
    except (SyntaxError, KeyError, ValueError, ArithmeticError) as error:
        return None, original, None, None, f"{type(error).__name__}: {error}"


def open_queue(path, identity):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs (
          seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'pending', reason TEXT
        );
        CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, seq);
        CREATE TABLE IF NOT EXISTS approved (
          id TEXT PRIMARY KEY, sequence INTEGER NOT NULL, domain TEXT NOT NULL, family TEXT NOT NULL,
          split TEXT NOT NULL, normalized TEXT NOT NULL UNIQUE, signature TEXT UNIQUE,
          tokens INTEGER NOT NULL, supervised INTEGER NOT NULL, payload TEXT NOT NULL, encoded TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS approved_selection ON approved(domain, family, sequence);
        CREATE INDEX IF NOT EXISTS approved_tokens ON approved(tokens);
        CREATE TABLE IF NOT EXISTS families (family TEXT PRIMARY KEY, domain TEXT NOT NULL, split TEXT NOT NULL);
    """)
    expected = jsonx(identity)
    before = db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
    if before and before[0] != expected:
        db.close()
        raise ValueError("Sources or generator code changed; start a new version or use the original run.")
    with db:
        db.execute("INSERT OR IGNORE INTO meta VALUES ('identity',?)", (expected,))
    return db


def stage(db, tier):
    if db.execute("SELECT 1 FROM meta WHERE key='staged'").fetchone():
        return
    for group in batches(seed_rows(tier), 256):
        with db:
            for row in group:
                value = jsonx(row)
                cursor = db.execute("INSERT OR IGNORE INTO jobs(id,payload) VALUES (?,?)", (row["id"], value))
                if not cursor.rowcount:
                    prior = db.execute("SELECT payload FROM jobs WHERE id=?", (row["id"],)).fetchone()
                    if prior[0] != value:
                        raise ValueError(f"Duplicate ID with divergent payload: {row['id']}")
    with db:
        db.execute("INSERT INTO meta VALUES ('staged','1')")


def index_private(index):
    if not index.is_file():
        raise ValueError("New restricted holdout index is unavailable")
    data = json.loads(index.read_text(encoding="utf-8"))
    rows = data["cases"]
    if len(rows) != data["count"] or not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Invalid restricted holdout coverage")
    return ({row["family"] for row in rows}, {row["prompt_sha256"] for row in rows},
            {row["shape_sha256"] for row in rows if "shape_sha256" in row}, data["manifest_sha256"])


def write_approved(db, seq, row, tokenized, fixed_split, structure, signature):
    family, domain = row["origin_group"], row["domain"]
    existing = db.execute("SELECT domain,split FROM families WHERE family=?", (family,)).fetchone()
    split = fixed_split or ("validation" if int(canonical_hash(["industrial-v1", family])[:8], 16) % 5 == 0 else "train")
    if existing:
        if existing[0] != domain or fixed_split and existing[1] != fixed_split:
            raise ValueError("Origin family crosses domain or historical split")
        split = existing[1]
    row.update(split=split)
    row["sha256"] = canonical_hash(row)
    audit = row["token_audit"]
    db.execute("INSERT INTO approved VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
        row["id"], seq, domain, family, split, structure, signature, audit["tokens"], audit["supervised_tokens"],
        jsonx(row), jsonx(tokenized),
    ))
    db.execute("INSERT OR IGNORE INTO families VALUES (?,?,?)", (family, domain, split))


def process(db, tokenizer, encoder, screen, private, workers, limit):
    private_families, private_hashes, private_shapes, _ = private
    count = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        while jobs := db.execute("SELECT seq,id,payload FROM jobs WHERE status='pending' ORDER BY seq LIMIT ?", (CHUNK,)).fetchall():
            checked = list(pool.map(validate_candidate, (json.loads(item[2]) for item in jobs)))
            to_embed = [row for row, original, _, _, _ in checked if row and not original]
            semantic = iter(encoder.closest(to_embed))
            with db:
                for (seq, identifier, _), (row, original, fixed_split, signature, error) in zip(jobs, checked, strict=True):
                    status, reason = "rejected", error
                    if row:
                        prompt = row["messages"][0]["content"]
                        structure = normalize_prompt(prompt)
                        nearby = next(semantic) if not original else (None, 0)
                        leak = screen.inspect(prompt, row["origin_group"]) if not original else None
                        if (row["origin_group"] in private_families
                            or hashlib.sha256(phrase(prompt).encode()).hexdigest() in private_hashes
                            or hashlib.sha256(prompt.encode()).hexdigest() in private_hashes
                            or hashlib.sha256(shape(prompt).encode()).hexdigest() in private_shapes):
                            leak = "new restricted holdout"
                        if leak or nearby[1] >= BLOCK_AT:
                            status, reason = "quarantine", leak or f"protected semantic overlap: {nearby[0]} ({nearby[1]})"
                        elif db.execute("SELECT 1 FROM approved WHERE normalized=? OR signature=?", (structure, signature)).fetchone():
                            status, reason = "duplicate", "identical quantity-stripped prompt or technical signature"
                        else:
                            try:
                                row["token_audit"], tokenized = tokenizer_audit(tokenizer, row)
                                if not original:
                                    row["screen"] = {"closest_public_holdout": nearby[0], "cosine": nearby[1]}
                                write_approved(db, seq, row, tokenized, fixed_split, structure, signature)
                                status, reason = "approved", None
                            except ValueError as error:
                                status = "review" if "exceeds 1024" in str(error) else "rejected"
                                reason = str(error)
                    db.execute("UPDATE jobs SET status=?,reason=? WHERE id=?", (status, reason, identifier))
                    count += 1
            if count % 240 == 0:
                print(f"processed {count}; active approvals {db.execute('SELECT COUNT(*) FROM approved').fetchone()[0]}", flush=True)
            if limit and count >= limit:
                break


def selected(db, n, domain):
    where = "WHERE domain=?" if domain else ""
    parameters = [domain] if domain else []
    return db.execute(f"""
        SELECT payload,encoded FROM (
          SELECT payload,encoded,domain,sequence,
                 ROW_NUMBER() OVER (PARTITION BY domain ORDER BY round_in_family,sequence) AS round_in_domain
            FROM (
             SELECT payload,encoded,domain,family,sequence,
                    ROW_NUMBER() OVER (PARTITION BY family ORDER BY sequence) AS round_in_family
               FROM approved {where}
            )
         )
         ORDER BY round_in_domain,domain,sequence LIMIT ?
    """, (*parameters, n))


def write_release(db, output, n, identity, domain=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_name(output.name + f".partial-{time.time_ns()}")
    temporary.mkdir(parents=True)
    schema = pa.schema([
        ("id", pa.string()), ("domain", pa.string()), ("origin_group", pa.string()), ("split", pa.string()),
        ("language", pa.string()), ("method", pa.string()), ("tokens", pa.int32()), ("supervised", pa.int32()),
        ("sha256", pa.string()), ("record_json", pa.large_string()), ("input_ids", pa.list_(pa.int32())),
        ("labels", pa.list_(pa.int32())),
    ])
    stats, groups, languages, split, methods, structural, seq_length = (Counter() for _ in range(7))
    token_count, supervised = 0, 0
    with (
        pq.ParquetWriter(temporary / "records.parquet", schema, compression="zstd") as parquet,
        (temporary / "train.tokens.jsonl").open("w", encoding="utf-8") as train,
        (temporary / "validation.tokens.jsonl").open("w", encoding="utf-8") as validation,
        (temporary / "approved.jsonl").open("w", encoding="utf-8") as archive,
    ):
        targets = {"train": train, "validation": validation}
        for batch in batches(selected(db, n, domain), 256):
            chunk = []
            for raw, encoded in batch:
                row, tokens = json.loads(raw), json.loads(encoded)
                audit = row["token_audit"]
                stats[row["domain"]] += 1
                groups[(row["domain"], row["origin_group"])] += 1
                languages[row["language"]] += 1
                split[row["split"]] += 1
                methods[row["validation_method"]] += 1
                structural[row["task_type"]] += 1
                seq_length[audit["tokens"]] += 1
                token_count += audit["tokens"]
                supervised += audit["supervised_tokens"]
                targets[row["split"]].write(encoded + "\n")
                archive.write(raw + "\n")
                chunk.append({"id": row["id"], "domain": row["domain"], "origin_group": row["origin_group"],
                              "split": row["split"], "language": row["language"], "method": row["validation_method"],
                              "tokens": audit["tokens"], "supervised": audit["supervised_tokens"],
                              "sha256": row["sha256"], "record_json": raw,
                              "input_ids": tokens["input_ids"], "labels": tokens["labels"]})
            parquet.write_table(pa.Table.from_pylist(chunk, schema=schema))
    count = sum(stats.values())
    if count != n:
        raise ValueError(f"Only {count} qualified examples available for target {n}")
    write_json(temporary / "report.json", {
        "approved_exported": count, "domains": dict(stats), "languages": dict(languages), "splits": dict(split),
        "origin_groups": len(groups), "families_by_domain": dict(Counter(d for d, _ in groups)),
        "most_examples_per_family": max(groups.values()), "methods": dict(methods), "task_types": dict(structural),
        "tokens": {"total": token_count, "supervised": supervised, "min": min(seq_length), "max": max(seq_length),
                   "histogram": dict(sorted(seq_length.items()))},
    })
    write_json(temporary / "manifest.json", {"identity": identity, "target": n, "domain_filter": domain,
              "files_sha256": {path.name: file_sha(path) for path in sorted(temporary.iterdir())}})
    temporary.rename(output)


def identities(tier, index, private, checksums):
    code = [Path(__file__), *[Path(__file__).with_name(name + ".py") for name in MODULES],
            *[Path(__file__).with_name(name + ".py") for name in (
            "industrial_screen", "industrial_spice", "engineering", "quality", "semantic", "examples", "pipeline")]]
    return {"factory": "industrial-v1", "tier": tier, "seed": 3407, "protected": checksums,
            "private_index_sha256": file_sha(index), "private_manifest_sha256": private[-1],
            "pilot_sha256": file_sha(PILOT / "release/manifest.json"),
            "semantic_encoder": ENCODER, "semantic_block_at": BLOCK_AT,
            "source_catalog_sha256": file_sha(ROOT / "sources.json"),
            "spice_receipts_sha256": file_sha(ROOT / "spice_receipts.json"),
            "code_sha256": {path.name: file_sha(path) for path in code}}


def run(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    index = ROOT / "heldout_index.json"
    private = index_private(index)
    protected, digests = holdouts(PILOT)
    identity = identities(args.tier, index, private, digests)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = open_queue(args.output / "queue.sqlite3", identity)
        try:
            with Monitor(args.output / f"resources-{time.time_ns()}.jsonl") as monitor:
                stage(db, args.tier)
            if db.execute("SELECT 1 FROM jobs WHERE status='pending' LIMIT 1").fetchone():
                tokenizer, checkpoint = tokenizer_for_export()
                with Monitor(args.output / f"working-{time.time_ns()}.jsonl") as work_monitor:
                    process(db, tokenizer, ProtectedEncoder(protected), Screening(protected), private, args.workers, args.max_jobs)
                work_ram = work_monitor.min_ram_available
            else:
                work_ram = None
                with Path("configs/electrobench.toml").open("rb") as stream:
                    import tomllib
                    checkpoint = tomllib.load(stream)["models"]["post"]
            status = dict(db.execute("SELECT status,COUNT(*) FROM jobs GROUP BY status"))
            reasons = dict(db.execute("SELECT reason,COUNT(*) FROM jobs WHERE reason IS NOT NULL GROUP BY reason"))
            summary = {"identity": identity, "checkpoints": {}, "status": status, "reasons": reasons}
            summary["resources"] = {"min_ram_available_staging_bytes": monitor.min_ram_available,
                                    "min_ram_available_processing_bytes": work_ram}
            count = status.get("approved", 0)
            for target in (1000, 10000):
                name = f"release-{target}"
                summary["checkpoints"][name] = count >= target
                if count >= target and not (args.output / name).exists():
                    write_release(db, args.output / name, target, {**identity, "tokenizer": checkpoint})
            if args.subset_domain:
                subset = args.output / f"subset-{args.subset_domain}-{args.subset_count}"
                available = db.execute("SELECT COUNT(*) FROM approved WHERE domain=?", (args.subset_domain,)).fetchone()[0]
                if available < args.subset_count:
                    raise ValueError(f"Only {available} qualified examples in the chosen domain.")
                if not subset.exists():
                    write_release(db, subset, args.subset_count, {**identity, "tokenizer": checkpoint}, args.subset_domain)
            write_json(args.output / "summary.json", summary)
            print(jsonx(summary), flush=True)
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--tier", type=int, choices=(1, 2), default=2)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--subset-domain", choices=("analogica", "potencia", "circuitos", "digital", "pcb", "tools",
                                                     "embarcados", "diagnostico", "fundamentos", "componentes"))
    parser.add_argument("--subset-count", type=int, default=32)
    args = parser.parse_args()
    if args.subset_count < 1 or (args.max_jobs is not None and args.max_jobs < 1):
        parser.error("--max-jobs must be positive")
    run(args)


if __name__ == "__main__":
    main()

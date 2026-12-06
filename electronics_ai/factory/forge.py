"""VORTEX Forge · autonomous production run.

One command chains every producer and the industrial quality gates:

    .venv/bin/python -m electronics_ai.factory.forge runs/forge-v1 --workers 8

1. procedural circuits cross-validated by Python solvers and ngspice (forge_procedural);
2. license-gated real open-hardware KiCad projects (forge_oshw), unless --skip-oshw;
3. the Phase 3.1 industrial queue: provenance scope, typed schema, holdout and semantic
   screening (E5 on CPU), structural/signature de-duplication, family-level splits,
   tokenizer audit and Parquet/JSONL releases with hashed manifests.

Every stage is resumable and guarded by an exclusive lock taken before generation.
The process hides CUDA at import time and refuses to run if a GPU is visible. It never touches the GPU and never writes outside its
output directory. The industrial module is reused, not modified, so earlier queues keep
their identities.
"""

from __future__ import annotations

import os

# GPU isolation must happen before torch/transformers are imported anywhere in this
# process; spawned workers inherit the variable. The GPU is reserved for training.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import fcntl
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from ..benchmark_data import file_sha, phrase, write_json
from ..hardware import Monitor
from . import industrial as ind
from .examples import ORIGINAL, numerical
from .forge_audit import topology_group
from .industrial_screen import ProtectedEncoder, normalize_prompt
from .quality import Screening, canonical_hash, holdouts, shape, tokenizer_audit

FORGE_CODE = ("forge.py", "forge_procedural.py", "forge_solvers.py", "forge_oshw.py", "forge_expansion.py", "forge_audit.py")
ALLOWLIST = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0", "CC0-1.0", "CERN-OHL-P-2.0"}
_APPROVED: frozenset = frozenset()


def init_validator(approved):
    global _APPROVED
    _APPROVED = frozenset(approved)


def check_forge_evidence(row):
    method = row["validation_method"]
    if method == "forge-python-solver-vs-ngspice":
        metrics = row["evidence"][0]["metrics"]
        if not metrics or not all(
            m["passed"] and m["ngspice"] is not None and
            math.isclose(m["ngspice"], m["python"], rel_tol=m["rel_tol"], abs_tol=m["abs_tol"]) for m in metrics):
            raise ValueError("Procedural evidence does not show solver/simulator agreement")
        if hashlib.sha256(row["evidence"][0]["netlist"].encode()).hexdigest() != row["evidence"][0]["netlist_sha256"]:
            raise ValueError("Netlist hash mismatch")
    elif method == "kicad-cli-netlist-context-with-independent-reparse":
        receipt = row["evidence"][0]
        artifacts = receipt.get("artifacts") or []
        if (receipt["spdx"] not in ALLOWLIST or receipt["crosscheck_ref_value_agreement"] < 0.95
                or len(receipt["commit"]) != 40 or not artifacts
                or any(a["license"] != receipt["spdx"] for a in artifacts)):
            raise ValueError("Open-hardware receipt does not satisfy the artifact-level source policy")
    elif method == "forge-dual-implementation":
        evidence = row["evidence"][0]
        if evidence.get("agree") is not True or len(evidence.get("implementations", [])) != 2:
            raise ValueError("Dual-implementation evidence missing or disagreeing")
    elif method == "forge-executed-tool-with-crosscheck":
        evidence = row["evidence"][0]
        tool_outputs = [json.loads(m["content"]) for m in row["messages"] if m["role"] == "tool"]
        if not evidence.get("crosscheck") or evidence.get("result") not in tool_outputs:
            raise ValueError("Tool trajectory does not carry the recorded tool output")
    elif row["id"].startswith("forge-"):
        raise ValueError(f"Unknown Forge validation method: {method}")


def validate_candidate(raw):
    """Industrial validation with a wider, explicit provenance scope for Forge sources."""
    original = raw.pop("industrial_pilot", False)
    signature = raw.pop("industrial_signature", None)
    expected_id = raw["id"]
    try:
        row = raw if "messages" in raw else numerical(raw)
        allowed = {ORIGINAL} | _APPROVED
        if row["id"] != expected_id or (not set(row["sources"]) <= allowed and not original):
            raise ValueError("Provenance scope does not cover this candidate")
        if row["validation_result"] != "approved" or row["quality"] != "verified":
            raise ValueError("Candidate is not technically approved")
        if row["id"].startswith("forge-"):
            check_forge_evidence(row)
        current = row.get("split") if original else None
        clean = {**row, "split": None, "sha256": None}
        record = ind.IndustrialExample.model_validate(clean).model_dump(exclude_none=True)
        return record, original, current, canonical_hash(signature) if signature is not None else None, None
    except (SyntaxError, KeyError, ValueError, ArithmeticError, TypeError) as error:
        return None, original, None, None, f"{type(error).__name__}: {error}"


def regroup(row):
    """Put every circuit with the same topology (per domain) in one split group.

    Generator families differ by values, question or element placement, so isomorphic circuits
    from different families could land on both sides of the split. The generator family is
    kept in the evidence for diversity accounting."""
    group = topology_group(row) if row["id"].startswith("forge-") else None
    if group:
        row["evidence"][0]["generator_family"] = row["origin_group"]
        row["origin_group"] = group
    return row


def forge_rows(candidates: Path):
    for path in sorted(candidates.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield regroup(json.loads(line))


def stage(db, tier, candidates):
    if db.execute("SELECT 1 FROM meta WHERE key='staged'").fetchone():
        return
    def rows():
        yield from ind.seed_rows(tier)
        yield from forge_rows(candidates)
    for group in ind.batches(rows(), 256):
        with db:
            for row in group:
                value = ind.jsonx(row)
                cursor = db.execute("INSERT OR IGNORE INTO jobs(id,payload) VALUES (?,?)", (row["id"], value))
                if not cursor.rowcount:
                    prior = db.execute("SELECT payload FROM jobs WHERE id=?", (row["id"],)).fetchone()
                    if prior[0] != value:
                        raise ValueError(f"Duplicate ID with divergent payload: {row['id']}")
    with db:
        db.execute("INSERT INTO meta VALUES ('staged','1')")


def closest_safe(encoder, rows):
    """Batch E5 screening; prompts beyond the encoder context are flagged instead of crashing the run."""
    try:
        return encoder.closest(rows)
    except ValueError:
        out = []
        for row in rows:
            try:
                out.append(encoder.closest([row])[0])
            except ValueError:
                out.append(("encoder-context-exceeded", 1.0))
        return out


def process(db, tokenizer, encoder, screen, private, workers, approved):
    """Same gates as industrial.process, with the Forge provenance validator."""
    private_families, private_hashes, private_shapes, _ = private
    count = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             initializer=init_validator, initargs=(sorted(approved),)) as pool:
        while jobs := db.execute("SELECT seq,id,payload FROM jobs WHERE status='pending' ORDER BY seq LIMIT ?",
                                 (ind.CHUNK,)).fetchall():
            checked = list(pool.map(validate_candidate, (json.loads(item[2]) for item in jobs)))
            to_embed = [row for row, original, _, _, _ in checked if row and not original]
            semantic = iter(closest_safe(encoder, to_embed))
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
                        if leak or nearby[1] >= ind.BLOCK_AT:
                            status, reason = "quarantine", leak or f"protected semantic overlap: {nearby[0]} ({nearby[1]})"
                        elif db.execute("SELECT 1 FROM approved WHERE normalized=? OR signature=?",
                                        (structure, signature)).fetchone():
                            status, reason = "duplicate", "identical quantity-stripped prompt or technical signature"
                        else:
                            try:
                                row["token_audit"], tokenized = tokenizer_audit(tokenizer, row)
                                if not original:
                                    row["screen"] = {"closest_public_holdout": nearby[0], "cosine": nearby[1]}
                                ind.write_approved(db, seq, row, tokenized, fixed_split, structure, signature)
                                status, reason = "approved", None
                            except ValueError as error:
                                status = "review" if "exceeds 1024" in str(error) else "rejected"
                                reason = str(error)
                    db.execute("UPDATE jobs SET status=?,reason=? WHERE id=?", (status, reason, identifier))
                    count += 1
            if count % 480 == 0:
                print(f"processed {count}; approved {db.execute('SELECT COUNT(*) FROM approved').fetchone()[0]}", flush=True)


def assert_cpu_only():
    """Refuse to run if CUDA is visible or was initialised before the isolation took effect."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be empty for Forge runs")
    torch = sys.modules.get("torch")
    if torch is not None and (torch.cuda.is_initialized() or torch.cuda.is_available()):
        raise RuntimeError("CUDA is visible to the Forge process; refusing to use the GPU")


def run(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    assert_cpu_only()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # before any generation or download
    except BlockingIOError:
        lock.close()
        raise SystemExit(f"Another Forge process holds {out / '.lock'}")
    try:
        return _run_locked(args, out)
    finally:
        lock.close()


def _run_locked(args, out):
    candidates = out / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    from . import forge_oshw, forge_procedural

    base = {**forge_procedural.PLAN, **(json.loads(args.plan.read_text()) if getattr(args, "plan", None) else {})}
    plan = {k: max(1, int(v * args.scale)) for k, v in base.items() if k in forge_procedural.GENERATORS}
    procedural = forge_procedural.produce(candidates, plan, args.workers)
    from . import forge_expansion
    extra = {**forge_expansion.PLAN, **(json.loads(args.expansion_plan.read_text()) if args.expansion_plan else {})}
    expansion = forge_expansion.produce(candidates, {k: max(1, int(v * args.expansion_scale)) for k, v in extra.items()
                                                     if k in forge_expansion.GENERATORS and v > 0}, args.workers) \
        if args.expansion_scale > 0 else {}
    oshw_report = candidates / "oshw-report.json"
    if not args.skip_oshw and not oshw_report.exists():
        forge_oshw.run(candidates)
    approved_sources = json.loads(oshw_report.read_text())["approved_sources"] if oshw_report.exists() else []

    index = ind.ROOT / "heldout_index.json"
    private = ind.index_private(index)
    protected, digests = holdouts(ind.PILOT)
    identity = ind.identities(args.tier, index, private, digests)
    here = Path(__file__).parent
    identity.update(factory="vortex-forge-v1", split_grouping="topology-wl3-per-domain", forge_code_sha256={n: file_sha(here / n) for n in FORGE_CODE},
                    forge_candidates_sha256={p.name: file_sha(p) for p in sorted(candidates.glob("*.jsonl"))},
                    forge_approved_sources=approved_sources)
    db = ind.open_queue(out / "queue.sqlite3", identity)
    try:
        stage(db, args.tier, candidates)
        if db.execute("SELECT 1 FROM jobs WHERE status='pending' LIMIT 1").fetchone():
            from .pipeline import tokenizer_for_export
            tokenizer, checkpoint = tokenizer_for_export()
            with Monitor(out / f"working-{time.time_ns()}.jsonl"):
                encoder = ProtectedEncoder(protected)
                assert_cpu_only()
                process(db, tokenizer, encoder, Screening(protected), private,
                        args.workers, approved_sources)
        else:
            import tomllib
            with Path("configs/electrobench.toml").open("rb") as stream:
                checkpoint = tomllib.load(stream)["models"]["post"]
        status = dict(db.execute("SELECT status,COUNT(*) FROM jobs GROUP BY status"))
        reasons = dict(db.execute("SELECT substr(reason,1,80),COUNT(*) FROM jobs WHERE reason IS NOT NULL GROUP BY 1"))
        domains = dict(db.execute("SELECT domain,COUNT(*) FROM approved GROUP BY domain"))
        splits = dict(db.execute("SELECT split,COUNT(*) FROM approved GROUP BY split"))
        methods = dict(db.execute("SELECT json_extract(payload,'$.validation_method'),COUNT(*) FROM approved GROUP BY 1"))
        languages = dict(db.execute("SELECT json_extract(payload,'$.language'),COUNT(*) FROM approved GROUP BY 1"))
        count = status.get("approved", 0)
        releases = {}
        for target in sorted(set(args.releases)):
            name = f"release-{target}"
            releases[name] = count >= target
            if count >= target and not (out / name).exists():
                ind.write_release(db, out / name, target, {**identity, "tokenizer": checkpoint})
        full = out / f"release-full-{count}"
        if count and not full.exists():
            ind.write_release(db, full, count, {**identity, "tokenizer": checkpoint})
        summary = {"approved": count, "goal": args.goal, "remaining_to_goal": max(0, args.goal - count),
                   "status": status, "domains": domains, "splits": splits, "methods": methods,
                   "languages": languages, "rejection_reasons": reasons, "releases": releases,
                   "procedural": procedural["families"], "expansion": expansion, "oshw_sources": approved_sources,
                   "identity_sha256": canonical_hash(identity)}
        write_json(out / "summary.json", summary)
        print(json.dumps({k: summary[k] for k in ("approved", "remaining_to_goal", "domains", "splits")}), flush=True)
        return summary
    finally:
        db.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tier", type=int, choices=(1, 2), default=2)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    parser.add_argument("--scale", type=float, default=1.0, help="Multiply the procedural plan")
    parser.add_argument("--skip-oshw", action="store_true")
    parser.add_argument("--goal", type=int, default=10000, help="Approved-example target reported in summary.json")
    parser.add_argument("--releases", type=int, nargs="*", default=[1000, 5000, 10000],
                        help="Release sizes to export once enough examples are approved")
    parser.add_argument("--plan", type=Path, help="JSON object overriding per-family procedural counts")
    parser.add_argument("--expansion-plan", type=Path, help="JSON object overriding expansion family counts")
    parser.add_argument("--expansion-scale", type=float, default=1.0, help="Multiply the expansion plan; 0 disables it")
    args = parser.parse_args(argv)
    if args.goal < 1 or any(r < 1 for r in args.releases):
        parser.error("--goal and --releases must be positive")
    run(args)


if __name__ == "__main__":
    main()

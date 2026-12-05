"""Reproducible candidate construction, quality gate and versioned ML export."""

import json
import os
import re
import tomllib
from collections import Counter
from pathlib import Path

from ..benchmark_data import file_sha, write_json
from .examples import Example, documentary, documents_by_source, numerical, tool_example
from .quality import Screening, canonical_hash, holdouts, partition, tokenizer_audit
from .semantic import semantic_audit

OUTPUTS = ("schema.json", "quality.json", "review_queue.jsonl", "train.jsonl", "validation.jsonl",
           "approved.jsonl", "tokenizer.json", "semantic.json", "train.tokens.jsonl", "validation.tokens.jsonl")
REVIEWS = {"review", "quarantine", "rejected"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def tokenizer_for_export():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from transformers import AutoTokenizer

    with Path("configs/electrobench.toml").open("rb") as stream:
        model = tomllib.load(stream)["models"]["post"]
    tokenizer = AutoTokenizer.from_pretrained(model["id"], revision=model["revision"], local_files_only=True)
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise ValueError("Export requires the official fast tokenizer and chat template")
    return tokenizer, model


def export_view(row):
    export = {"id": row["id"], "messages": row["messages"]}
    if row["tools"]:
        export["tools"] = row["tools"]
    return export


def build_release(root, output, registry, acquired):
    definitions = sorted(root.glob("recipes/*.jsonl"))
    extra = [root / "document_examples.jsonl", root / "tool_examples.jsonl"]
    selectors = {"document_examples.jsonl": "document", "tool_examples.jsonl": "tool"}
    document_data = documents_by_source(acquired, registry)
    bases, base_hashes = holdouts(root)
    checker = Screening(bases)
    tokenizer, model = tokenizer_for_export()
    accepted, queue = [], []
    ids, tokenized, recipes = set(), {}, {}
    for path in [*definitions, *extra]:
        kind = selectors.get(path.name, "numerical")
        for raw in read_jsonl(path):
            identifier = raw["id"]
            item = {"id": identifier, "input": path.relative_to(root).as_posix(), "recipe": raw}
            if identifier in ids:
                queue.append(dict(item, status="rejected", reason="Duplicate recipe ID"))
                continue
            ids.add(identifier)
            recipes[identifier] = item
            try:
                if kind == "document":
                    row = documentary(raw, document_data, registry)
                elif kind == "tool":
                    row = tool_example(raw, registry)
                else:
                    row = numerical(raw)
                for source in row["sources"]:
                    registry[source].authorize("training")
                prompt = row["messages"][0]["content"]
                hit = checker.inspect(prompt, row["origin_group"])
                if hit:
                    queue.append(dict(item, status="quarantine", reason=hit))
                    continue
                row["token_audit"], tokenized[identifier] = tokenizer_audit(tokenizer, row)
                check = Example.model_validate(row).model_dump(exclude_none=True)
                accepted.append(check)
                checker.rows.extend(Screening([{"id": "pilot/" + identifier, "prompt": prompt}]).rows)
            except PermissionError as error:
                queue.append(dict(item, status="quarantine", reason=str(error)))
            except LookupError as error:
                queue.append(dict(item, status="review", reason=str(error)))
            except (ValueError, SyntaxError, OverflowError) as error:
                state = "review" if "exceeds 1024" in str(error) else "rejected"
                queue.append(dict(item, status=state, reason=str(error)))
    semantic, blocked = semantic_audit(accepted, bases)
    decisions_path = root / "semantic_dispositions.json"
    decisions = {}
    for decision in json.loads(decisions_path.read_text(encoding="utf-8")):
        key = (decision["candidate"], decision["neighbor"])
        if key in decisions or decision["decision"] != "distinct" or not decision["reviewer"] or not decision["rationale"]:
            raise ValueError(f"Invalid semantic disposition: {key}")
        decisions[key] = decision
    pending = {}
    for match in semantic["pairs"]:
        key = (match["candidate"], match["neighbor"])
        if match["decision"] != "quarantine":
            match["review"] = decisions.get(key)
            if match["review"] is None:
                pending.setdefault(match["candidate"], match)
    for identifier, hit in pending.items():
        if identifier not in blocked:
            queue.append(dict(recipes[identifier], status="review",
                              reason=f"Semantic pair awaits review: {hit['neighbor']} ({hit['cosine']})"))
    for identifier, hit in blocked.items():
        queue.append(dict(recipes[identifier], status="quarantine",
                          reason=f"Semantic similarity: {hit['neighbor']} ({hit['cosine']})"))
    accepted = [row for row in accepted if row["id"] not in blocked and row["id"] not in pending]
    if not accepted:
        raise ValueError("Candidate gate approved zero examples")
    accepted = partition(sorted(accepted, key=lambda row: row["id"]))
    for row in accepted:
        row["sha256"] = canonical_hash(row)
    subsets = {key: [row for row in accepted if row["split"] == key] for key in ("train", "validation")}
    lengths = sorted(row["token_audit"]["tokens"] for row in accepted)
    status_counts = Counter(row["status"] for row in queue)
    report = {
        "candidates": len(accepted) + len(queue), "approved": len(accepted),
        "review": status_counts["review"], "quarantine": status_counts["quarantine"], "rejected": status_counts["rejected"],
        "by_domain": dict(Counter(row["domain"] for row in accepted)),
        "by_language": dict(Counter(row["language"] for row in accepted)),
        "by_task_type": dict(Counter(row["task_type"] for row in accepted)),
        "by_split": {key: len(rows) for key, rows in subsets.items()},
        "domain_split": {key: dict(Counter(row["domain"] for row in rows)) for key, rows in subsets.items()},
        "tokens": {"min": lengths[0], "median": (lengths[(len(lengths)-1)//2] + lengths[len(lengths)//2])/2,
                   "p95": lengths[((len(lengths) * 95 + 99)//100)-1], "max": lengths[-1],
                   "ceiling": 1024, "total": sum(lengths),
                   "assistant_supervised": sum(row["token_audit"]["supervised_tokens"] for row in accepted)},
        "holdout_counts": dict(Counter(row["id"].split("/")[0] for row in bases)),
        "source_status": dict(Counter(source.status for source in registry.values())),
        "semantic_pairs_reviewed": sum(bool(match.get("review")) for match in semantic["pairs"]),
        "sources_used": sorted({source for row in accepted for source in row["sources"]}),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "schema.json", Example.model_json_schema())
    write_json(output / "quality.json", report)
    write_json(output / "semantic.json", semantic)
    write_json(output / "tokenizer.json", {"model": model, "chat_template_sha256": canonical_hash(tokenizer.chat_template),
                                          "enable_thinking": False, "context_limit": 1024})
    write_jsonl(output / "approved.jsonl", accepted)
    write_jsonl(output / "review_queue.jsonl", queue)
    for split, rows in subsets.items():
        write_jsonl(output / f"{split}.jsonl", (export_view(row) for row in rows))
        write_jsonl(output / f"{split}.tokens.jsonl", (tokenized[row["id"]] for row in rows))
    inputs = [*definitions, *extra, root / "sources.json", root / "protected_families.json",
              root / "semantic_dispositions.json", root / "tools_catalog.json"]
    write_json(output / "manifest.json", {
        "version": "dataset-factory-v1", "inputs_sha256": {p.relative_to(root).as_posix(): file_sha(p) for p in inputs},
        "protected_sha256": base_hashes,
        "acquired_sha256": {key: data["source_sha256"] for key, data in document_data.items()},
        "pipeline_sha256": {p.name: file_sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "outputs_sha256": {name: file_sha(output / name) for name in OUTPUTS},
    })
    return validate_release(output, root)


def validate_release(root, source_root=None):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != "dataset-factory-v1" or manifest["outputs_sha256"] != {
        name: file_sha(root / name) for name in OUTPUTS
    }:
        raise ValueError("Release outputs do not match the versioned manifest")
    if source_root is not None:
        inputs = [*sorted(source_root.glob("recipes/*.jsonl")), *(source_root / name for name in (
            "document_examples.jsonl", "tool_examples.jsonl", "sources.json", "protected_families.json",
            "semantic_dispositions.json", "tools_catalog.json",
        ))]
        if manifest["inputs_sha256"] != {path.relative_to(source_root).as_posix(): file_sha(path) for path in inputs}:
            raise ValueError("Sources or recipes changed after release generation")
        _, protected = holdouts(source_root)
        if manifest["protected_sha256"] != protected:
            raise ValueError("Protected evaluation manifests changed")
    if json.loads((root / "schema.json").read_text(encoding="utf-8")) != Example.model_json_schema():
        raise ValueError("Release schema differs from the implementation")
    rows = read_jsonl(root / "approved.jsonl")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Release contains duplicate IDs")
    groups = {}
    for row in rows:
        Example.model_validate(row)
        signature = re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
        payload = {k: v for k, v in row.items() if k != "sha256"}
        if not signature or canonical_hash(payload) != row["sha256"] or row["validation_result"] != "approved":
            raise ValueError(f"Release contains an altered or non-approved example: {row['id']}")
        if groups.setdefault(row["origin_group"], row["split"]) != row["split"]:
            raise ValueError("Leakage between training and validation origin groups")
        if not 0 < row["token_audit"]["supervised_tokens"] <= row["token_audit"]["tokens"] <= 1024:
            raise ValueError("Invalid token audit in release")
    for split in ("train", "validation"):
        expected = [export_view(row) for row in rows if row["split"] == split]
        if read_jsonl(root / f"{split}.jsonl") != expected:
            raise ValueError(f"Training export does not match approved examples for {split}")
        audit_index = {row["id"]: row["token_audit"] for row in rows if row["split"] == split}
        token_rows = read_jsonl(root / f"{split}.tokens.jsonl")
        if [item["id"] for item in token_rows] != list(audit_index):
            raise ValueError(f"Token export ordering differs from approved rows for {split}")
        for item in token_rows:
            audit = audit_index[item["id"]]
            ids, labels = item["input_ids"], item["labels"]
            mask = [label == token for token, label in zip(ids, labels, strict=True)]
            if (len(ids) != audit["tokens"] or any(label not in (-100, token) for token, label in zip(ids, labels))
                or sum(mask) != audit["supervised_tokens"] or canonical_hash(ids) != audit["input_ids_sha256"]
                or canonical_hash(mask) != audit["loss_mask_sha256"]):
                raise ValueError(f"Token export differs from the verified loss mask for {item['id']}")
    queue = read_jsonl(root / "review_queue.jsonl")
    if any(item["status"] not in REVIEWS for item in queue):
        raise ValueError("Invalid queue state")
    report = json.loads((root / "quality.json").read_text(encoding="utf-8"))
    if report["approved"] != len(rows) or report["candidates"] != len(rows) + len(queue):
        raise ValueError("Quality report coverage mismatch")
    return report

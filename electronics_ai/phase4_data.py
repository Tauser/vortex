"""Prepare immutable Phase 4 inputs from the full, verified Forge v2.1 release."""

import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

from .benchmark_data import file_sha, write_json
from .factory import forge_audit, industrial_verify
from .factory.examples import ORIGINAL
from .factory.forge_procedural import LICENSE as FORGE_LICENSE
from .factory.forge import ALLOWLIST, check_forge_evidence
from .factory.ingest import sources
from .factory.pipeline import tokenizer_for_export
from .factory.quality import canonical_hash, holdouts, tokenizer_audit

FACTORY = Path("datasets/factory")
PILOT = FACTORY / "v1"
FORGE = FACTORY / "forge/oshw_sources.json"


def stratified(rows, seed):
    """Interleave proportional strata with one deterministic order for every prefix."""
    strata = defaultdict(list)
    for identifier, domain, difficulty, language, task, _, tokens, _ in rows:
        strata[domain, difficulty, language, task, tokens // 128].append(identifier)
    queue = []
    for key, group in strata.items():
        group.sort(key=lambda item: canonical_hash([seed, item]))
        heapq.heappush(queue, (0.5 / len(group), key, 0))
    result = []
    while queue:
        _, key, index = heapq.heappop(queue)
        group = strata[key]
        result.append(group[index])
        if index + 1 < len(group):
            heapq.heappush(queue, ((index + 1.5) / len(group), key, index + 1))
    return result


def summarize(rows):
    lengths = sorted(row[-2] for row in rows)
    return {
        "examples": len(rows), "families": len({r[5] for r in rows}),
        "tokens": sum(lengths), "supervised_tokens": sum(r[-1] for r in rows),
        "length": {key: lengths[round(p * (len(lengths) - 1))]
                   for key, p in (("min", 0), ("p50", .5), ("p95", .95), ("p99", .99), ("max", 1))},
        **{key: dict(sorted(Counter(r[i] for r in rows).items()))
           for i, key in enumerate(("id", "domain", "difficulty", "language", "task_type")) if i},
    }


def provenance(release, identity):
    registry = json.loads(FORGE.read_text(encoding="utf-8"))
    declared = {s["id"]: s for s in registry["sources"]}
    candidates = release.parent / "candidates"
    pins = json.loads(FORGE.with_name("oshw_pins.json").read_text(encoding="utf-8"))
    receipt_path = candidates / "oshw-report.json"
    report = json.loads(receipt_path.read_text(encoding="utf-8"))
    approved = set(identity["forge_approved_sources"])
    if (registry["purpose"] != "training" or report["registry_sha256"] != file_sha(FORGE)
            or approved != set(report["approved_sources"])):
        raise ValueError("Forge acquisition report does not match the source policy")
    receipts = {}
    for item in report["receipts"]:
        key = item["id"]
        if key not in approved:
            continue
        license_id = item["detected_spdx"]
        if (license_id not in ALLOWLIST or license_id != declared[key]["expected_spdx"]
                or item["repo"] != declared[key]["repo"] or item["commit"] != pins[key]):
            raise ValueError(f"Incompatible acquisition receipt: {key}")
        repo = candidates / "sources" / key
        if file_sha(repo / item["license_file"]) != item["license_sha256"]:
            raise ValueError(f"Acquired license hash differs: {key}")
        for project in item["projects"]:
            for artifact in project["artifacts"]:
                if (artifact["license"] != license_id or artifact["conflicting_statements"]
                        or file_sha(repo / artifact["path"]) != artifact["sha256"]
                        or file_sha(repo / artifact["license_file"]) != artifact["license_sha256"]):
                    raise ValueError(f"Incompatible artifact receipt: {key}")
        receipts[key] = item
    if receipts.keys() != approved:
        raise ValueError("Missing approved acquisition receipts")
    return receipts, file_sha(receipt_path)


def prepare(release, output, config):
    if output.exists():
        raise FileExistsError(output)
    policy = config["dataset"]
    path = release / "manifest.json"
    if file_sha(path) != policy["manifest_sha256"]:
        raise ValueError("This protocol requires the pinned full Forge v2.1 release")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    identity = manifest["identity"]
    if identity["tokenizer"] != config["model"] or identity["split_grouping"] != "topology-wl3-per-domain":
        raise ValueError("Unexpected tokenizer or grouping policy")
    verification = industrial_verify.verify(release)
    _, protected = holdouts(PILOT)
    if (protected != identity["protected"]
            or file_sha(FACTORY / "industrial/heldout_index.json") != identity["private_index_sha256"]
            or file_sha(FACTORY / "industrial/sources.json") != identity["source_catalog_sha256"]
            or file_sha(PILOT / "release/manifest.json") != identity["pilot_sha256"]):
        raise ValueError("Protected hashes or source catalog differ")
    receipts, receipt_sha = provenance(release, identity)
    pilot_sources = sources(PILOT / "sources.json")
    structural = forge_audit.audit(forge_audit.read(release))
    if not structural["passed"] or structural["rows"] != verification["count"]:
        raise ValueError("Forge separation audit failed")

    # Retokenize a stratified sample; verify() already checks each row across
    # JSONL/Parquet, the stored token and mask hashes, and sequence bounds.
    rows = {"train": [], "validation": []}
    counts = Counter()
    for row in forge_audit.read(release):
        for key in row["sources"]:
            if key in receipts:
                receipt = row["evidence"][0]
                if (receipt["repo"] != receipts[key]["repo"] or receipt["commit"] != receipts[key]["commit"]
                        or receipt["spdx"] != receipts[key]["detected_spdx"]
                        or receipt["license_sha256"] != receipts[key]["license_sha256"]
                        or not row["license"].startswith(receipt["spdx"] + "; atribuição: ")
                        or not row["license"].endswith("(commit " + receipt["commit"] + ")")):
                    raise ValueError(f"Row does not match the approved acquisition receipt: {key}")
                check_forge_evidence(row)
            else:
                source = pilot_sources[key]
                source.authorize("training")
                procedural = (
                    key == ORIGINAL and row["id"].startswith("forge-") and row["license"] == FORGE_LICENSE
                )
                if row["license"] != source.license and not procedural:
                    raise ValueError(f"Incompatible row license: {key}")
            counts[key, receipts[key]["detected_spdx"] if key in receipts else row["license"]] += 1
        token = row["token_audit"]
        rows[row["split"]].append(tuple(row[key] for key in (
            "id", "domain", "difficulty", "language", "task_type", "origin_group",
        )) + (token["tokens"], token["supervised_tokens"]))

    indexes = {key: stratified(group, config["training"]["seed"]) for key, group in rows.items()}
    by_id = {r[0]: r for group in rows.values() for r in group}
    checks = set()
    for key, ordered in indexes.items():
        checks.update(ordered[:policy["tokenizer_checks_per_split"]])
        checks.add(max(rows[key], key=lambda row: row[-2])[0])
        for task in {row[4] for row in rows[key]}:
            checks.add(next(identifier for identifier in ordered if by_id[identifier][4] == task))
    tokenizer, checkpoint = tokenizer_for_export()
    if checkpoint != identity["tokenizer"]:
        raise ValueError("Local export tokenizer differs from pinned revision")
    for row in forge_audit.read(release):
        if row["id"] in checks and tokenizer_audit(tokenizer, row)[0] != row["token_audit"]:
            raise ValueError(f"Native template or masks differ: {row['id']}")

    order = indexes["train"]
    sizes = config["experiments"]
    if list(sizes) != ["E1", "E2", "E3", "E4"] or not 0 < sizes["E1"] < sizes["E2"] < sizes["E3"] < sizes["E4"] == len(order):
        raise ValueError("Expected nested subsets ending in the complete train split")
    validation = indexes["validation"][:policy["validation_sample"]]
    output.mkdir(parents=True)
    for source, filename, selected in (
        ("train", "E1.tokens.jsonl", set(order[:sizes["E1"]])),
        ("validation", "development.tokens.jsonl", set(validation)),
    ):
        with ((release / f"{source}.tokens.jsonl").open(encoding="utf-8") as original,
              (output / filename).open("w", encoding="utf-8") as target):
            for line in original:
                if json.loads(line)["id"] in selected:
                    target.write(line)
    write_json(output / "subsets.json", {"ordered_train_ids": order, "sizes": sizes, "development_ids": validation})
    write_json(output / "audit.json", {
        "release": str(release.resolve()), "verification": verification, "structural": structural,
        "source_acquisition_sha256": receipt_sha, "protected": protected,
        "licenses": [{"source": source, "license": license_id, "examples": n}
                     for (source, license_id), n in sorted(counts.items())],
        "tokenizer": {**checkpoint, "template_sha256": canonical_hash(tokenizer.chat_template),
                      "native_tokenizer_checks": len(checks)},
        "splits": {key: summarize(group) for key, group in rows.items()},
        "experiments": {key: summarize([by_id[i] for i in order[:size]]) for key, size in sizes.items()},
        "development": summarize([by_id[i] for i in validation]),
        "prepared_sha256": {name: file_sha(output / name) for name in (
            "E1.tokens.jsonl", "development.tokens.jsonl", "subsets.json",
        )},
    })

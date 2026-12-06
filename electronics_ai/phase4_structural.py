"""Objective generation tests on held-back Forge circuit topologies."""

import argparse
import json
import re
import tomllib
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from .benchmark_data import file_sha
from .benchmark_report import summarize
from .benchmark_run import run
from .factory.forge_audit import read
from .factory.quality import canonical_hash


def question(row):
    prompt = row["messages"][0]["content"]
    evidence = row["evidence"][0]
    lang = row["language"]
    tolerance = None
    if row["subdomain"] == "forge-fault":
        fault = evidence["fault"]
        mode = {"open": ("aberto", "open"), "short": ("em curto", "shorted")}[fault["mode"]][lang == "en"]
        reference = f"{fault['component']} {mode}"
        constraint = ("Use apenas o identificador e o modo (aberto ou em curto)." if lang == "pt"
                      else "Use only the identifier and mode (open or shorted).")
        evaluator = "exact"
    elif row["subdomain"] == "forge-dc":
        found = re.search(r"(?:tensão do nó|voltage of node) (\w+) (?:em relação ao|with respect to) GND\?$", prompt)
        if not found:
            return None
        node = f"v({found[1]})"
        metric = next(item for item in evidence["metrics"] if item["metric"] == node)
        reference = f"{metric['ngspice']:.12g} V"
        tolerance = {"relative": .01, "absolute": .001}
        constraint = "Inclua a unidade." if lang == "pt" else "Include the unit."
        evaluator = "numeric"
    else:
        return None
    return {"id": row["id"], "prompt": prompt, "reference": reference, "constraints": constraint,
            "language": lang, "domain": row["domain"], "difficulty": row["difficulty"], "evaluator": evaluator,
            "tolerance": tolerance, "insufficient": False, "critical_errors": []}


def select(release):
    strata = defaultdict(list)
    for row in read(release):
        if (row["split"] != "validation" or row["subdomain"] not in ("forge-fault", "forge-dc")
                or not row["origin_group"].startswith("forge-topo-")):
            continue
        if item := question(row):
            strata[row["subdomain"], row["language"]].append((row["origin_group"], item))
    result, seen = [], set()
    for key, entries in sorted(strata.items()):
        entries.sort(key=lambda pair: canonical_hash([3407, pair[1]["id"]]))
        selected = 0
        for family, item in entries:
            if family not in seen:
                seen.add(family)
                result.append(item)
                selected += 1
            if selected == 8:
                break
        if selected != 8:
            raise ValueError(f"Insufficient distinct validation topologies in {key}")
    if len(result) != 32:
        raise ValueError("Expected 32 structural development cases")
    return result


def verified_questions(audit_path):
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    release = Path(audit["release"])
    manifest = release / "manifest.json"
    if (file_sha(manifest) != audit["verification"]["manifest_sha256"] or not audit["structural"]["passed"]
            or file_sha(release / "approved.jsonl") != json.loads(manifest.read_text())["files_sha256"]["approved.jsonl"]):
        raise ValueError("Release no longer matches the audited structural separation")
    questions = select(release)
    digest = canonical_hash({"release": file_sha(manifest), "questions": questions, "selector": file_sha(Path(__file__))})
    return questions, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    questions, digest = verified_questions(args.audit)
    args.split = "development"
    cfg = tomllib.loads(Path("configs/electrobench.toml").read_text())
    generation = {**cfg["generation"], "context": 1024}
    results = run(args, questions, digest, cfg["models"]["post"], generation)
    summarize(args.output, questions, results)


if __name__ == "__main__":
    main()

"""VORTEX Forge · release audit of family diversity and train/validation separation.

Reads a release ``approved.jsonl`` (read-only) and reports, per split key, whether any
group appears in both train and validation:

- family:   ``origin_group`` (the unit used by the industrial splitter);
- project:  open-hardware repository and schematic sheet (from the evidence receipt);
- topology: Weisfeiler-Lehman hash of the SPICE netlist (evidence or spice_simulate call),
            per domain, invariant to node names and component values;
- template: the prompt with numbers, identifiers and node names masked, per subdomain.

Template sharing across splits is expected for procedural families (the model must
generalise across instances of the same task); it is reported, not treated as a leak.
Family, project and topology sharing are leaks and fail the audit.

    .venv/bin/python -m electronics_ai.factory.forge_audit runs/forge-v2.1/release-50000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

PINS = {"R": 2, "C": 2, "L": 2, "V": 2, "I": 2, "D": 2, "Q": 3, "J": 3, "M": 4, "E": 4, "G": 4, "F": 2, "H": 2, "B": 2}
GROUND = {"0", "gnd"}


def wl_topology(netlist: str, rounds: int = 3):
    """Isomorphism-invariant (up to WL) hash of a SPICE netlist without values or names."""
    elements = []
    for line in netlist.splitlines():
        tokens = line.split()
        if not tokens or tokens[0][0] in "*.+" or tokens[0][0].upper() not in PINS:
            continue
        kind = tokens[0][0].upper()
        nodes = tokens[1:1 + PINS[kind]]
        if len(nodes) == PINS[kind]:
            elements.append((kind, nodes))
    if not elements:
        return None
    nodes = sorted({n for _, ns in elements for n in ns})
    label = {f"n:{n}": ("GND" if n.lower() in GROUND else "N") for n in nodes}
    edges = defaultdict(list)
    for i, (kind, ns) in enumerate(elements):
        label[f"e:{i}"] = kind
        for pin, n in enumerate(ns):
            edges[f"e:{i}"].append((pin, f"n:{n}"))
            edges[f"n:{n}"].append((pin, f"e:{i}"))
    for _ in range(rounds):
        label = {v: hashlib.sha256((label[v] + "|" + ",".join(sorted(f"{p}:{label[u]}" for p, u in edges[v])))
                                   .encode()).hexdigest()[:16] for v in label}
    return hashlib.sha256(json.dumps(sorted(label.values())).encode()).hexdigest()[:20]


MASKS = (
    (re.compile(r"\"[^\"\n]*\""), "\"NET\""),
    (re.compile(r"\b[A-Z]{1,3}\d+[A-Za-z]?\b"), "REF"),
    (re.compile(r"[-+]?\d+(?:[.,]\d+)?(?:e[-+]?\d+)?"), "#"),
    (re.compile(r"\b[a-z]\b"), "n"),
    (re.compile(r"\b(?:0x[0-9A-Fa-f]+|[01]{4,})\b"), "BITS"),
)


def template(row):
    prompt = row["messages"][0]["content"]
    last = [s for s in re.split(r"(?<=[.?!])\s+", prompt.strip()) if s][-1]
    for pattern, repl in MASKS:
        last = pattern.sub(repl, last)
    return f"{row.get('subdomain')}::{' '.join(last.split())[:160]}"


def project_key(row):
    evidence = (row.get("evidence") or [{}])[0]
    if isinstance(evidence, dict) and evidence.get("schematic"):
        return f"{row['sources'][0]}:{evidence['schematic']}", row["sources"][0]
    return None, None


def row_netlist(row):
    """SPICE netlist behind a row: the evidence netlist or the netlist passed to spice_simulate."""
    evidence = (row.get("evidence") or [{}])[0]
    if isinstance(evidence, dict) and evidence.get("netlist"):
        return evidence["netlist"]
    for message in row.get("messages", []):
        for call in message.get("tool_calls") or []:
            arguments = call.get("function", {}).get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    continue
            if isinstance(arguments, dict) and isinstance(arguments.get("netlist"), str):
                return arguments["netlist"]
    return None


def topology_key(row):
    netlist = row_netlist(row)
    return wl_topology(netlist) if netlist else None


def topology_group(row):
    """Split group shared by every row of one domain whose circuit has the same topology."""
    topo = topology_key(row)
    return f"forge-topo-{row['domain']}-{topo}" if topo else None


def entropy(counts):
    total = sum(counts)
    if total == 0 or len(counts) < 2:
        return 0.0
    return -sum(c / total * math.log(c / total) for c in counts) / math.log(len(counts))


def audit(rows):
    keys = {"family": defaultdict(Counter), "project": defaultdict(Counter), "repository": defaultdict(Counter),
            "topology": defaultdict(Counter), "template": defaultdict(Counter)}
    per_sub = defaultdict(Counter)
    domains = defaultdict(lambda: {"examples": 0, "families": set(), "subdomains": Counter()})
    covered = Counter()
    for row in rows:
        split = row["split"]
        keys["family"][row["origin_group"]][split] += 1
        project, repo = project_key(row)
        if project:
            keys["project"][project][split] += 1
            keys["repository"][repo][split] += 1
            covered["project"] += 1
        topo = topology_key(row)
        if topo:
            keys["topology"][f"{row['domain']}:{topo}"][split] += 1
            covered["topology"] += 1
        keys["template"][template(row)][split] += 1
        per_sub[row.get("subdomain")][row["origin_group"]] += 1
        d = domains[row["domain"]]
        d["examples"] += 1
        d["families"].add(row["origin_group"])
        d["subdomains"][row.get("subdomain")] += 1
    separation = {}
    for name, groups in keys.items():
        crossing = {k: dict(v) for k, v in groups.items() if v.get("train") and v.get("validation")}
        validation = sum(v.get("validation", 0) for v in groups.values())
        exposed = sum(v["validation"] for v in crossing.values())
        separation[name] = {"groups": len(groups), "crossing_groups": len(crossing),
                            "validation_examples_in_crossing_groups": exposed,
                            "validation_exposure": round(exposed / validation, 4) if validation else 0.0,
                            "examples": dict(sorted(crossing.items(), key=lambda kv: -sum(kv[1].values()))[:5])}
    diversity = {}
    for sub, fam in sorted(per_sub.items(), key=lambda kv: str(kv[0])):
        sizes = list(fam.values())
        diversity[str(sub)] = {"examples": sum(sizes), "families": len(sizes), "max_per_family": max(sizes),
                               "top_family_share": round(max(sizes) / sum(sizes), 4),
                               "family_entropy": round(entropy(sizes), 4)}
    leaks = [k for k in ("family", "project", "repository", "topology") if separation[k]["crossing_groups"]]
    return {"rows": sum(d["examples"] for d in domains.values()),
            "coverage": {"project_key": covered["project"], "topology_key": covered["topology"]},
            "separation": separation, "leaks": leaks, "passed": not leaks,
            "domains": {k: {"examples": v["examples"], "families": len(v["families"]),
                            "subdomains": len(v["subdomains"])} for k, v in sorted(domains.items())},
            "subdomains": diversity}


def read(path: Path):
    source = path / "approved.jsonl" if path.is_dir() else path
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("release", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = audit(read(args.release))
    output = args.output or (args.release.parent / f"{args.release.name}-audit.json")
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"rows": report["rows"], "passed": report["passed"], "leaks": report["leaks"],
                      **{k: v["crossing_groups"] for k, v in report["separation"].items()}}))
    return report


if __name__ == "__main__":
    main()

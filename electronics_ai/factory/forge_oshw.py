"""VORTEX Forge · importer of real open-hardware KiCad projects.

For every registered repository the importer
1. resolves and records an immutable commit, fetching only schematic/project/license files;
2. detects the root license and admits the source only if it equals the expected,
   allowlisted SPDX id (otherwise the source stays in quarantine);
3. exports the netlist with kicad-cli and cross-checks references/values against an
   independent parser of the .kicad_sch files;
4. emits attributed connectivity questions whose answers come from the netlist.

Downloaded repositories are treated as untrusted data: they are parsed as text and
passed to kicad-cli only; nothing from them is executed or imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from .examples import kickoff

SPARSE = ("LICENSE*", "COPYING*", "/README*", "/.gitmodules", "*.kicad_sch", "*.kicad_pro")
CONFLICTS = re.compile(r"(?i)\b(CC[ -]?BY[ -]?(?:NC|SA|ND)|non[- ]?commercial|CERN[- ]OHL[- ]?[SW]|[AL]?GPL|all rights reserved|proprietary|confidential|do not distribute)\b")
REGISTRY = Path("datasets/factory/forge/oshw_sources.json")
PINNED = Path("datasets/factory/forge/oshw_pins.json")
KICAD = os.environ.get("VORTEX_KICAD_CLI", "/mnt/c/Program Files/KiCad/9.0/bin/kicad-cli.exe")
TOKEN = re.compile(r'\(|\)|"(?:\\.|[^"\\])*"|[^\s()]+')
LICENSE_MARKERS = (
    ("Apache-2.0", ("apache license", "version 2.0")),
    ("CERN-OHL-P-2.0", ("cern open hardware licence version 2 - permissive",)),
    ("CC-BY-4.0", ("attribution 4.0 international",)),
    ("CC0-1.0", ("cc0 1.0 universal",)),
    ("MIT", ("permission is hereby granted, free of charge",)),
    ("BSD-3-Clause", ("redistribution and use in source and binary forms", "neither the name")),
    ("BSD-2-Clause", ("redistribution and use in source and binary forms",)),
)


def sexpr(text):
    stack, current = [], []
    for token in TOKEN.findall(text):
        if token == "(":
            stack.append(current)
            current = []
        elif token == ")":
            done, current = current, stack.pop()
            current.append(done)
        else:
            current.append(token[1:-1].replace('\\"', '"') if token.startswith('"') else token)
    return current[0] if current else []


def children(node, name):
    return [c for c in node[1:] if isinstance(c, list) and c and c[0] == name]


def child_value(node, name, default=None):
    found = children(node, name)
    return found[0][1] if found and len(found[0]) > 1 else default


def detect_license(root: Path):
    for path in sorted(root.glob("LICENSE*")) + sorted(root.glob("COPYING*")):
        text = " ".join(path.read_text(encoding="utf-8", errors="replace").lower().split())
        for spdx, markers in LICENSE_MARKERS:
            if all(m in text for m in markers):
                return spdx, path.name, hashlib.sha256(path.read_bytes()).hexdigest()
        return None, path.name, hashlib.sha256(path.read_bytes()).hexdigest()
    return None, None, None


def git(*args, cwd=None, timeout=300):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=True).stdout


def fetch(source, target: Path, pinned=None):
    """Sparse, blob-filtered fetch of one commit (schematics, projects and license only)."""
    if not (target / ".git").is_dir():
        target.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=target)
        git("remote", "add", "origin", source["repo"], cwd=target)
        git("config", "core.sparseCheckout", "true", cwd=target)
    git("sparse-checkout", "set", "--no-cone", *SPARSE, cwd=target)
    commit = pinned or git("ls-remote", source["repo"], "HEAD", timeout=60).split()[0]
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit, cwd=target, timeout=900)
    git("checkout", "-q", "--force", commit, cwd=target, timeout=900)
    return commit


def windows_path(path):
    return subprocess.run(["wslpath", "-w", str(path)], check=True, capture_output=True, text=True, timeout=10).stdout.strip()


def export_netlist(schematic: Path, output: Path):
    run = subprocess.run([KICAD, "sch", "export", "netlist", "--format", "kicadsexpr",
                          "--output", windows_path(output), windows_path(schematic)],
                         capture_output=True, text=True, timeout=300)
    if run.returncode or not output.is_file():
        raise RuntimeError(f"kicad-cli netlist export failed ({run.returncode}): {(run.stdout + run.stderr)[-300:]}")
    version = subprocess.run([KICAD, "version"], capture_output=True, text=True, timeout=60).stdout.strip()
    return version


def parse_netlist(path: Path):
    tree = sexpr(path.read_text(encoding="utf-8", errors="replace"))
    comps = {}
    for comp in children(children(tree, "components")[0], "comp"):
        ref = child_value(comp, "ref")
        lib = children(comp, "libsource")
        comps[ref] = {"value": child_value(comp, "value", ""), "footprint": child_value(comp, "footprint", ""),
                      "part": child_value(lib[0], "part", "") if lib else ""}
    nets = []
    for net in children(children(tree, "nets")[0], "net"):
        nodes = [{"ref": child_value(n, "ref"), "pin": child_value(n, "pin"),
                  "function": child_value(n, "pinfunction", "")} for n in children(net, "node")]
        nets.append({"name": child_value(net, "name"), "nodes": nodes})
    return comps, nets


def parse_schematics(root: Path):
    """Independent reading of symbol references and values straight from .kicad_sch files."""
    found = {}
    for path in root.rglob("*.kicad_sch"):
        tree = sexpr(path.read_text(encoding="utf-8", errors="replace"))
        for symbol in children(tree, "symbol"):
            props = {p[1]: p[2] for p in children(symbol, "property") if len(p) > 2}
            refs = [r[1] for inst in children(symbol, "instances") for proj in children(inst, "project")
                    for pth in children(proj, "path") for r in children(pth, "reference")]
            for ref in refs or [props.get("Reference")]:
                if ref and not ref.startswith("#"):
                    found.setdefault(ref, set()).add(props.get("Value", ""))
    return found


def roots(repo: Path):
    for project in sorted(repo.rglob("*.kicad_pro")):
        sch = project.with_suffix(".kicad_sch")
        if sch.is_file():
            yield sch


def named(net):
    name = net["name"] or ""
    return name and not name.startswith(("Net-(", "unconnected-", "/Net-(")) and not re.match(r"^/?N\$\d+$", name)


def pin_text(node, lang):
    word = "pino" if lang == "pt" else "pin"
    return f"{node['ref']} {word} {node['pin']}" + (f" ({node['function']})" if node["function"] else "")


def sheet_files(root_sch: Path):
    """Root schematic plus every hierarchical sheet it references (recursively)."""
    seen, queue = [], [root_sch]
    while queue:
        path = queue.pop()
        if path in seen or not path.is_file():
            continue
        seen.append(path)
        tree = sexpr(path.read_text(encoding="utf-8", errors="replace"))
        for sheet in children(tree, "sheet"):
            props = {q[1]: q[2] for q in children(sheet, "property") if len(q) > 2}
            name = props.get("Sheetfile") or props.get("Sheet file")
            if name:
                queue.append((path.parent / name).resolve())
    return seen


def governing_license(path: Path, repo: Path):
    folder = path.parent
    while True:
        spdx, name, digest = detect_license(folder)
        if name:
            return spdx, str((folder / name).relative_to(repo)), digest
        if folder == repo or repo not in folder.parents:
            return None, None, None
        folder = folder.parent


def submodule_paths(repo: Path):
    modules = repo / ".gitmodules"
    if not modules.is_file():
        return []
    return [repo / m for m in re.findall(r"(?m)^\s*path\s*=\s*(.+?)\s*$", modules.read_text(errors="replace"))]


def audit_artifacts(repo: Path, root_sch: Path, expected: str):
    """License verification for every file that feeds the netlist, not only the repository root."""
    artifacts, problems = [], []
    subs = submodule_paths(repo)
    files = sheet_files(root_sch.resolve())
    project = root_sch.with_suffix(".kicad_pro")
    for path in files + ([project] if project.is_file() else []):
        path = path.resolve()
        if repo.resolve() not in path.parents:
            problems.append(f"{path.name}: outside repository")
            continue
        spdx, license_file, digest = governing_license(path, repo.resolve())
        text = path.read_text(encoding="utf-8", errors="replace")
        statements = sorted({m.group(0) for m in CONFLICTS.finditer(" ".join(
            q for q in re.findall(r'\((?:comment|company|property)\s+[^)]*\)', text)))})
        entry = {"path": str(path.relative_to(repo.resolve())), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                 "license": spdx, "license_file": license_file, "license_sha256": digest, "conflicting_statements": statements}
        if any(sub.resolve() in path.parents for sub in subs):
            problems.append(f"{entry['path']}: inside a git submodule")
        if spdx != expected:
            problems.append(f"{entry['path']}: governing license {spdx or 'unknown'} != {expected}")
        if statements:
            problems.append(f"{entry['path']}: conflicting statements {statements}")
        artifacts.append(entry)
    readme = sorted(repo.glob("README*"))
    if readme:
        lines = [l for l in readme[0].read_text(encoding="utf-8", errors="replace").splitlines() if re.search(r"(?i)licen[cs]", l)]
        hits = sorted({m.group(0) for l in lines for m in CONFLICTS.finditer(l)})
        if hits:
            problems.append(f"README license statement mentions {hits}")
    return artifacts, problems


POWER = re.compile(r"(?i)^/?(\+?\d+V\d*|\+?\d*V\d+|V(CC|DD|BAT|BUS|IN|SYS)\w*|\+\w+|\w*_?(3V3|1V8|5V0?|12V|1V2|0V9|2V5)\w*)$")
GROUND = re.compile(r"(?i)^/?(A|D|P)?(GND|VSS)\w*$")
PASSIVE = ("R", "C", "L", "FB")
LINE = re.compile(r'^"([^"]+)": (.*)$')


def is_passive(ref):
    head = re.match(r"[A-Z]+", ref or "")
    return bool(head) and head.group(0) in PASSIVE


def excerpt(ic, comps, by_ref, nets_by_name, limit=6):
    """Self-contained netlist context around one IC: its pins, their nets and neighbours."""
    lines_nets, shown = [], {ic}
    for node, net in sorted(by_ref[ic], key=lambda e: (len(e[0]["pin"]), e[0]["pin"])):
        others = [n for n in nets_by_name[net] if n["ref"] != ic]
        head = others[:limit]
        shown.update(n["ref"] for n in head)
        ic_pins = [n for n in nets_by_name[net] if n["ref"] == ic]
        nodes = [f"{n['ref']}.{n['pin']}" + (f"({n['function']})" if n["function"] else "") for n in ic_pins + head]
        extra = len(others) - len(head)
        lines_nets.append((net, ", ".join(nodes) + (f", +{extra}" if extra else "")))
    seen, nets_lines = set(), []
    for net, text in lines_nets:
        if net not in seen:
            seen.add(net)
            nets_lines.append(f'"{net}": {text}')
    parts = [f"{r} {comps.get(r, {}).get('value', '?')}" for r in sorted(shown)]
    return "Componentes/Components: " + "; ".join(parts) + "\n" + "\n".join(nets_lines)


def parse_excerpt(text):
    """Independent re-reading of the excerpt text (second implementation for the answers)."""
    head, *rows = text.split("\n")
    values = dict(item.split(" ", 1) for item in head.split(": ", 1)[1].split("; "))
    nets = {}
    for row in rows:
        match = LINE.match(row)
        if not match:
            raise ValueError(f"Unparseable excerpt line: {row[:60]}")
        name, body = match.groups()
        nodes = []
        for item in body.split(", "):
            if item.startswith("+"):
                continue
            ref_pin = item.split("(", 1)[0]
            ref, pin = ref_pin.rsplit(".", 1)
            nodes.append((ref, pin))
        nets[name] = nodes
    return values, nets


def answers_from(ic, values, nets):
    pinout = sorted(((pin, net) for net, nodes in nets.items() for ref, pin in nodes if ref == ic),
                    key=lambda x: (len(x[0]), x[0]))
    two_ends = defaultdict(list)
    for net, nodes in nets.items():
        for ref, pin in nodes:
            if ref != ic and is_passive(ref):
                two_ends[ref].append(net)
    attached = sorted((ref, tuple(sorted(set(ns)))) for ref, ns in two_ends.items())
    ic_nets = {net for _, net in pinout}
    decoupling = sorted(ref for ref, ns in attached if ref.startswith("C") and len(ns) == 2
                        and any(n in ic_nets and POWER.match(n) for n in ns) and any(GROUND.match(n) for n in ns))
    pullups = sorted((ref, ns) for ref, ns in attached if ref.startswith("R") and len(ns) == 2
                     and sum(bool(POWER.match(n)) for n in ns) == 1
                     and any(n in ic_nets and not POWER.match(n) and not GROUND.match(n) for n in ns))
    return {"pinout": pinout, "attached": attached, "decoupling": decoupling, "pullups": pullups}


def render(kind, ic, ans, values, lang):
    pt = lang == "pt"
    if kind == "pinout":
        return "; ".join(f"{'pino' if pt else 'pin'} {pin} → {net}" for pin, net in ans["pinout"])
    if kind == "attached":
        return "; ".join(f"{ref} ({values.get(ref, '?')}) {'entre' if pt else 'between'} " +
                         (f" {'e' if pt else 'and'} ".join(ns) if len(ns) > 1 else ns[0]) for ref, ns in ans["attached"])
    if kind == "decoupling":
        return ", ".join(f"{ref} ({values.get(ref, '?')})" for ref in ans["decoupling"])
    return "; ".join(f"{ref} ({values.get(ref, '?')}): {[n for n in ns if not POWER.match(n)][0]} → "
                     f"{[n for n in ns if POWER.match(n)][0]}" for ref, ns in ans["pullups"])


QUESTIONS = {
    "pinout": ("Com base apenas neste trecho, a que rede está ligado cada pino de {ic}?",
               "Using only this excerpt, which net is each pin of {ic} connected to?"),
    "attached": ("Com base apenas neste trecho, quais componentes passivos se ligam às redes de {ic} e entre quais redes cada um está?",
                 "Using only this excerpt, which passive components touch the nets of {ic}, and between which nets is each one?"),
    "decoupling": ("Com base apenas neste trecho, quais capacitores desacoplam alimentações de {ic} (de uma rede de alimentação do CI para o terra)?",
                   "Using only this excerpt, which capacitors decouple supplies of {ic} (from one of its supply nets to ground)?"),
    "pullups": ("Com base apenas neste trecho, quais resistores puxam sinais de {ic} para um trilho de alimentação, e de qual sinal para qual trilho?",
                "Using only this excerpt, which resistors pull signals of {ic} up to a supply rail, from which signal to which rail?"),
}


E5_BUDGET = 500  # multilingual-e5-small accepts 512 tokens including "query: " and specials; keep a margin
NEIGHBOUR_LIMITS = (6, 4, 3, 2, 1, 0)
_E5 = None


def e5_tokens(text):
    """Exact token count of the screening input as the pinned E5 encoder will see it."""
    global _E5
    if _E5 is None:
        from transformers import AutoTokenizer

        from .semantic import ENCODER
        _E5 = AutoTokenizer.from_pretrained(ENCODER["id"], revision=ENCODER["revision"],
                                            local_files_only=True, trust_remote_code=False)
    return len(_E5("query: " + text)["input_ids"])


def header_for(owner_repo, project, commit, spdx, ic, value, lang):
    if lang == "pt":
        return (f"Trecho de netlist KiCad do projeto aberto {owner_repo} (folha {project}, commit {commit[:12]}, {spdx}), "
                f"centrado em {ic} ({value}). Formato: \"rede\": REF.pino(função); '+N' indica nós omitidos.\n")
    return (f"KiCad netlist excerpt from the open hardware project {owner_repo} (sheet {project}, commit {commit[:12]}, {spdx}), "
            f"centred on {ic} ({value}). Format: \"net\": REF.pin(function); '+N' marks omitted nodes.\n")


def fitted_excerpt(ic, comps, by_ref, nets_by_name, header, questions, measure, budget):
    """Largest excerpt whose every prompt fits the E5 budget, measured with the real tokenizer.

    Returns (limit, context, values, parsed, answers) or None if even the IC pins alone do not fit."""
    for limit in NEIGHBOUR_LIMITS:
        context = excerpt(ic, comps, by_ref, nets_by_name, limit=limit)
        try:
            values, parsed = parse_excerpt(context)
        except ValueError:
            return None
        ans = answers_from(ic, values, parsed)
        kinds = [k for k in questions if ans[k]]
        if kinds and max(measure(header + context + "\n" + questions[k]) for k in kinds) <= budget:
            return limit, context, values, parsed, ans
    return None


def candidates_for(source, commit, spdx, sch, comps, nets, receipt, start, measure=None, budget=E5_BUDGET, stats=None):
    measure = measure or e5_tokens
    stats = stats if stats is not None else {}
    owner_repo = "/".join(source["repo"].rstrip("/").split("/")[-2:])
    project = sch.stem
    cite = f"{owner_repo} @ {commit[:12]}, {spdx}"
    base = {"sources": [source["id"]], "license": f"{spdx}; atribuição: {owner_repo} (commit {commit})",
            "validation_method": "kicad-cli-netlist-context-with-independent-reparse"}
    by_ref, nets_by_name = defaultdict(list), {}
    for net in nets:
        nets_by_name[net["name"]] = net["nodes"]
        for node in net["nodes"]:
            by_ref[node["ref"]].append((node, net["name"]))
    out, n = [], start
    for ic in sorted(by_ref):
        if not re.match(r"^(U|IC)\d", ic) or not 3 <= len(by_ref[ic]) <= 32:
            continue
        if any(not net or '"' in net for _, net in by_ref[ic]):
            continue  # net names that would make the quoted excerpt ambiguous
        lang = "pt" if int(hashlib.sha256(f"{source['id']}{ic}".encode()).hexdigest(), 16) % 2 else "en"
        header = header_for(owner_repo, project, commit, spdx, ic, comps.get(ic, {}).get("value", "?"), lang)
        questions = {k: QUESTIONS[k][0 if lang == "pt" else 1].format(ic=ic) for k in QUESTIONS}
        fitted = fitted_excerpt(ic, comps, by_ref, nets_by_name, header, questions, measure, budget)
        if fitted is None:
            stats["ic_over_e5_budget"] = stats.get("ic_over_e5_budget", 0) + 1
            continue
        limit, context, values, parsed, ans = fitted
        stats[f"neighbour_limit_{limit}"] = stats.get(f"neighbour_limit_{limit}", 0) + 1
        # First implementation: the structured netlist restricted to the shown nodes.
        direct = sorted(((node["pin"], net) for node, net in by_ref[ic]), key=lambda x: (len(x[0]), x[0]))
        if direct != ans["pinout"]:
            raise ValueError(f"Excerpt re-parse disagrees with netlist for {ic}")
        for kind in ("pinout", "attached", "decoupling", "pullups"):
            if not ans[kind]:
                continue
            body = render(kind, ic, ans, values, lang)
            question = questions[kind]
            answer = (("Lendo o trecho: " if lang == "pt" else "Reading the excerpt: ") + body +
                      (f". Fonte: {cite}." if lang == "pt" else f". Source: {cite}."))
            identifier = f"forge-oshw-{n:06d}"
            n += 1
            row = kickoff(identifier, "pcb", lang, "intermediate", "calculation", header + context + "\n" + question,
                          answer, [source["id"]], source["id"])
            row.update(base, subdomain=f"oshw-{kind}", assumptions=[
                "Resposta restrita ao trecho fornecido; conectividade lógica do esquemático." if lang == "pt"
                else "Answer restricted to the given excerpt; logical schematic connectivity."],
                evidence=[{**receipt, "question": kind, "target": ic,
                           "context_sha256": hashlib.sha256(context.encode()).hexdigest(),
                           "neighbour_limit": limit, "e5_budget": budget}],
                industrial_signature=hashlib.sha256(json.dumps([source["id"], project, kind, ic]).encode()).hexdigest())
            out.append(row)
    return out, n


def run(output: Path, only=None, min_crosscheck=0.95):
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    pins_path = output / "oshw-pins.json"
    source_pins = pins_path if pins_path.exists() else PINNED
    pins = json.loads(source_pins.read_text()) if source_pins.exists() else {}
    receipts, rows, n = [], [], 0
    for source in registry["sources"]:
        if only and source["id"] not in only:
            continue
        record = {"id": source["id"], "repo": source["repo"], "expected_spdx": source["expected_spdx"]}
        try:
            repo_dir = output / "sources" / source["id"]
            commit = fetch(source, repo_dir, pins.get(source["id"]))
            pins[source["id"]] = commit
            spdx, license_file, license_sha = detect_license(repo_dir)
            record.update(commit=commit, detected_spdx=spdx, license_file=license_file, license_sha256=license_sha)
            if spdx != source["expected_spdx"] or spdx not in registry["allowlist"]:
                record["status"] = "quarantine: license not verified"
                receipts.append(record)
                continue
            record["projects"] = []
            for sch in roots(repo_dir):
                netfile = output / "netlists" / source["id"] / (sch.stem + ".net")
                netfile.parent.mkdir(parents=True, exist_ok=True)
                project = {"root": str(sch.relative_to(repo_dir))}
                try:
                    artifacts, problems = audit_artifacts(repo_dir, sch, source["expected_spdx"])
                    project["artifacts"] = artifacts
                    if problems:
                        project["status"] = "quarantine: " + "; ".join(problems)[:400]
                        record["projects"].append(project)
                        continue
                    version = export_netlist(sch, netfile)
                    comps, nets = parse_netlist(netfile)
                    independent = parse_schematics(sch.parent)
                    common = [r for r in comps if r in independent]
                    agree = sum(comps[r]["value"] in independent[r] for r in common)
                    ratio = agree / len(comps) if comps else 0.0
                    project.update(components=len(comps), nets=len(nets), crosscheck=round(ratio, 4),
                                   kicad_cli=version)
                    if ratio < min_crosscheck:
                        project["status"] = "quarantine: schematic/netlist cross-check below threshold"
                    else:
                        receipt = {"repo": source["repo"], "commit": commit, "spdx": spdx, "license_sha256": license_sha,
                                   "schematic": project["root"], "netlist_sha256": hashlib.sha256(netfile.read_bytes()).hexdigest(),
                                   "kicad_cli": version, "crosscheck_ref_value_agreement": round(ratio, 4),
                                   "artifacts": [{k: a[k] for k in ("path", "sha256", "license", "license_sha256")} for a in artifacts]}
                        sizing = {}
                        made, n = candidates_for(source, commit, spdx, sch, comps, nets, receipt, n, stats=sizing)
                        rows += made
                        project.update(status="approved", examples=len(made), e5_sizing=sizing)
                except (RuntimeError, IndexError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
                    project["status"] = f"error: {str(error)[:200]}"
                record["projects"].append(project)
            record["status"] = "approved" if any(p.get("status") == "approved" for p in record["projects"]) else "no usable project"
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, IndexError) as error:
            record["status"] = f"unavailable: {type(error).__name__}"
        receipts.append(record)
        print(json.dumps({k: record.get(k) for k in ("id", "status", "commit", "detected_spdx")}), flush=True)
    pins_path.write_text(json.dumps(pins, indent=2))
    with (output / "oshw.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    approved = sorted({r["id"] for r in receipts if r.get("status") == "approved"})
    report = {"registry_sha256": hashlib.sha256(REGISTRY.read_bytes()).hexdigest(), "examples": len(rows),
              "e5_budget": E5_BUDGET,
              "approved_sources": approved, "receipts": receipts}
    (output / "oshw-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    report = run(args.output, args.only)
    print(json.dumps({"examples": report["examples"], "approved_sources": report["approved_sources"]}))


if __name__ == "__main__":
    main()

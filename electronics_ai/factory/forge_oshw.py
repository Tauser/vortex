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
        git("sparse-checkout", "set", "--no-cone", "/LICENSE*", "/COPYING*", "*.kicad_sch", "*.kicad_pro", cwd=target)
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


def candidates_for(source, commit, spdx, sch, comps, nets, receipt, start):
    owner_repo = "/".join(source["repo"].rstrip("/").split("/")[-2:])
    project = sch.stem
    cite = f"{owner_repo} @ {commit[:12]}, {spdx}"
    base = {"sources": [source["id"]], "license": f"{spdx}; atribuição: {owner_repo} (commit {commit})",
            "validation_method": "kicad-cli-netlist-with-schematic-crosscheck"}
    rows, n = [], start
    by_ref = defaultdict(list)
    for net in nets:
        for node in net["nodes"]:
            by_ref[node["ref"]].append((node, net["name"]))
    for net in nets:
        if not named(net) or not 2 <= len(net["nodes"]) <= 10:
            continue
        lang = "pt" if int(hashlib.sha256(net["name"].encode()).hexdigest(), 16) % 2 else "en"
        members = "; ".join(pin_text(node, lang) for node in sorted(net["nodes"], key=lambda x: (x["ref"], x["pin"])))
        if lang == "pt":
            prompt = (f"No esquemático KiCad do projeto aberto {owner_repo} (folha raiz {project}, commit {commit[:12]}, "
                      f"licença {spdx}), quais pinos de componentes estão ligados à rede {net['name']}?")
            answer = f"Pela netlist exportada com kicad-cli, a rede {net['name']} conecta: {members}. Fonte: {cite}."
        else:
            prompt = (f"In the KiCad schematic of the open hardware project {owner_repo} (root sheet {project}, commit {commit[:12]}, "
                      f"license {spdx}), which component pins are connected to net {net['name']}?")
            answer = f"According to the kicad-cli netlist export, net {net['name']} connects: {members}. Source: {cite}."
        rows.append((prompt, answer, lang, "net", net["name"]))
    for ref, entries in sorted(by_ref.items()):
        comp = comps.get(ref, {})
        if not ref.startswith("U") or not 3 <= len(entries) <= 32:
            continue
        lang = "pt" if int(hashlib.sha256(ref.encode()).hexdigest(), 16) % 2 else "en"
        listing = "; ".join(f"{node['pin']}" + (f" ({node['function']})" if node["function"] else "") + f" → {net}"
                            for node, net in sorted(entries, key=lambda e: (len(e[0]["pin"]), e[0]["pin"])))
        part = comp.get("value") or comp.get("part") or "?"
        if lang == "pt":
            prompt = (f"No projeto aberto {owner_repo} (folha raiz {project}, commit {commit[:12]}, licença {spdx}), "
                      f"a que rede está ligado cada pino de {ref} ({part}, footprint {comp.get('footprint', '?')})?")
            answer = f"Pela netlist do kicad-cli, os pinos de {ref} ({part}) ligam-se a: {listing}. Fonte: {cite}."
        else:
            prompt = (f"In the open hardware project {owner_repo} (root sheet {project}, commit {commit[:12]}, license {spdx}), "
                      f"which net is each pin of {ref} ({part}, footprint {comp.get('footprint', '?')}) connected to?")
            answer = f"From the kicad-cli netlist, the pins of {ref} ({part}) connect to: {listing}. Source: {cite}."
        rows.append((prompt, answer, lang, "pinout", ref))
    out = []
    for prompt, answer, lang, kind, target in rows:
        identifier = f"forge-oshw-{n:06d}"
        n += 1
        row = kickoff(identifier, "pcb", lang, "intermediate", "calculation", prompt, answer, [source["id"]],
                      f"{source['id']}:{project}")
        row.update(base, subdomain=f"oshw-{kind}", assumptions=[
            "Conectividade lógica do esquemático; não verifica layout, montagem ou funcionamento." if lang == "pt"
            else "Logical schematic connectivity; does not verify layout, assembly or operation."],
            evidence=[{**receipt, "question": kind, "target": target}],
            industrial_signature=hashlib.sha256(json.dumps([source["id"], project, kind, target]).encode()).hexdigest())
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
                                   "kicad_cli": version, "crosscheck_ref_value_agreement": round(ratio, 4)}
                        made, n = candidates_for(source, commit, spdx, sch, comps, nets, receipt, n)
                        rows += made
                        project.update(status="approved", examples=len(made))
                except (RuntimeError, IndexError, subprocess.TimeoutExpired) as error:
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

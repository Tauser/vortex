"""Optional ngspice cross-check of bounded, code-authored pilot circuits."""

import argparse
import math
import re
import subprocess
import tempfile
from pathlib import Path

from ..benchmark_data import file_sha, write_json
from .engineering import quantity
from .pipeline import read_jsonl


def si(recipe, key):
    value = float(quantity(recipe["values"][key])[0])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Positive finite SPICE parameter required: {key}")
    return format(value, ".12g")


def build_spice(recipe):
    identifier = recipe["id"]
    if identifier == "divider-loaded-output":
        v, top, bottom, load = (si(recipe, key) for key in ("v", "top", "bottom", "load"))
        return (f"Loaded divider\nVin in 0 {v}\nRtop in out {top}\nRbottom out 0 {bottom}\nRload out 0 {load}\n"
                ".control\nop\nprint v(out)\nquit\n.endc\n.end\n"), "v(out)", 1.0, 0.0
    if identifier == "rc-percent-rise":
        r, c = (si(recipe, key) for key in ("r", "c"))
        return ("RC rise from ideal step\nVin in 0 PULSE(0 5 1u 1n 1n 1 2)\n"
                f"R1 in out {r}\nC1 out 0 {c}\n.control\ntran 10u 100m\n"
                "meas tran t90 WHEN v(out)=4.5 RISE=1\nquit\n.endc\n.end\n"), "t90", 1000.0, 1e-6
    raise ValueError("No reviewed ngspice circuit for this recipe")


def verify_spice(root, executable, output, library_dir=None):
    executable = executable.resolve()
    prefix = [] if library_dir is None else [
        "/lib64/ld-linux-x86-64.so.2", "--library-path", str(library_dir.resolve()),
    ]
    command = [*prefix, str(executable)]
    result = subprocess.run([*command, "--version"], capture_output=True, encoding="utf-8", timeout=10, check=True)
    version = next((line.strip("* ") for line in result.stdout.splitlines() if "ngspice-" in line), "ngspice")
    recipes = {row["id"]: row for path in sorted((root / "recipes").glob("*.jsonl")) for row in read_jsonl(path)}
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for example in ("divider-loaded-output", "rc-percent-rise"):
        recipe = recipes[example]
        netlist, marker, factor, offset = build_spice(recipe)
        with tempfile.TemporaryDirectory(prefix="electrobench-spice-") as directory:
            path = Path(directory) / "circuit.cir"
            path.write_text(netlist, encoding="ascii")
            run = subprocess.run([*command, "-n", "-b", str(path)], cwd=directory, capture_output=True,
                                 encoding="utf-8", check=True, timeout=20)
        (output / f"{example}.cir").write_text(netlist, encoding="ascii")
        (output / f"{example}.log").write_text(run.stdout + run.stderr, encoding="utf-8")
        match = re.search(rf"(?im)^\s*{re.escape(marker)}\s*=\s*([+\-\d.eE]+)", run.stdout)
        if not match:
            raise ValueError(f"ngspice did not produce {marker}; inspect the run log")
        actual = (float(match[1]) - offset) * factor
        expected = float(recipe["expected"])
        rows.append({"id": example, "value": actual, "expected": expected, "unit": recipe["unit"],
                     "relative_tolerance": 0.001, "passed": math.isclose(actual, expected, rel_tol=0.001, abs_tol=1e-9)})
    report = {"version": version, "binary_sha256": file_sha(executable), "rows": rows}
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("datasets/factory/v1"))
    parser.add_argument("--ngspice", required=True, type=Path)
    parser.add_argument("--library-dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = verify_spice(args.root, args.ngspice, args.output, args.library_dir)
    print(report)
    return int(not all(row["passed"] for row in report["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())

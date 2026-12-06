"""Local ngspice checks of built-in Phase 3.1 reference circuits.

All netlists are built from finite numeric fixtures. No training text, external
netlist, include files or model snippets are passed to ngspice.
"""

from __future__ import annotations

import argparse
import contextlib
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import re
import subprocess
import tempfile

from ..benchmark_data import file_sha, write_json


@dataclass(frozen=True)
class Check:
    marker: str
    expected: float
    unit: str
    rel_tol: float
    abs_tol: float


@dataclass(frozen=True)
class Fixture:
    id: str
    analysis: str
    scenario: str
    parameters: dict[str, float]
    assumptions: str
    netlist: str
    checks: tuple[Check, ...]


def circuit(title: str, parts: list[str], commands: list[str]) -> str:
    lines = [title, *parts, ".control", "set numdgt=12", *commands, "quit", ".endc", ".end"]
    return "\n".join(lines) + "\n"


def divider() -> list[Fixture]:
    """Source resistance feeds a branch and an independent shunt load."""
    source = 12.0
    rows = [
        ("nominal", 330.0, 680.0, 1200.0),
        ("load-disconnected", 330.0, 680.0, 1.0e12),
        ("load-nearly-shorted", 330.0, 680.0, 0.01),
        ("lower-resistor-open", 330.0, 1.0e12, 1200.0),
    ]
    for ix, (upper, lower, load) in enumerate(product((323.4, 336.6), (673.2, 686.8), (1140.0, 1260.0)), 1):
        rows.append((f"tolerance-corner-{ix:02}", upper, lower, load))
    simulations = []
    for scenario, upper, lower, load in rows:
        equivalent = 1 / (1 / lower + 1 / load)
        output = source * equivalent / (upper + equivalent)
        source_current = (source - output) / upper
        netlist = circuit("Loaded divider", [
            f"Vinput in 0 {source:.12g}", f"Rupper in out {upper:.12g}",
            f"Rlower out 0 {lower:.12g}", f"Rload out 0 {load:.12g}",
        ], ["op", "print v(out)", "let input_current=-i(vinput)", "print input_current"])
        assumptions = "Fonte ideal e resistências lineares. Os defeitos usam 1 TΩ para aberto e 10 mΩ para quase curto."
        simulations.append(Fixture(
            f"dc-{scenario}", "DC_OP", scenario, {"source_V": source, "upper_ohm": upper,
                "lower_ohm": lower, "load_ohm": load}, assumptions, netlist, (
                    Check("v(out)", output, "V", 1e-6, 1e-9),
                    Check("input_current", source_current, "A", 1e-6, 1e-12),
                ),
        ))
    return simulations


def rlc() -> list[Fixture]:
    """Loaded AC RLC ladder with explicit ESR and frequency corner checks."""
    resistance = 22.0
    load = 150.0
    esr = 0.18
    simulations = []
    for profile, inductance, capacitance in (
        ("nominal", 180e-6, 560e-9),
        ("low-pole", 198e-6, 616e-9),
        ("high-pole", 162e-6, 504e-9),
        ("detuned", 198e-6, 504e-9),
    ):
        for frequency in (1_000.0, 12_000.0, 30_000.0, 90_000.0):
            angular = math.tau * frequency
            from_source = complex(resistance, angular * inductance)
            cap_branch = complex(esr, -1 / (angular * capacitance))
            out_branch = 1 / (1 / load + 1 / cap_branch)
            transfer = out_branch / (out_branch + from_source)
            netlist = circuit("Loaded RLC low-pass", [
                "Vin in 0 DC 0 AC 1", f"Rsource in link {resistance:.12g}",
                f"Lfilter link out {inductance:.12g}", f"Rload out 0 {load:.12g}",
                f"Resr out cap {esr:.12g}", f"Cfilter cap 0 {capacitance:.12g}",
            ], [
                f"ac lin 1 {frequency:.12g} {frequency:.12g}",
                "let out_real=real(v(out))", "let out_imag=imag(v(out))",
                "print out_real out_imag",
            ])
            assumptions = "Pequeno sinal, excitação AC unitária, componentes L/C lineares, ESR constante e carga resistiva."
            simulations.append(Fixture(
                f"ac-{profile}-{int(frequency)}", "AC", profile, {
                    "frequency_Hz": frequency, "l_H": inductance, "c_F": capacitance,
                    "source_ohm": resistance, "load_ohm": load, "esr_ohm": esr,
                }, assumptions, netlist, (
                    Check("out_real", transfer.real, "V/V", 2e-6, 1e-7),
                    Check("out_imag", transfer.imag, "V/V", 2e-6, 1e-7),
                ),
            ))
    return simulations


def rl() -> list[Fixture]:
    """Calculate timed response with a nonzero series winding resistance."""
    simulations = []
    delay = 1e-6
    edge = 1e-9
    for resistance in (12.0, 82.0, 270.0):
        for inductance in (0.33e-3, 2.2e-3):
            for profile, winding_resistance in (("nominal-dcr", 0.6), ("series-degradation", 8.6)):
                source = 4.0
                total = resistance + winding_resistance
                tau = inductance / total
                t_sample = delay + 3 * tau
                current = source / total
                at_sample = current * (1 - math.exp(-3))
                t_half = delay + tau * math.log(2.0)
                netlist = circuit("RL pulse response", [
                    f"Vin in 0 PULSE(0 {source:.12g} {delay:.12g} {edge:.12g} {edge:.12g} 1 2)",
                    f"Rdriver in mid {resistance:.12g}", f"Rwinding mid coil {winding_resistance:.12g}",
                    f"Lstep coil 0 {inductance:.12g}",
                ], [
                    f"tran {tau / 500:.12g} {delay + 5 * tau:.12g}",
                    f"meas tran t_half WHEN i(Lstep)={current / 2:.12g} RISE=1",
                    f"meas tran i_sample FIND i(Lstep) AT={t_sample:.12g}",
                ])
                assumptions = "Indutor linear e corrente inicial zero. O cálculo usa degrau ideal; SPICE usa borda de 1 ns."
                simulations.append(Fixture(
                    f"tran-{int(resistance)}-{round(inductance * 1e6)}-{profile}", "TRAN", profile, {
                        "source_V": source, "driver_ohm": resistance, "winding_ohm": winding_resistance,
                        "l_H": inductance, "t_sample_s": t_sample,
                    }, assumptions, netlist, (
                        Check("t_half", t_half, "s", 2e-4, 6e-9),
                        Check("i_sample", at_sample, "A", 2e-4, 1e-8),
                    ),
                ))
    return simulations


def compare(stdout: str, check: Check) -> dict:
    line = re.search(rf"(?im)^\s*{re.escape(check.marker)}\s*=\s*([+\-\d.eE]+)", stdout)
    observed = None
    if line is not None:
        with contextlib.suppress(ValueError):
            observed = float(line[1])
    passed = observed is not None and math.isfinite(observed) and math.isclose(
        observed, check.expected, rel_tol=check.rel_tol, abs_tol=check.abs_tol
    )
    return {"metric": check.marker, "simulated": observed if observed is not None and math.isfinite(observed) else None,
            "analytical": check.expected, "unit": check.unit, "rel_tol": check.rel_tol, "abs_tol": check.abs_tol,
            "passed": passed}


def simulate(fixture: Fixture, exe: list[str], output: Path) -> dict:
    case_dir = output / fixture.id
    case_dir.mkdir()
    stored = case_dir / "circuit.cir"
    stored.write_text(fixture.netlist, encoding="ascii")
    error = None
    with tempfile.TemporaryDirectory(prefix="electronics-ai-industrial-spice-") as temporary:
        work = Path(temporary)
        deck = work / "circuit.cir"
        deck.write_bytes(stored.read_bytes())
        try:
            run = subprocess.run([*exe, "-n", "-b", deck.name], cwd=work, capture_output=True, encoding="utf-8",
                                 errors="replace", timeout=15, check=False)
            combined = run.stdout + run.stderr
            if run.returncode:
                error = f"ngspice exit {run.returncode}"
            elif re.search(r"(?im)^\s*(?:error|fatal)(?:\([^\n]*\))?\s*:", combined):
                error = "ngspice diagnostic; see simulator.log"
        except subprocess.TimeoutExpired as exc:
            combined = (exc.stdout or b"").decode("utf-8", "replace") + (exc.stderr or b"").decode("utf-8", "replace")
            error = "ngspice exceeded 15 seconds"
    (case_dir / "simulator.log").write_text(combined, encoding="utf-8")
    comparisons = [compare(combined, check) for check in fixture.checks]
    return {"id": fixture.id, "analysis": fixture.analysis, "scenario": fixture.scenario,
            "parameters": fixture.parameters, "assumptions": fixture.assumptions, "netlist_sha256": file_sha(stored),
            "references": "independent closed-form circuit equations in Python",
            "metrics": comparisons, "passed": error is None and all(item["passed"] for item in comparisons),
            "error": error}


def run_suite(executable: Path, output: Path, library_dir: Path | None, workers: int) -> dict:
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    exe_path = executable.resolve(strict=True)
    prefix = [] if library_dir is None else [
        "/lib64/ld-linux-x86-64.so.2", "--library-path", str(library_dir.resolve(strict=True)),
    ]
    command = [*prefix, str(exe_path)]
    version = subprocess.run([*command, "--version"], capture_output=True, encoding="utf-8", timeout=10, check=True)
    version_name = next((line.strip("* ") for line in version.stdout.splitlines() if "ngspice-" in line), None)
    if not version_name:
        raise ValueError("Could not identify ngspice version")
    output.mkdir(parents=True, exist_ok=False)
    fixtures = [*divider(), *rlc(), *rl()]
    if len({fixture.id for fixture in fixtures}) != len(fixtures):
        raise ValueError("Duplicate ngspice fixture id")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda fixture: simulate(fixture, command, output), fixtures))
    faults = [row for row in rows if row["scenario"] in {"load-disconnected", "load-nearly-shorted", "lower-resistor-open", "series-degradation"}]
    tolerance_rows = [row for row in rows if row["scenario"].startswith("tolerance-corner-")]
    scores = Counter(row["analysis"] for row in rows if row["passed"])
    analysis_counts = Counter(row["analysis"] for row in rows)
    report = {
        "simulator": version_name, "binary_sha256": file_sha(exe_path), "fixture_count": len(rows),
        "passed_count": sum(row["passed"] for row in rows),
        "metrics_count": sum(len(row["metrics"]) for row in rows),
        "metrics_passed": sum(check["passed"] for row in rows for check in row["metrics"]),
        "analysis_counts": dict(analysis_counts), "passed_by_analysis": dict(scores),
        "fault_cases": {"count": len(faults), "passed": sum(row["passed"] for row in faults)},
        "dc_tolerance_envelope_v": {
            "count": len(tolerance_rows),
            "analytical_min": min(row["metrics"][0]["analytical"] for row in tolerance_rows),
            "analytical_max": max(row["metrics"][0]["analytical"] for row in tolerance_rows),
            "simulated_min": min((row["metrics"][0]["simulated"] for row in tolerance_rows
                                  if row["metrics"][0]["simulated"] is not None), default=None),
            "simulated_max": max((row["metrics"][0]["simulated"] for row in tolerance_rows
                                  if row["metrics"][0]["simulated"] is not None), default=None),
        },
        "limitations": [
            "Author-generated ideal/lumped reference fixtures; no commercial component models, yield or physical validation.",
            "Auxiliary simulation fixtures distinct from the exported training records; coverage does not certify the release.",
        ],
        "fixtures": rows,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ngspice", type=Path, required=True)
    parser.add_argument("--library-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run_suite(args.ngspice, args.output, args.library_dir, args.workers)
    print(f'{report["passed_count"]}/{report["fixture_count"]} ngspice fixtures passed; '
          f'{report["metrics_passed"]}/{report["metrics_count"]} metrics matched references.')
    return int(report["passed_count"] != report["fixture_count"])


if __name__ == "__main__":
    raise SystemExit(main())


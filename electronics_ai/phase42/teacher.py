"""Teacher pilot: can Qwen4 write worked electronics solutions that survive independent checks?

New resistive circuits are generated here (seed space disjoint from the benchmarks), the
model writes a step-by-step solution with a final answer, and ngspice decides acceptance.
Fault cases are checked against exhaustive single-fault enumeration. Nothing produced
here is training data: the pilot only measures yield, error types and cost.
"""

import json
import random
import time
from pathlib import Path

from ..benchmark_data import file_sha, write_json
from ..benchmark_grade import grade
from ..hardware import Monitor
from .assisted import diagnose, solve
from .protocol import case_seed, mode, think_then_answer

VALUES = (100, 150, 220, 330, 470, 680, 1000, 1500, 2200, 3300, 4700, 6800, 10000, 15000, 22000, 47000)
NODES = "abcdefhkmnpqrsuvwxyz"


def label(ohms):
    return f"{ohms / 1000:g} kΩ" if ohms >= 1000 else f"{ohms:g} Ω"


def circuit(rng):
    """A resistive ladder from the source to ground with shunts and cross links (3-5 free nodes)."""
    nodes = rng.sample(NODES, rng.randint(3, 5))
    top, inner = nodes[0], nodes[1:]
    elements = [("V1", top, "0", float(rng.choice((5, 9, 12, 15, 24))))]
    chain = [top, *inner, "0"]
    for a, b in zip(chain, chain[1:]):  # series path: every node carries current
        elements.append((f"R{len(elements)}", a, b, float(rng.choice(VALUES))))
    for node in rng.sample(inner, rng.randint(1, len(inner))):  # shunts to ground
        elements.append((f"R{len(elements)}", node, "0", float(rng.choice(VALUES))))
    for _ in range(rng.randint(0, 2)):  # cross links between non-adjacent nodes
        a, b = rng.sample(chain[:-1], 2)
        if abs(chain.index(a) - chain.index(b)) > 1:
            elements.append((f"R{len(elements)}", a, b, float(rng.choice(VALUES))))
    return elements, nodes


def describe(elements):
    parts = []
    for name, a, b, value in elements:
        a, b = ("GND" if n == "0" else n for n in (a, b))
        parts.append(f"{name} from {a} to {b}: {value:g} V" if name.startswith("V")
                     else f"{name} between {a} and {b}: {label(value)}")
    return "; ".join(parts)


def problems(count, seed=4242):
    rng = random.Random(seed)
    rows = []
    while len(rows) < count:
        elements, nodes = circuit(rng)
        voltages = solve(elements)
        index = len(rows)
        if index % 2 == 0:
            node = rng.choice(nodes[1:])
            rows.append({"id": f"teacher-dc-{index:03d}", "kind": "nodal", "evaluator": "numeric",
                         "prompt": f"DC resistive circuit with ideal components. Elements: {describe(elements)}. "
                                   f"What is the voltage of node {node} with respect to GND?",
                         "reference": f"{voltages[node]:.10g} V", "tolerance": {"relative": .01, "absolute": .001},
                         "language": "en", "critical_errors": [], "constraints": "Include the unit."})
            continue
        resistors = [e for e in elements if e[0].startswith("R")]
        victim = rng.choice(resistors)
        fault = rng.choice(("open", "short"))
        faulty = solve(elements, {victim[0]: 1e12 if fault == "open" else 1e-6})
        fmt = lambda v: "; ".join(f"V({n}) = {f'{v[n]:.4f}'.rstrip('0').rstrip('.') or '0'} V" for n in nodes[1:])
        prompt = (f"Bench diagnosis. Nominal DC circuit: {describe(elements)}. Expected nominal values: {fmt(voltages)}. "
                  f"With the supply on, the meter reads: {fmt(faulty)}. Assuming a single fault (one resistor open "
                  f"or shorted), which component failed and how?")
        component, found, _, ambiguous = diagnose(prompt)
        if ambiguous or (component, found) != (victim[0], fault):
            continue  # skip faults that the readings cannot identify uniquely
        rows.append({"id": f"teacher-fault-{index:03d}", "kind": "fault", "evaluator": "exact", "prompt": prompt,
                     "reference": f"{victim[0]} {'open' if fault == 'open' else 'shorted'}", "tolerance": None,
                     "language": "en", "critical_errors": [],
                     "constraints": "Use only the identifier and mode (open or shorted)."})
    return rows


TEACHER = ("Solve the problem as a teaching example: list the equations you use, show the key intermediate "
           "values, then end with one line 'Final answer: <answer>' where <answer> follows this format: {fmt}")


def run_teacher(backend, settings, output, identity, log, count=40):
    from .technical import technical

    output.mkdir(parents=True, exist_ok=True)
    rows = problems(count)
    accepted, results = 0, []
    monitor = Monitor(output / f"resources-{time.time_ns()}.jsonl")
    started = time.perf_counter()
    with monitor:
        for q in rows:
            prompt = q["prompt"] + "\n\n" + TEACHER.format(fmt=q["constraints"])
            turn = think_then_answer(backend, [{"role": "user", "content": prompt}], None, settings,
                                     case_seed(4242, q["id"]))
            strict = grade(q, turn["content"])
            ok = strict["status"] == "correct"
            accepted += ok
            results.append({**q, "solution": turn["content"], "reasoning_tokens": turn["thinking_tokens"],
                            "answer_tokens": turn["answer_tokens"], "latency_s": turn["latency_s"],
                            "forced_close": turn["forced_close"], "validated": ok,
                            "technical_correct": technical(q, turn["content"]), "score": strict})
            log(f"teacher {q['id']} validated={ok} {turn['latency_s']:.1f}s")
    elapsed = time.perf_counter() - started
    with (output / "solutions.jsonl").open("w", encoding="utf-8") as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_kind = {kind: {"n": sum(r["kind"] == kind for r in results),
                      "validated": sum(r["validated"] for r in results if r["kind"] == kind)} for kind in ("nodal", "fault")}
    report = {"purpose": "teacher pilot; outputs are not training data", **identity, "settings": settings,
              "generator_seed": 4242, "n": len(results), "validated": accepted, "by_kind": by_kind,
              "technical_correct": sum(r["technical_correct"] for r in results),
              "seconds_total": elapsed, "seconds_per_validated": elapsed / accepted if accepted else None,
              "validated_per_hour": accepted / elapsed * 3600, "forced_close": sum(r["forced_close"] for r in results),
              "code_sha256": file_sha(Path(__file__)),
              "resources": {"global_peak_mib": monitor.peak_used_mib.get(0), "peak_temp_c": monitor.peak_temp_c.get(0)}}
    write_json(output / "report.json", report)
    log(json.dumps({k: v for k, v in report.items() if k not in ("settings", "backend")}))
    return report

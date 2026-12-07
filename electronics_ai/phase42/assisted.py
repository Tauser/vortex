"""Tool-assisted resolution: a deterministic oracle and model runs with Python/ngspice tools.

``oracle`` solves the structural cases without any model: it parses the circuit
statement, runs ngspice for nodal voltages and enumerates every single open/short
fault for the diagnoses. It is the ceiling of a hybrid design that delegates exact
computation to deterministic tools.

``run_assisted`` gives a model two tools, ``spice_dc`` (ngspice operating point on a
restricted R/V/I netlist) and ``calculate`` (bounded arithmetic), and scores the final
answer with the frozen rubric and the technical check.
"""

import ast
import json
import math
import operator
import re
import time
from pathlib import Path

from ..benchmark_data import file_sha, write_json
from ..benchmark_grade import grade
from ..benchmark_run import RunStore, export_raw, question_prompt
from ..factory.forge_solvers import run_ngspice, spice_value
from ..hardware import Monitor
from .protocol import case_seed, mode, think_then_answer
from .suites import SEED, summary, text_questions
from .technical import technical

PREFIX = {"": 1, "k": 1e3, "M": 1e6, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9, "p": 1e-12}
NUMBER = r"[+\-]?\d+(?:[.,]\d+)?"
SOURCE = re.compile(rf"(V\d+) (?:de|from) (\w+) (?:para|to) (\w+): ({NUMBER}) ([kmuµ]?)V\b")
RESISTOR = re.compile(rf"(R\d+) (?:entre|between) (\w+) (?:e|and) (\w+): ({NUMBER}) ?([kM]?)Ω")
CURRENT = re.compile(rf"(I\d+) (?:injeta|injects|drives|fornece) ({NUMBER}) ([munµ]?)A (?:de|from) (\w+) (?:para|into|to) (\w+)")
READING = re.compile(rf"V\((\w+)\) = ({NUMBER}) ([mk]?)V")
ASSISTED_SUITES = ("structural-independent", "dev-v2-text", "text-development")
SYSTEM = ("You may use the supplied tools. spice_dc solves a DC circuit with ngspice: pass one element per line "
          "as 'Name node+ node- value', using R, V (V(node+) - V(node-) = value) and I (current flows from node+ "
          "through the source into node-) elements, node 0 or GND as ground and SI suffixes k, meg, m, u, n, p. "
          "calculate evaluates one arithmetic expression. After using tools, give only the answer requested by "
          "the user, in the requested format.")


def number(text, prefix=""):
    return float(text.replace(",", ".")) * PREFIX[prefix]


def node(name):
    return "0" if name.upper() == "GND" else name.lower()


def parse_circuit(prompt):
    head = re.split(r"(?:Valores nominais|Expected nominal)", prompt)[0]
    elements = []
    for name, plus, minus, value, prefix in SOURCE.findall(head):
        elements.append((name, node(plus), node(minus), number(value, prefix)))
    for name, a, b, value, prefix in RESISTOR.findall(head):
        elements.append((name, node(a), node(b), number(value, prefix)))
    for name, value, prefix, source, target in CURRENT.findall(head):
        elements.append((name, node(source), node(target), number(value, prefix)))
    if not elements:
        raise ValueError("No circuit elements found")
    return elements


def solve(elements, overrides=None):
    lines = ["* phase42 oracle"]
    for name, a, b, value in elements:
        value = (overrides or {}).get(name, value)
        lines.append(f"{name} {a} {b} {'dc ' if name[0] in 'VI' else ''}{spice_value(value)}")
    lines += [".options reltol=1e-9 abstol=1e-15 vntol=1e-12", ".control", "set numdgt=12", "op", "print all",
              "quit", ".endc", ".end"]
    raw = run_ngspice("\n".join(lines) + "\n")
    return {key: value for key, value in raw.items() if "#" not in key}


def diagnose(prompt):
    elements = parse_circuit(prompt)
    tail = re.split(r"(?:o multímetro mede|the meter reads):", prompt)[1]
    measured = {name.lower(): number(value, prefix) for name, value, prefix in READING.findall(tail)}
    scores = []
    for name, *_ in elements:
        if not name.startswith("R"):
            continue
        for fault, value in (("open", 1e12), ("short", 1e-6)):
            try:
                voltages = solve(elements, {name: value})
            except RuntimeError:
                continue
            error = max(abs(voltages.get(n, math.nan) - v) / max(abs(v), 0.05) for n, v in measured.items())
            scores.append((error, name, fault))
    scores.sort()
    best = scores[0]
    ambiguous = len(scores) > 1 and scores[1][0] - best[0] < 1e-3
    return best[1], best[2], best[0], ambiguous


def oracle_answer(question):
    if question["id"].startswith("forge-dc"):
        target = re.search(r"(?:tensão do nó|voltage of node) (\w+)", question["prompt"])[1].lower()
        return f"{solve(parse_circuit(question['prompt']))[target]:.6g} V", {}
    component, fault, error, ambiguous = diagnose(question["prompt"])
    words = {"pt": {"open": "aberto", "short": "em curto"}, "en": {"open": "open", "short": "shorted"}}
    return f"{component} {words[question['language']][fault]}", {"residual": error, "ambiguous": ambiguous}


def oracle(output):
    output.mkdir(parents=True, exist_ok=True)
    questions, digest = text_questions("structural-independent")
    rows = []
    for q in questions:
        started = time.perf_counter()
        answer, extra = oracle_answer(q)
        strict = grade(q, answer)
        rows.append({"id": q["id"], "answer": answer, "reference": q["reference"], "strict_correct":
                     strict["status"] == "correct", "technical_correct": technical(q, answer),
                     "latency_s": time.perf_counter() - started, **extra})
    report = {"suite": "structural-independent", "suite_sha256": digest, "method": "parser + ngspice 36 + "
              "single-fault enumeration", "n": len(rows), "strict_correct": sum(r["strict_correct"] for r in rows),
              "technical_correct": sum(r["technical_correct"] for r in rows),
              "nodal": sum(r["strict_correct"] for r in rows if r["id"].startswith("forge-dc")),
              "nodal_total": sum(r["id"].startswith("forge-dc") for r in rows),
              "diagnosis": sum(r["strict_correct"] for r in rows if r["id"].startswith("forge-fault")),
              "diagnosis_total": sum(r["id"].startswith("forge-fault") for r in rows),
              "median_latency_s": sorted(r["latency_s"] for r in rows)[len(rows) // 2], "rows": rows,
              "code_sha256": file_sha(Path(__file__))}
    write_json(output / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    return report


# ----------------------------------------------------------------- tools for models

TOOL_SPECS = [
    {"type": "function", "function": {"name": "spice_dc", "description":
        "Solve a DC operating point with ngspice. Returns every node voltage in volts.",
        "parameters": {"type": "object", "properties": {"netlist": {"type": "string", "description":
            "One element per line: 'R1 a b 4.7k', 'V1 a 0 12', 'I1 0 x 3.3m'. Node 0 or GND is ground."}},
            "required": ["netlist"]}}},
    {"type": "function", "function": {"name": "calculate", "description":
        "Evaluate one arithmetic expression. Allowed: numbers, + - * / **, parentheses, pi, e, "
        "sqrt, log (natural), log10, exp, sin, cos, tan, atan, abs.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]}}},
]
ELEMENT = re.compile(r"^([RVI]\w{0,7})\s+(\w{1,12})\s+(\w{1,12})\s+(?:dc\s+)?([+\-]?\d+(?:\.\d+)?(?:e[+\-]?\d+)?)"
                     r"(meg|[kmunpg]?)\s*(?:ohm|Ω|v|a)?$", re.I)
SUFFIX = {"": 1, "k": 1e3, "meg": 1e6, "g": 1e9, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12}
FUNCTIONS = {"sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp, "sin": math.sin,
             "cos": math.cos, "tan": math.tan, "atan": math.atan, "abs": abs}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.Pow: operator.pow}


def calculate(expression):
    if len(expression) > 300:
        raise ValueError("expression too long")

    def build(node_):
        if isinstance(node_, ast.Constant) and type(node_.value) in (int, float):
            return node_.value
        if isinstance(node_, ast.Name) and node_.id in ("pi", "e"):
            return {"pi": math.pi, "e": math.e}[node_.id]
        if isinstance(node_, ast.UnaryOp) and isinstance(node_.op, (ast.USub, ast.UAdd)):
            value = build(node_.operand)
            return -value if isinstance(node_.op, ast.USub) else value
        if isinstance(node_, ast.BinOp) and type(node_.op) in OPERATORS:
            left, right = build(node_.left), build(node_.right)
            if isinstance(node_.op, ast.Pow) and abs(right) > 64:
                raise ValueError("exponent too large")
            return OPERATORS[type(node_.op)](left, right)
        if (isinstance(node_, ast.Call) and isinstance(node_.func, ast.Name) and node_.func.id in FUNCTIONS
                and len(node_.args) == 1 and not node_.keywords):
            return FUNCTIONS[node_.func.id](build(node_.args[0]))
        raise ValueError("unsupported expression")

    value = build(ast.parse(expression.replace("^", "**"), mode="eval").body)
    if not math.isfinite(value):
        raise ValueError("non-finite result")
    return value


def spice_dc(netlist):
    lines = [line.strip() for line in netlist.strip().splitlines() if line.strip() and not line.startswith("*")]
    if not 1 <= len(lines) <= 40:
        raise ValueError("netlist must have 1 to 40 element lines")
    elements = []
    for line in lines:
        match = ELEMENT.match(line)
        if not match:
            raise ValueError(f"unsupported line: {line[:60]}")
        name, a, b, value, suffix = match.groups()
        elements.append((name.upper(), node(a), node(b), float(value) * SUFFIX[suffix.lower()]))
    if len({e[0] for e in elements}) != len(elements):
        raise ValueError("duplicate element names")
    voltages = solve(elements)
    return {f"V({k})": round(v, 9) for k, v in sorted(voltages.items())}


CALL = re.compile(r"<tool_call>\s*<function=([a-z_]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([a-z_]+)>\s*(.*?)\s*</parameter>", re.S)


def execute(text):
    """Run every tool call in one assistant turn; return (calls, results) or None for a final answer."""
    calls = CALL.findall(text)
    if not calls:
        return None
    results = []
    for name, body in calls[:4]:
        args = dict(PARAM.findall(body))
        try:
            if name == "spice_dc":
                result = {"status": "OK", "node_voltages": spice_dc(args["netlist"])}
            elif name == "calculate":
                result = {"status": "OK", "value": calculate(args["expression"])}
            else:
                result = {"status": "UNKNOWN_TOOL"}
        except (KeyError, ValueError, SyntaxError, RuntimeError, ZeroDivisionError, OverflowError) as failure:
            result = {"status": "ERROR", "error": str(failure)[:200]}
        results.append({"name": name, "arguments": args, "result": result})
    return results


def assisted_case(backend, q, settings, max_turns=6):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question_prompt(q)}]
    turns, calls = [], []
    content = ""
    for turn_index in range(max_turns):
        turn = think_then_answer(backend, messages, TOOL_SPECS, settings, case_seed(SEED, q["id"], "assisted", turn_index))
        turns.append(turn)
        content = turn["content"]
        executed = execute(content)
        if executed is None:
            break
        calls.extend(executed)
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in executed]})
        for call in executed:
            messages.append({"role": "tool", "content": json.dumps(call["result"], separators=(",", ":"))})
    else:
        content = ""  # ran out of turns without a final answer
    strict = grade(q, content)
    return {"id": q["id"], "evaluator": q["evaluator"], "language": q["language"], "content": content,
            "calls": calls, "tool_calls": len(calls), "tool_errors": sum(c["result"]["status"] != "OK" for c in calls),
            "turns": len(turns), "generation_turns": turns, "score": strict,
            "strict_correct": strict["status"] == "correct", "technical_correct": technical(q, content),
            "pending_review": strict["status"] == "review",
            **{k: sum(t[k] for t in turns) for k in ("thinking_tokens", "answer_tokens", "ttft_s", "decode_s",
                                                       "latency_s")},
            "forced_close": any(t["forced_close"] for t in turns),
            "answer_finish": turns[-1]["answer_finish"] if turns else None}


def run_assisted(args, output_root, log):
    family = "qwen3.5" if args.backend == "hf" else "qwen4"
    settings = mode(args.mode, family, args.thinking_budget, 512)
    folder = output_root / args.model / f"assisted-{args.mode}"
    if args.backend == "hf":
        import tomllib

        from .__main__ import ADAPTERS
        from .hf_backend import HFBackend

        checkpoint = tomllib.loads(Path("configs/electrobench.toml").read_text())["models"]["post"]
        backend = HFBackend(checkpoint, ADAPTERS[args.model], context=4096 + args.thinking_budget + 512)
        identity = {"model": args.model, "backend": backend.describe()}
        _assisted_suites(backend, settings, folder, identity, log)
    else:
        from .llama_backend import serving

        with serving(args.model, output_root / "servers", log) as backend:
            _assisted_suites(backend, settings, folder, {"model": args.model, "backend": backend.describe()}, log)


def _assisted_suites(backend, settings, folder, identity, log):
    for suite in ASSISTED_SUITES:
        questions, digest = text_questions(suite)
        output = folder / suite
        output.mkdir(parents=True, exist_ok=True)
        meta = {"suite": suite, "suite_sha256": digest, "settings": settings, "mode": "tool_assisted", **identity,
                "tools": [t["function"]["name"] for t in TOOL_SPECS], "code_sha256": file_sha(Path(__file__))}
        store = RunStore(output / "answers.sqlite3", meta)
        write_json(output / "metadata.json", meta)
        monitor = Monitor(output / f"resources-{time.time_ns()}.jsonl")
        try:
            with monitor:
                done = store.rows()
                for index, q in enumerate(questions, 1):
                    if q["id"] in done:
                        continue
                    row = assisted_case(backend, q, settings)
                    store.put(row)
                    log(f"assisted {suite} {index}/{len(questions)} {q['id']} strict={row['score']['status']} "
                        f"calls={row['tool_calls']} errors={row['tool_errors']}")
        finally:
            rows = store.rows()
            export_raw(output, rows)
            store.close()
        result = summary(list(rows.values()))
        result.update(tool_calls=sum(r["tool_calls"] for r in rows.values()),
                      tool_errors=sum(r["tool_errors"] for r in rows.values()),
                      cases_with_tools=sum(r["tool_calls"] > 0 for r in rows.values()))
        write_json(output / "report.json", {"suite": suite, **identity, "settings": settings, "summary": result,
                   "resources": {"global_peak_mib": monitor.peak_used_mib.get(0),
                                 "peak_temp_c": monitor.peak_temp_c.get(0)}})
        log(json.dumps(result))

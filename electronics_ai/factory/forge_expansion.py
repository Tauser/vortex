"""VORTEX Forge · expansion families for power, digital, embedded, routing and tool use.

Every family is seeded and structural (graphs, gate DAGs, state tables, register
layouts, grids), so the industrial de-duplication sees genuinely different problems.
Each answer is produced by two independent implementations (or by a Python solver
and ngspice) and the case is dropped when they disagree. Tool-use trajectories carry
the real output of the executed tool.
"""

from __future__ import annotations

import hashlib
import heapq
import itertools
import json
import math
import random
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from .examples import ORIGINAL, kickoff
from .forge_procedural import LICENSE, fmt, gen_ac, gen_dc, gen_rc, signature_of, volt_checks
from .forge_solvers import GROUND, Element, dc_solve, deck, init_worker, ngspice_command, run_ngspice
from .quality import shape

LETTERS = list("bcdfghjqtwxyz")
TOOL_FAILURE = ("Report tool errors verbatim, do not invent values, and ask for corrected inputs; "
                "retry only after the input is fixed.")


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def text_row(identifier, kind, domain, lang, prompt, answer, assumption, method, evidence, signature, level="intermediate"):
    row = kickoff(identifier, domain, lang, level, "calculation", prompt, answer, [ORIGINAL], f"forge-{kind}-{signature[:16]}")
    row.update(subdomain=f"forge-{kind}", assumptions=[assumption], license=LICENSE, validation_method=method,
               evidence=[evidence], industrial_signature=signature)
    return row


def tool_row(identifier, kind, lang, prompt, tools, calls, results, final, evidence, signature):
    messages = [{"role": "user", "content": prompt}]
    for call, result in zip(calls, results, strict=True):
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]})
        messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False, sort_keys=True)})
    messages.append({"role": "assistant", "content": final})
    row = {"id": identifier, "version": 1, "domain": "tools", "subdomain": f"forge-{kind}", "language": lang,
           "difficulty": "intermediate", "task_type": "tool_use", "messages": messages, "expected_answer": final,
           "sources": [ORIGINAL], "origin_group": f"forge-{kind}-{signature[:16]}", "validation_result": "approved",
           "quality": "verified", "assumptions": ["Executed local tool; results recorded verbatim."], "license": LICENSE,
           "validation_method": "forge-executed-tool-with-crosscheck", "tools": tools,
           "tool_failure_behavior": TOOL_FAILURE, "evidence": [evidence], "industrial_signature": signature}
    return row


def tool_schema(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "additionalProperties": False, "properties": properties, "required": required}}}


# ------------------------------------------------------------------ power

def gen_pdn(index, rng, with_diode=False):
    n_free = rng.randint(2, 7)
    names = rng.sample(LETTERS, n_free)
    vin = float(rng.choice((3.3, 5, 12, 24)))
    el = [Element("V1", "V", ("vin", GROUND), vin)]
    entry = "vin"
    if with_diode:
        el.append(Element("D1", "D", ("vin", "k"), 0.0, (("IS", rng.choice((1e-8, 3e-7, 2.5e-9))), ("N", rng.choice((1.0, 1.05, 1.7))))))
        entry = "k"
    el.append(Element("RS", "R", (entry, names[0]), float(f"{rng.uniform(0.005, 0.05):.2g}")))
    order = names[:]
    for i in range(1, len(order)):
        el.append(Element(f"RT{i}", "R", (order[rng.randrange(i)], order[i]), float(f"{rng.uniform(0.005, 0.08):.2g}")))
    loads = rng.sample(names, rng.randint(1, min(4, len(names))))
    for k, node in enumerate(loads, 1):
        el.append(Element(f"IL{k}", "I", (node, GROUND), float(f"{rng.uniform(0.1, 3.0):.2g}")))
    for k, node in enumerate(rng.sample(names, rng.randint(0, 2)), 1):
        el.append(Element(f"RL{k}", "R", (node, GROUND), float(f"{rng.uniform(2, 40):.2g}")))
    v = dc_solve(el)
    if min(v[n] for n in names) < 0.6 * vin:
        raise ValueError("Unrealistic drop")
    i_in = (v[entry] - v[names[0]]) / el[1 + with_diode].value
    p_in = vin * i_in
    p_loads = sum(v[e.nodes[0]] * e.value for e in el if e.kind == "I") + \
        sum(v[e.nodes[0]] ** 2 / e.value for e in el if e.kind == "R" and e.name.startswith("RL"))
    p_traces = sum((v[e.nodes[0]] - v[e.nodes[1]]) ** 2 / e.value for e in el if e.kind == "R" and not e.name.startswith("RL"))
    p_diode = p_in - p_loads - p_traces
    worst = min(loads, key=lambda n: v[n])
    lang = "pt" if index % 2 else "en"
    q = rng.choice(("worst", "loss", "eff", "node"))
    target = rng.choice(names)
    pt = lang == "pt"
    desc = "; ".join(
        (f"fonte {vin:g} V em vin" if pt else f"{vin:g} V supply at vin") if e.kind == "V" else
        (f"diodo de proteção D1 de vin para k (IS = {e.p('IS'):.3g} A, N = {e.p('N'):g})" if pt else
         f"protection diode D1 from vin to k (IS = {e.p('IS'):.3g} A, N = {e.p('N'):g})") if e.kind == "D" else
        (f"carga de corrente constante {fmt(e.value, 'A', lang)} em {e.nodes[0]}" if pt else
         f"constant-current load {fmt(e.value, 'A', lang)} at {e.nodes[0]}") if e.kind == "I" else
        (f"carga resistiva {fmt(e.value, 'Ω', lang)} de {e.nodes[0]} ao GND" if pt else
         f"resistive load {fmt(e.value, 'Ω', lang)} from {e.nodes[0]} to GND") if e.name.startswith("RL") else
        f"{e.name} {e.nodes[0]}–{e.nodes[1]} = {fmt(e.value, 'Ω', lang)}" for e in el)
    head = (("Rede de distribuição de energia (PDN) em DC: " if pt else "DC power distribution network (PDN): ") + desc + ". ")
    nodes = "; ".join(f"V({n}) = {fmt(v[n], 'V', lang)}" for n in names)
    if q == "worst":
        ask = "Qual carga recebe a menor tensão e qual é a queda em relação à fonte?" if pt else "Which load sees the lowest voltage, and what is its drop from the supply?"
        final = (f"A pior carga está em {worst}: V = {fmt(v[worst], 'V', lang)}, queda de {fmt(vin - v[worst], 'V', lang)}." if pt else
                 f"The worst load is at {worst}: V = {fmt(v[worst], 'V', lang)}, a drop of {fmt(vin - v[worst], 'V', lang)}.")
    elif q == "node":
        ask = (f"Qual é a tensão no nó {target} e a queda em relação à fonte?" if pt else
               f"What is the voltage at node {target}, and its drop from the supply?")
        final = f"V({target}) = {fmt(v[target], 'V', lang)}; " + (f"queda {fmt(vin - v[target], 'V', lang)}." if pt else f"drop {fmt(vin - v[target], 'V', lang)}.")
    elif q == "loss":
        ask = "Qual é a potência total dissipada nas trilhas e na resistência da fonte?" if pt else "What total power is dissipated in the traces and the source resistance?"
        final = f"P(trilhas) = ΣI²R = {fmt(p_traces, 'W', lang)}." if pt else f"P(traces) = ΣI²R = {fmt(p_traces, 'W', lang)}."
    else:
        ask = "Qual é a eficiência de distribuição (potência nas cargas / potência da fonte)?" if pt else "What is the distribution efficiency (load power / supply power)?"
        final = (f"P(fonte) = {fmt(p_in, 'W', lang)}, P(cargas) = {fmt(p_loads, 'W', lang)}, η = {p_loads / p_in * 100:.4g} %." if pt else
                 f"P(supply) = {fmt(p_in, 'W', lang)}, P(loads) = {fmt(p_loads, 'W', lang)}, η = {p_loads / p_in * 100:.4g} %.")
    if with_diode:
        final += (f" O diodo dissipa {fmt(p_diode, 'W', lang)} (V(vin) − V(k) = {fmt(vin - v['k'], 'V', lang)})." if pt else
                  f" The diode dissipates {fmt(p_diode, 'W', lang)} (V(vin) − V(k) = {fmt(vin - v['k'], 'V', lang)}).")
    answer = (("Por KCL nos nós (cargas como fontes de corrente): " if pt else "By KCL at the nodes (loads as current sinks): ") + nodes + ". " + final)
    free = sorted(n for n in v if n not in (GROUND, "vin"))
    checks = volt_checks(v, free, 2e-6, 1e-7) + [("i(v1)", -i_in, 2e-6, 1e-9)]
    netlist = deck("forge pdn", el, ["op", "print " + " ".join(f"v({n})" for n in free), "print i(v1)"])
    got = run_ngspice(netlist)
    metrics = [{"metric": k, "python": e, "ngspice": got.get(k), "rel_tol": r, "abs_tol": a,
                "passed": got.get(k) is not None and math.isclose(got[k], e, rel_tol=r, abs_tol=a)} for k, e, r, a in checks]
    if not all(m["passed"] for m in metrics):
        raise ArithmeticError("python/ngspice disagreement")
    roles = {"vin": "vin", **({"k": "k"} if with_diode else {})}
    if q == "node":
        roles[target] = "target"
    sig = signature_of(el, roles, ["pdn", q, with_diode])
    return text_row(f"forge-pdn{'d' if with_diode else ''}-{index:05d}", "pdn", "potencia", lang, head + ask, answer,
                    "Trilhas como resistências DC; cargas de corrente constante; regime permanente." if pt else
                    "Traces as DC resistances; constant-current loads; steady state.",
                    "forge-python-solver-vs-ngspice",
                    {"netlist": netlist, "netlist_sha256": hashlib.sha256(netlist.encode()).hexdigest(), "metrics": metrics,
                     "simulator": "ngspice-36"}, sig, "advanced")


def gen_pdnd(index, rng):
    return gen_pdn(index, rng, with_diode=True)


# ---------------------------------------------------------------- digital

GATES = {"AND": lambda a, b: a & b, "OR": lambda a, b: a | b, "NAND": lambda a, b: 1 - (a & b),
         "NOR": lambda a, b: 1 - (a | b), "XOR": lambda a, b: a ^ b, "XNOR": lambda a, b: 1 - (a ^ b)}
PYEXPR = {"AND": "({} and {})", "OR": "({} or {})", "NAND": "(not ({} and {}))", "NOR": "(not ({} or {}))",
          "XOR": "({} != {})", "XNOR": "({} == {})"}
DELAY = {"AND": 0.12, "OR": 0.12, "NAND": 0.08, "NOR": 0.09, "XOR": 0.15, "XNOR": 0.16, "NOT": 0.05}


def gen_logic(index, rng):
    inputs = sorted(rng.sample(list("abcdefgh"), rng.randint(2, 4)))
    signals, gates, unused = list(inputs), [], list(inputs)
    for _ in range(rng.randint(max(2, len(inputs) - 1), 7)):
        kind = rng.choice(list(GATES) + ["NOT"])
        out = f"n{len(gates) + 1}"
        first = rng.choice(unused or signals)
        if kind == "NOT":
            args = [first]
        else:
            others = [x for x in (unused if len(unused) > 1 else signals) if x != first]
            if not others:
                continue
            args = [first, rng.choice(others)]
        for a in args:
            if a in unused:
                unused.remove(a)
        gates.append((out, kind, args))
        signals.append(out)
        unused.append(out)
    if len(unused) != 1 or len(gates) < 2:
        raise ValueError("Unused input or dangling gate")
    out, kind, args = gates[-1]
    gates[-1] = ("y", kind, args)
    used = {a for _, _, args in gates for a in args}
    if not set(inputs) <= used or any(g[0] not in used for g in gates[:-1]):
        raise ValueError("Unused input or dangling gate")
    names = [g[0] for g in gates]

    def simulate(vec):  # implementation 1: gate-by-gate evaluation
        val = dict(zip(inputs, vec))
        for o, k, a in gates:
            val[o] = 1 - val[a[0]] if k == "NOT" else GATES[k](val[a[0]], val[a[1]])
        return val["y"]

    exprs = {i: i for i in inputs}  # implementation 2: expression substitution + Python eval
    for o, k, a in gates:
        exprs[o] = f"(not {exprs[a[0]]})" if k == "NOT" else PYEXPR[k].format(exprs[a[0]], exprs[a[1]])
    table1, table2 = [], []
    for vec in itertools.product((0, 1), repeat=len(inputs)):
        table1.append(simulate(vec))
        table2.append(int(bool(eval(exprs["y"], {"__builtins__": {}}, dict(zip(inputs, map(bool, vec)))))))
    if table1 != table2:
        raise ArithmeticError("Implementations disagree")
    if len(set(table1)) == 1:
        raise ValueError("Constant output")
    minterms = [i for i, b in enumerate(table1) if b]
    arrival = {i: 0.0 for i in inputs}
    for o, k, a in gates:
        arrival[o] = max(arrival[x] for x in a) + DELAY[k]

    def longest(sig):  # independent: enumerate every path back to the inputs
        if sig in inputs:
            return 0.0
        o, k, a = next(g for g in gates if g[0] == sig)
        return DELAY[k] + max(longest(x) for x in a)

    if not math.isclose(arrival["y"], longest("y")):
        raise ArithmeticError("Delay implementations disagree")
    lang = "pt" if index % 2 else "en"
    pt = lang == "pt"
    netlist = "; ".join(f"{o} = {k}({', '.join(a)})" for o, k, a in gates)
    q = rng.choice(("minterms", "delay"))
    if q == "minterms":
        prompt = ((f"Circuito combinacional com entradas {', '.join(inputs)} (MSB = {inputs[0]}): {netlist}. "
                   "Para quais combinações de entrada a saída y vale 1? Dê os mintermos.") if pt else
                  (f"Combinational circuit with inputs {', '.join(inputs)} (MSB = {inputs[0]}): {netlist}. "
                   "For which input combinations is y = 1? Give the minterms."))
        rows = ", ".join("".join(map(str, vec)) for vec, b in zip(itertools.product((0, 1), repeat=len(inputs)), table1) if b)
        answer = (f"Avaliando porta a porta todas as {2 ** len(inputs)} combinações: y = Σm({', '.join(map(str, minterms))}), "
                  f"ou seja, {inputs and ''.join(inputs)} ∈ {{{rows}}}." if pt else
                  f"Evaluating gate by gate over all {2 ** len(inputs)} combinations: y = Σm({', '.join(map(str, minterms))}), "
                  f"i.e. {''.join(inputs)} ∈ {{{rows}}}.")
    else:
        delays = ", ".join(f"{k} {DELAY[k] * 1000:g} ps" for k in sorted({g[1] for g in gates}))
        prompt = ((f"Circuito combinacional: {netlist}. Atrasos de propagação: {delays}. Qual é o atraso do caminho crítico até y e por quais sinais ele passa?") if pt else
                  (f"Combinational circuit: {netlist}. Propagation delays: {delays}. What is the critical-path delay to y, and through which signals does it run?"))
        path, sig = [], "y"
        while sig not in inputs:
            path.append(sig)
            o, k, a = next(g for g in gates if g[0] == sig)
            sig = max(a, key=lambda x: (arrival[x], x))
        path.append(sig)
        answer = (f"Propagando os tempos de chegada pela ordem topológica: atraso crítico = {arrival['y'] * 1000:.4g} ps, "
                  f"caminho {' → '.join(reversed(path))}." if pt else
                  f"Propagating arrival times in topological order: critical delay = {arrival['y'] * 1000:.4g} ps, "
                  f"path {' → '.join(reversed(path))}.")
    canon = min(json.dumps([[k, sorted(perm.get(x, x) for x in a) if k not in ("NOT",) else [perm.get(a[0], a[0])]]
                            for _, k, a in gates]) for perm in
                (dict(zip(inputs, p)) for p in itertools.permutations(inputs)))
    sigv = sha(["logic", q, canon])
    return text_row(f"forge-logic-{index:05d}", "logic", "digital", lang, prompt, answer,
                    "Lógica binária ideal; atrasos fixos por tipo de porta." if pt else "Ideal binary logic; fixed delay per gate type.",
                    "forge-dual-implementation", {"implementations": ["gate-simulation", "expression-eval"],
                                                  "agree": True, "result": minterms if q == "minterms" else arrival["y"]}, sigv)


STATES = ["idle", "wait", "run", "stop", "arm", "fire", "hold", "sync", "load", "done", "scan", "lock", "fault", "boot"]


def gen_fsm(index, rng):
    states = rng.sample(STATES, rng.randint(3, 5))
    table = {s: (rng.choice(states), rng.choice(states)) for s in states}
    outputs = {s: rng.randint(0, 1) for s in states}
    if len(set(outputs.values())) == 1:
        raise ValueError("Constant output")
    seq = [rng.randint(0, 1) for _ in range(rng.randint(6, 10))]
    start = states[0]
    cur, out1 = start, []  # implementation 1: dictionary walk
    for bit in seq:
        cur = table[cur][bit]
        out1.append(outputs[cur])
    idx = {s: i for i, s in enumerate(states)}  # implementation 2: index matrix
    nxt = [[idx[table[s][b]] for b in (0, 1)] for s in states]
    c, out2 = idx[start], []
    for bit in seq:
        c = nxt[c][bit]
        out2.append(outputs[states[c]])
    if out1 != out2 or states[c] != cur:
        raise ArithmeticError("FSM implementations disagree")
    lang = "pt" if index % 2 else "en"
    pt = lang == "pt"
    rows = "; ".join(f"{s} (z={outputs[s]}): x=0→{table[s][0]}, x=1→{table[s][1]}" for s in states)
    prompt = ((f"Máquina de Moore síncrona, estado inicial {start}. Tabela: {rows}. A entrada x recebe, um bit por borda de clock, "
               f"{''.join(map(str, seq))}. Qual é a sequência de saídas z após cada borda e o estado final?") if pt else
              (f"Synchronous Moore machine, initial state {start}. Table: {rows}. Input x receives, one bit per clock edge, "
               f"{''.join(map(str, seq))}. What is the output sequence z after each edge, and the final state?"))
    answer = ((f"Percorrendo a tabela borda a borda: z = {''.join(map(str, out1))}; estado final {cur}.") if pt else
              (f"Walking the table edge by edge: z = {''.join(map(str, out1))}; final state {cur}."))
    sigv = sha(["fsm", sorted((s, table[s], outputs[s]) for s in states), start, seq])
    return text_row(f"forge-fsm-{index:05d}", "fsm", "digital", lang, prompt, answer,
                    "Saída Moore lida após cada transição; sem metastabilidade." if pt else "Moore output read after each transition; no metastability.",
                    "forge-dual-implementation", {"implementations": ["dict-walk", "index-matrix"], "agree": True,
                                                  "result": {"z": out1, "final": cur}}, sigv)


# --------------------------------------------------------------- embedded

FIELDS = ["EN", "MODE", "PRESC", "CKDIV", "IRQEN", "DIR", "PULL", "SPEED", "ALT", "LOCK", "START", "STOP", "RST",
          "DMAEN", "CPOL", "CPHA", "LSBF", "SSM", "BR", "WL", "PAR", "PCE", "TE", "RE", "OVR", "HSEON", "PLLON", "SW",
          "HPRE", "PPRE", "TRIG", "EDGE", "GAIN", "OSR", "CAL", "SMP", "RES", "ALIGN", "CONT", "SCAN"]
REGS = ["CTRL", "CFGR", "CR", "MODER", "CCR", "ACR", "PCR", "TCR", "SCR", "ICR"]


def layout(rng, width=32):
    names = rng.sample(FIELDS, rng.randint(3, 6))
    fields, pos = [], 0
    for name in names:
        size = rng.randint(1, 4)
        pos += rng.randint(0, 3)
        if pos + size > width:
            break
        fields.append((name, pos, size))
        pos += size
    if len(fields) < 3:
        raise ValueError("Layout too small")
    return fields


def encode_shift(fields, values):  # implementation 1
    word = 0
    for name, pos, size in fields:
        if not 0 <= values[name] < 1 << size:
            raise ValueError(f"value out of range for {name} (max {(1 << size) - 1})")
        word |= values[name] << pos
    return word


def encode_bits(fields, values, width=32):  # implementation 2
    bits = ["0"] * width
    for name, pos, size in fields:
        b = format(values[name], f"0{size}b")
        for i, ch in enumerate(reversed(b)):
            bits[width - 1 - (pos + i)] = ch
    return int("".join(bits), 2)


def gen_regmap(index, rng):
    fields = layout(rng)
    reg = rng.choice(REGS)
    lang = "pt" if index % 2 else "en"
    pt = lang == "pt"
    spec = "; ".join(f"{n}[{p + s - 1}:{p}]" if s > 1 else f"{n}[{p}]" for n, p, s in fields)
    values = {n: rng.randrange(1 << s) for n, _, s in fields}
    word = encode_shift(fields, values)
    if word != encode_bits(fields, values):
        raise ArithmeticError("Encoders disagree")
    q = rng.choice(("encode", "decode"))
    if q == "encode":
        assign = ", ".join(f"{n} = {values[n]}" for n, _, _ in fields)
        prompt = (f"Registrador {reg} de 32 bits com campos {spec} (demais bits reservados em 0). Qual valor hexadecimal escrever para {assign}?" if pt else
                  f"32-bit register {reg} with fields {spec} (other bits reserved, write 0). What hex value encodes {assign}?")
        parts = " | ".join(f"({values[n]} << {p})" for n, p, _ in fields)
        answer = f"{reg} = {parts} = 0x{word:08X}."
    else:
        prompt = (f"Registrador {reg} de 32 bits com campos {spec}. A leitura retornou 0x{word:08X}. Quais são os valores dos campos?" if pt else
                  f"32-bit register {reg} with fields {spec}. A read returned 0x{word:08X}. What are the field values?")
        decoded = {n: (word >> p) & ((1 << s) - 1) for n, p, s in fields}
        alt = {n: int(format(word, "032b")[32 - p - s:32 - p], 2) for n, p, s in fields}
        if decoded != alt or decoded != values:
            raise ArithmeticError("Decoders disagree")
        answer = ("Aplicando (valor >> pos) & máscara: " if pt else "Applying (value >> pos) & mask: ") + \
            ", ".join(f"{n} = {decoded[n]}" for n, _, _ in fields) + "."
    sigv = sha(["regmap", q, sorted(fields)])
    return text_row(f"forge-regmap-{index:05d}", "regmap", "embarcados", lang, prompt, answer,
                    "Bits reservados escritos em 0; campos sem efeitos colaterais de escrita." if pt else "Reserved bits written as 0; no write side effects.",
                    "forge-dual-implementation", {"implementations": ["shift-mask", "bit-string"], "agree": True,
                                                  "result": f"0x{word:08X}"}, sigv)


def gen_bitops(index, rng):
    names = rng.sample(FIELDS, rng.randint(3, 5))
    bits = dict(zip(names, rng.sample(range(16), len(names))))
    start = rng.randrange(1 << 16)
    ops = [(rng.choice(("SET", "CLEAR", "TOGGLE")), rng.choice(names)) for _ in range(rng.randint(3, 6))]
    v = start  # implementation 1: integer ops
    for op, n in ops:
        m = 1 << bits[n]
        v = v | m if op == "SET" else v & ~m & 0xFFFF if op == "CLEAR" else v ^ m
    lst = [int(c) for c in format(start, "016b")][::-1]  # implementation 2: bit list
    for op, n in ops:
        b = bits[n]
        lst[b] = 1 if op == "SET" else 0 if op == "CLEAR" else 1 - lst[b]
    if v != int("".join(map(str, lst[::-1])), 2):
        raise ArithmeticError("Bit-op implementations disagree")
    lang = "pt" if index % 2 else "en"
    pt = lang == "pt"
    defs = ", ".join(f"{n} = bit {bits[n]}" for n in names)
    seq = "; ".join(f"{op} {n}" for op, n in ops)
    prompt = (f"Registrador de 16 bits com valor inicial 0x{start:04X}. Definições: {defs}. Operações em ordem: {seq}. Qual é o valor final?" if pt else
              f"16-bit register starting at 0x{start:04X}. Definitions: {defs}. Operations in order: {seq}. What is the final value?")
    c_ops = "; ".join(f"r {'|=' if op == 'SET' else '&= ~' if op == 'CLEAR' else '^='} (1u << {bits[n]})" for op, n in ops)
    answer = (f"Em C: {c_ops}. Resultado: 0x{v:04X}." if pt else f"In C: {c_ops}. Result: 0x{v:04X}.")
    sigv = sha(["bitops", [(op, n) for op, n in ops], sorted(bits.items())])
    return text_row(f"forge-bitops-{index:05d}", "bitops", "embarcados", lang, prompt, answer,
                    "Operações atômicas em sequência; registrador sem bits somente leitura." if pt else "Sequential operations; no read-only bits.",
                    "forge-dual-implementation", {"implementations": ["integer-ops", "bit-list"], "agree": True,
                                                  "result": f"0x{v:04X}"}, sigv)


# ---------------------------------------------------------------- routing

def make_grid(rng):
    w, h = rng.randint(6, 9), rng.randint(5, 8)
    density = rng.uniform(0.15, 0.35)
    layers = rng.choice((1, 2))
    grid = [[["x" if rng.random() < density else "o" for _ in range(w)] for _ in range(h)] for _ in range(layers)]
    s = (rng.randrange(h), rng.randrange(w))
    t = (rng.randrange(h), rng.randrange(w))
    if abs(s[0] - t[0]) + abs(s[1] - t[1]) < 4:
        raise ValueError("Pins too close")
    for g in grid:
        g[s[0]][s[1]] = g[t[0]][t[1]] = "o"
    return grid, s, t, layers


def route_dijkstra(grid, s, t, via):  # implementation 1
    layers, h, w = len(grid), len(grid[0]), len(grid[0][0])
    best = {(0, *s): (0, 0)}
    heap = [(0, 0, 0, *s)]
    while heap:
        cost, vias, l, r, c = heapq.heappop(heap)
        if (cost, vias) > best.get((l, r, c), (math.inf, 0)):
            continue
        if (r, c) == t:
            return cost, vias
        moves = [(l, r + dr, c + dc, 1, 0) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        moves += [(1 - l, r, c, via, 1)] if layers == 2 else []
        for nl, nr, nc, dcst, dv in moves:
            if 0 <= nr < h and 0 <= nc < w and grid[nl][nr][nc] == "o":
                key = (cost + dcst, vias + dv)
                if key < best.get((nl, nr, nc), (math.inf, 0)):
                    best[(nl, nr, nc)] = key
                    heapq.heappush(heap, (*key, nl, nr, nc))
    return None


def route_relax(grid, s, t, via):  # implementation 2: Bellman-Ford style relaxation
    layers, h, w = len(grid), len(grid[0]), len(grid[0][0])
    inf = (math.inf, math.inf)
    dist = {(l, r, c): inf for l in range(layers) for r in range(h) for c in range(w) if grid[l][r][c] == "o"}
    dist[(0, *s)] = (0, 0)
    changed = True
    while changed:
        changed = False
        for (l, r, c), d in list(dist.items()):
            if d == inf:
                continue
            for nb, step, dv in [((l, r + 1, c), 1, 0), ((l, r - 1, c), 1, 0), ((l, r, c + 1), 1, 0), ((l, r, c - 1), 1, 0),
                                 ((1 - l, r, c), via, 1)]:
                if nb in dist and nb != (l, r, c) and (d[0] + step, d[1] + dv) < dist[nb]:
                    dist[nb] = (d[0] + step, d[1] + dv)
                    changed = True
    ends = [dist.get((l, *t), inf) for l in range(layers)]
    found = min(ends)
    return None if found == inf else found


def gen_route(index, rng):
    grid, s, t, layers = make_grid(rng)
    via = rng.choice((2, 3, 4)) if layers == 2 else 0
    a, b = route_dijkstra(grid, s, t, via), route_relax(grid, s, t, via)
    if a != (b if b is None else tuple(b)):
        raise ArithmeticError("Router implementations disagree")
    lang = "pt" if index % 2 else "en"
    pt = lang == "pt"
    if a is None and rng.random() < 0.8:
        raise ValueError("Mostly keep routable cases")
    maps = " / ".join(
        (f"camada {k + 1}: " if pt else f"layer {k + 1}: ") + " ".join("".join(row) for row in g) for k, g in enumerate(grid))
    prompt = ((f"Roteamento em grade (linhas de cima para baixo, 'o' livre, 'x' bloqueado; movimentos ortogonais de custo 1"
               + (f"; via entre camadas custa {via}" if layers == 2 else "") + f"). {maps}. Pino S em (linha {s[0]}, coluna {s[1]}) na camada 1, "
               f"pino T em (linha {t[0]}, coluna {t[1]}), em qualquer camada. Qual é o custo mínimo da rota e quantas vias ela usa?") if pt else
              (f"Grid routing (rows top to bottom, 'o' free, 'x' blocked; orthogonal moves cost 1"
               + (f"; a via between layers costs {via}" if layers == 2 else "") + f"). {maps}. Pin S at (row {s[0]}, col {s[1]}) on layer 1, "
               f"pin T at (row {t[0]}, col {t[1]}) on any layer. What is the minimum route cost and how many vias does it use?"))
    if a is None:
        answer = ("Não há rota: os obstáculos separam S de T em todas as camadas." if pt else
                  "No route exists: the obstacles separate S from T on every layer.")
    else:
        answer = ((f"Busca de custo mínimo (Dijkstra, desempate por menos vias): custo {a[0]}, com {a[1]} via(s)." if pt else
                   f"Minimum-cost search (Dijkstra, ties broken by fewer vias): cost {a[0]}, using {a[1]} via(s)."))
    sigv = sha(["route", grid, s, t, via])
    return text_row(f"forge-route-{index:05d}", "route", "pcb", lang, prompt, answer,
                    "Grade uniforme; sem regras de espaçamento além das células bloqueadas." if pt else "Uniform grid; no spacing rules beyond blocked cells.",
                    "forge-dual-implementation", {"implementations": ["dijkstra", "bellman-ford-relaxation"], "agree": True,
                                                  "result": a}, sigv)


# ------------------------------------------------------------------ tools

SPICE_TOOL = tool_schema("spice_simulate", "Run a SPICE netlist in local ngspice 36 and return the printed/measured values.",
                         {"netlist": {"type": "string"}}, ["netlist"])
REG_TOOL = tool_schema("register_encode", "Encode named field values into a register word using its field layout.",
                       {"register": {"type": "string"}, "layout": {"type": "string"},
                        "values": {"type": "object", "additionalProperties": {"type": "integer"}}},
                       ["register", "layout", "values"])
ROUTE_TOOL = tool_schema("grid_route", "Find the minimum-cost orthogonal route on a 1- or 2-layer grid.",
                         {"layers": {"type": "array", "items": {"type": "string"}}, "source": {"type": "array"},
                          "target": {"type": "array"}, "via_cost": {"type": "integer"}},
                         ["layers", "source", "target", "via_cost"])


def gen_tool_spice(index, rng):
    gen = rng.choice((gen_dc, gen_ac, gen_rc))
    case = gen(index, rng)
    netlist = deck(f"forge tool {case.kind}", case.elements, case.commands)
    measured = run_ngspice(netlist)
    keys = [k for k, *_ in case.checks]
    result = {k: measured.get(k) for k in keys}
    if any(result[k] is None or not math.isclose(result[k], e, rel_tol=r, abs_tol=a) for k, e, r, a in case.checks):
        raise ArithmeticError("Tool output disagrees with the Python solver")
    lang = case.lang
    pt = lang == "pt"
    prompt = case.prompt + (" Use a ferramenta spice_simulate para obter os valores e responda com base no resultado." if pt else
                            " Use the spice_simulate tool to obtain the values and answer from its output.")
    final = (("Resultado da simulação: " if pt else "Simulation result: ") +
             "; ".join(f"{k} = {result[k]:.6g}" for k in keys) + ". " + case.answer.split(": ", 1)[-1])
    call = {"name": "spice_simulate", "arguments": {"netlist": netlist}}
    tool_result = {"status": "ok", "values": {k: float(f"{result[k]:.9g}") for k in keys}}
    return tool_row(f"forge-toolspice-{index:05d}", "toolspice", lang, prompt, [SPICE_TOOL], [call], [tool_result], final,
                    {"tool": "spice_simulate", "result": tool_result, "crosscheck": "independent python solver",
                     "netlist_sha256": hashlib.sha256(netlist.encode()).hexdigest()}, sha(["toolspice", case.signature]))


def gen_tool_reg(index, rng):
    fields = layout(rng)
    reg = rng.choice(REGS)
    spec = "; ".join(f"{n}[{p + s - 1}:{p}]" if s > 1 else f"{n}[{p}]" for n, p, s in fields)
    values = {n: rng.randrange(1 << s) for n, _, s in fields}
    failing = rng.random() < 0.25
    if failing:
        name, _, size = rng.choice(fields)
        values[name] = (1 << size) + rng.randrange(4)
    lang = "pt" if index % 2 else "en"
    pt = lang == "pt"
    try:
        word = encode_shift(fields, values)
        if word != encode_bits(fields, values):
            raise ArithmeticError("Encoders disagree")
        result = {"status": "ok", "value": f"0x{word:08X}"}
        final = (f"O valor a escrever em {reg} é {result['value']}." if pt else f"The value to write to {reg} is {result['value']}.")
    except ValueError as error:
        result = {"status": "error", "error": str(error)}
        final = (f"A ferramenta recusou a codificação: {error}. Nada foi escrito. Informe um valor válido para o campo." if pt else
                 f"The tool rejected the encoding: {error}. Nothing was written. Please provide a valid value for the field.")
    assign = ", ".join(f"{n} = {values[n]}" for n, _, _ in fields)
    prompt = (f"Preciso configurar o registrador {reg} (campos {spec}) com {assign}. Use register_encode e diga o valor a escrever." if pt else
              f"I need to configure register {reg} (fields {spec}) with {assign}. Use register_encode and tell me the value to write.")
    call = {"name": "register_encode", "arguments": {"register": reg, "layout": spec, "values": values}}
    return tool_row(f"forge-toolreg-{index:05d}", "toolreg", lang, prompt, [REG_TOOL], [call], [result], final,
                    {"tool": "register_encode", "result": result, "crosscheck": "bit-string encoder"},
                    sha(["toolreg", sorted(fields), failing]))


def gen_tool_route(index, rng):
    grid, s, t, layers = make_grid(rng)
    via = rng.choice((2, 3, 4)) if layers == 2 else 0
    a, b = route_dijkstra(grid, s, t, via), route_relax(grid, s, t, via)
    if a != (b if b is None else tuple(b)):
        raise ArithmeticError("Router implementations disagree")
    if a is None:
        raise ValueError("Keep routable tool cases")
    lang = "pt" if index % 2 else "en"
    pt = lang == "pt"
    rows = ["".join(" ".join("".join(r) for r in g)) for g in grid]
    prompt = (f"Roteie a ligação de S ({s[0]}, {s[1]}) na camada 1 até T ({t[0]}, {t[1]}) nas camadas {' / '.join(rows)} "
              f"('o' livre, 'x' bloqueado{f', via custa {via}' if layers == 2 else ''}). Use grid_route e informe custo e vias." if pt else
              f"Route the connection from S ({s[0]}, {s[1]}) on layer 1 to T ({t[0]}, {t[1]}) on layers {' / '.join(rows)} "
              f"('o' free, 'x' blocked{f', via costs {via}' if layers == 2 else ''}). Use grid_route and report cost and vias.")
    result = {"status": "ok", "cost": a[0], "vias": a[1]}
    call = {"name": "grid_route", "arguments": {"layers": rows, "source": list(s), "target": list(t), "via_cost": via}}
    final = (f"A rota mínima custa {a[0]} e usa {a[1]} via(s)." if pt else f"The minimum route costs {a[0]} and uses {a[1]} via(s).")
    return tool_row(f"forge-toolroute-{index:05d}", "toolroute", lang, prompt, [ROUTE_TOOL], [call], [result], final,
                    {"tool": "grid_route", "result": result, "crosscheck": "bellman-ford relaxation"},
                    sha(["toolroute", grid, s, t, via]))


GENERATORS = {"pdn": gen_pdn, "pdnd": gen_pdnd, "logic": gen_logic, "fsm": gen_fsm, "regmap": gen_regmap,
              "bitops": gen_bitops, "route": gen_route, "toolspice": gen_tool_spice, "toolreg": gen_tool_reg,
              "toolroute": gen_tool_route}
PLAN = {"pdn": 5000, "pdnd": 2500, "logic": 6000, "fsm": 4000, "regmap": 5000, "bitops": 4000, "route": 5000,
        "toolspice": 3000, "toolreg": 1500, "toolroute": 1500}


def attempt(payload):
    kind, seed, index = payload
    rng = random.Random(f"{seed}-x-{kind}-{index}")
    try:
        row = GENERATORS[kind](index, rng)
        return row, None
    except (ValueError, ArithmeticError, ZeroDivisionError, OverflowError, KeyError, IndexError, RuntimeError) as error:
        return None, f"{type(error).__name__}: {str(error)[:60]}"


def produce(output: Path, plan: dict, workers: int, seed=20261206, attempts_factor=5):
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init_worker,
                             initargs=(ngspice_command(),)) as pool:
        for kind, count in plan.items():
            done = output / f"expansion-{kind}.done"
            if done.exists():
                report[kind] = json.loads(done.read_text())
                continue
            started, kept, reasons, seen_sig, seen_shape = time.time(), 0, Counter(), set(), set()
            with (output / f"expansion-{kind}.jsonl").open("w", encoding="utf-8") as stream:
                for base in range(0, count * attempts_factor, 2000):
                    if kept >= count:
                        break
                    batch = [(kind, seed, i) for i in range(base, min(base + 2000, count * attempts_factor))]
                    for row, reason in pool.map(attempt, batch, chunksize=16):
                        if kept >= count:
                            break
                        if row is None:
                            reasons[reason] += 1
                            continue
                        form = shape(row["messages"][0]["content"])
                        if row["industrial_signature"] in seen_sig or form in seen_shape:
                            reasons["structural duplicate"] += 1
                            continue
                        seen_sig.add(row["industrial_signature"])
                        seen_shape.add(form)
                        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                        kept += 1
            summary = {"requested": count, "validated": kept, "rejections": dict(reasons),
                       "seconds": round(time.time() - started, 1)}
            done.write_text(json.dumps(summary, indent=2))
            report[kind] = summary
            print("expansion", kind, json.dumps(summary), flush=True)
    return report

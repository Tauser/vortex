"""VORTEX Forge · procedural circuit generation validated by two independent solvers.

Each case is produced from a seeded topology, solved in Python (nodal analysis,
Newton, eigen-decomposition) and simulated in ngspice. Only cases where every
checked quantity agrees within tolerance become candidates. Prompts only differ
when the circuit structure differs; canonical topology signatures reject
isomorphic duplicates before simulation.
"""

from __future__ import annotations

import argparse
import cmath
import hashlib
import itertools
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

from .examples import ORIGINAL, kickoff
from .forge_solvers import (GROUND, Element, ac_solve, bjt_currents, dc_solve, deck, init_worker, ngspice_command,
                            rc_transient, run_ngspice)
from .quality import shape

LETTERS = list("bcdfghjqtwxyz")
E12 = (1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2)
VOLTS = (3.3, 5, 9, 12, 15, 24, 48)
PREFIX = ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p"))
LICENSE = "Autoral; gerado proceduralmente pelo VORTEX Forge"


def fmt(value, unit="", lang="en", sig=4, prefix=True):
    text = f"{value:.{sig}g}"
    if prefix and value != 0 and unit not in ("°C", "K/W", "dB", "°", "%", ""):
        for scale, sign in PREFIX:
            if abs(value) >= scale * 0.9999:
                break
        scaled = f"{value / scale:.{sig}g}"
        if "e" not in scaled:
            text, unit = scaled, sign + unit
    if "e" in text:
        text = f"{value:.{sig - 1}e}"
    if lang == "pt":
        text = text.replace(".", ",")
    return f"{text} {unit}".strip()


def e12(rng, lo, hi):
    return rng.choice(E12) * 10 ** rng.randint(lo, hi)


def node_label(n, lang):
    return "GND" if n == GROUND else n


@dataclass
class Case:
    kind: str
    domain: str
    family: str
    lang: str
    level: str
    prompt: str
    answer: str
    assumptions: str
    elements: list
    commands: list
    checks: list  # (spice key, python value, rel_tol, abs_tol, scale)
    signature: str
    evidence: dict = field(default_factory=dict)


def canonical(edges, fixed_roles, free_nodes):
    """Isomorphism-invariant signature: minimum relabelling of free nodes."""
    best = None
    for perm in itertools.permutations(range(len(free_nodes))):
        name = {n: f"n{perm[i]}" for i, n in enumerate(free_nodes)} | fixed_roles
        form = tuple(sorted((kind, name[a], name[b]) if kind in "DI" else (kind, *sorted((name[a], name[b])))
                            for kind, a, b in edges))
        best = form if best is None or form < best else best
    return best, None


def signature_of(elements, roles, tag):
    fixed = {GROUND: "gnd", **roles}
    free = sorted({n for e in elements for n in e.nodes if n not in fixed})
    if len(free) > 7:
        raise ValueError("Too many nodes for canonical signature")
    edges = [(e.kind, e.nodes[0], e.nodes[-1]) for e in elements if e.kind != "Q"]
    form, _ = canonical(edges, fixed, free)
    return hashlib.sha256(json.dumps([tag, form]).encode()).hexdigest()


def relabel_role(elements, roles, node):
    """Name the role of the asked node in the canonical form by tagging it as a fixed role."""
    return {**roles, node: "target"}


# ------------------------------------------------------------- descriptions

def describe(elements, lang, units=None):
    units = units or {"R": "Ω", "L": "H", "C": "F", "V": "V", "I": "A"}
    parts = []
    for e in elements:
        a, b = (node_label(n, lang) for n in e.nodes[:2])
        if e.kind == "V":
            parts.append(f"{e.name} {'de' if lang == 'pt' else 'from'} {a} {'para' if lang == 'pt' else 'to'} {b}: {fmt(e.value, units['V'], lang)}")
        elif e.kind == "I":
            verb = "injeta" if lang == "pt" else "drives"
            into = ("de", "para") if lang == "pt" else ("from", "into")
            parts.append(f"{e.name} {verb} {fmt(e.value, units['I'], lang)} {into[0]} {a} {into[1]} {b}")
        elif e.kind == "D":
            desc = (f"{e.name} com anodo em {a} e catodo em {b} (IS = {e.p('IS'):.3g} A, N = {fmt(e.p('N'), '', lang)})"
                    if lang == "pt" else
                    f"{e.name} anode at {a}, cathode at {b} (IS = {e.p('IS'):.3g} A, N = {fmt(e.p('N'), '', lang)})")
            parts.append(desc)
        else:
            between = ("entre", "e") if lang == "pt" else ("between", "and")
            parts.append(f"{e.name} {between[0]} {a} {between[1]} {b}: {fmt(e.value, units[e.kind], lang)}")
    return "; ".join(parts)


def random_resistive(rng, n_free, extra, current_source=False, rlo=2, rhi=4):
    names = rng.sample(LETTERS, n_free + 1)
    src, free = names[0], names[1:]
    vertices = [src, *free, GROUND]
    forbidden = frozenset((src, GROUND))
    order = vertices[:]
    while frozenset(order[:2]) == forbidden:
        rng.shuffle(order)
    pairs = []
    for i in range(1, len(order)):
        choices = [order[j] for j in range(i) if frozenset((order[i], order[j])) != forbidden]
        pairs.append(frozenset((order[i], rng.choice(choices))))
    options = [frozenset(p) for p in itertools.combinations(vertices, 2)
               if frozenset(p) not in pairs and frozenset(p) != forbidden]
    rng.shuffle(options)
    pairs += options[:extra]
    for node in free:  # no dangling nodes: every free node joins at least two branches
        if sum(node in p for p in pairs) < 2:
            spare = [p for p in options if node in p and p not in pairs]
            if not spare:
                raise ValueError("Cannot avoid a dangling node")
            pairs.append(spare[0])
    rng.shuffle(pairs)
    elements = [Element("V1", "V", (src, GROUND), float(rng.choice(VOLTS)))]
    for k, pair in enumerate(pairs, 1):
        a, b = sorted(pair, key=lambda n: (n == GROUND, n))
        elements.append(Element(f"R{k}", "R", (a, b), e12(rng, rlo, rhi)))
    if current_source:
        target = rng.choice(free)
        elements.append(Element("I1", "I", (GROUND, target), e12(rng, -4, -3)))
    return elements, src, free


def mark(roles, *nodes, tag="t"):
    out = dict(roles)
    for k, n in enumerate(nodes):
        out[n] = f"{out.get(n, 'x')}/{tag}{k}"
    return out


def branch_current(volts, e):
    return (volts[e.nodes[0]] - volts[e.nodes[1]]) / e.value


def source_current(volts, elements, src):
    total = 0.0
    for e in elements:
        if e.kind == "R" and src in e.nodes:
            other = e.nodes[1] if e.nodes[0] == src else e.nodes[0]
            total += (volts[src] - volts[other]) / e.value
        elif e.kind == "D" and src in e.nodes:
            raise ValueError("Diode on source node not supported for source current")
    return total


def node_list(volts, free, lang):
    return "; ".join(f"V({n}) = {fmt(volts[n], 'V', lang)}" for n in free)


def op_commands(free, src=None):
    commands = ["op", "print " + " ".join(f"v({n})" for n in free)]
    if src is not None:
        commands.append("print i(v1)")
    return commands


def volt_checks(volts, free, rel=1e-6, abs_=1e-7):
    return [(f"v({n})", volts[n], rel, abs_) for n in free]


# ---------------------------------------------------------------- families

def gen_dc(index, rng):
    n_free = rng.randint(2, 5)
    elements, src, free = random_resistive(rng, n_free, rng.randint(0, 2), rng.random() < 0.35)
    volts = dc_solve(elements)
    lang = "pt" if index % 2 else "en"
    q = rng.choice(("node", "current", "power", "source"))
    resistors = [e for e in elements if e.kind == "R"]
    target = rng.choice(free)
    rr = rng.choice(resistors)
    roles = {src: "src"}
    domain, level = "circuitos", "intermediate"
    head = ("Circuito resistivo em regime DC com componentes ideais. Elementos: " if lang == "pt"
            else "DC resistive circuit with ideal components. Elements: ") + describe(elements, lang) + ". "
    solved = ("Com GND = 0 V e a fonte fixando V(" + src + "), a análise nodal (KCL nos nós livres) resulta em: "
              if lang == "pt" else "With GND = 0 V and the source fixing V(" + src + "), nodal analysis (KCL at the free nodes) gives: ")
    solved += node_list(volts, free, lang) + ". "
    if q == "node":
        roles = relabel_role(elements, roles, target)
        ask = f"Qual é a tensão do nó {target} em relação ao GND?" if lang == "pt" else f"What is the voltage of node {target} with respect to GND?"
        final = f"Resposta: V({target}) = {fmt(volts[target], 'V', lang)}."
    elif q == "current":
        i = branch_current(volts, rr)
        a, b = (node_label(n, lang) for n in rr.nodes)
        roles = mark(roles, *rr.nodes)
        ask = (f"Qual é a corrente em {rr.name}, no sentido de {a} para {b}?" if lang == "pt"
               else f"What current flows through {rr.name} from {a} to {b}?")
        final = (f"I({rr.name}) = (V({a}) − V({b}))/{rr.name} = {fmt(i, 'A', lang)}" +
                 (" (o sinal negativo indica sentido oposto)." if i < 0 and lang == "pt" else
                  " (negative sign: current flows the other way)." if i < 0 else "."))
    elif q == "power":
        i = branch_current(volts, rr)
        domain, roles = "fundamentos", mark(roles, *rr.nodes)
        ask = f"Qual potência é dissipada em {rr.name}?" if lang == "pt" else f"How much power does {rr.name} dissipate?"
        final = f"P({rr.name}) = I²·R = {fmt(i * i * rr.value, 'W', lang)}."
    else:
        i_src = source_current(volts, elements, src)
        domain = "fundamentos"
        ask = ("Qual corrente a fonte V1 fornece ao circuito e qual potência ela entrega?" if lang == "pt"
               else "What current does V1 deliver into the circuit, and what power does it supply?")
        final = (f"I(V1) = {fmt(i_src, 'A', lang)}; P(V1) = V·I = {fmt(i_src * volts[src], 'W', lang)}" +
                 (" (valor negativo: a fonte absorve potência)." if i_src < 0 and lang == "pt"
                  else " (negative: the source absorbs power)." if i_src < 0 else "."))
    checks = volt_checks(volts, free)
    commands = op_commands(free, src)
    if q == "source":
        checks.append(("i(v1)", -source_current(volts, elements, src), 1e-6, 1e-10))
    sig = signature_of(elements, roles, ["dc", q])
    return Case("dc", domain, "", lang, level, head + ask, solved + final,
                "Componentes ideais; fonte de tensão ideal; regime permanente DC." if lang == "pt"
                else "Ideal components; ideal voltage source; DC steady state.",
                elements, commands, checks, sig)


def gen_fault(index, rng):
    elements, src, free = random_resistive(rng, rng.randint(2, 4), rng.randint(0, 2), False, 2, 4)
    lang = "pt" if index % 2 else "en"
    resistors = [e for e in elements if e.kind == "R"]

    def faulted(target, mode):
        return [Element(e.name, e.kind, e.nodes, 1e12 if mode == "open" else 1e-3) if e is target else e
                for e in elements]

    target, mode = rng.choice(resistors), rng.choice(("open", "short"))
    observed = dc_solve(faulted(target, mode))
    measured = {n: float(f"{observed[n]:.4g}") for n in free}
    vsrc = elements[0].value
    margins = []
    for hyp in [(None, "none")] + [(r, m) for r in resistors for m in ("open", "short")]:
        if hyp == (target, mode):
            continue
        vv = dc_solve(elements if hyp[0] is None else faulted(*hyp))
        margins.append((max(abs(vv[n] - measured[n]) for n in free), hyp))
    gap, (closest, cmode) = min(margins, key=lambda m: m[0])
    if gap < 0.02 * vsrc:
        raise ValueError("Fault is not uniquely distinguishable from node voltages")
    words = {"open": ("aberto", "open"), "short": ("em curto", "shorted"), "none": ("sem falha", "no fault")}
    alt = (closest.name + " " if closest else "") + words[cmode][0 if lang == "pt" else 1]
    nominal = dc_solve(elements)
    if lang == "pt":
        prompt = ("Diagnóstico em bancada. Circuito DC nominal: " + describe(elements, lang) +
                  ". Valores nominais esperados: " + node_list(nominal, free, lang) +
                  ". Com a fonte ligada, o multímetro mede: " +
                  "; ".join(f"V({n}) = {fmt(measured[n], 'V', lang)}" for n in free) +
                  ". Supondo uma única falha (um resistor aberto ou em curto), qual componente falhou e de que modo?")
        answer = (f"{target.name} {words[mode][0]}. Com {target.name} {words[mode][0]} a análise nodal prevê "
                  + node_list(observed, free, lang) + ", coerente com as medidas. A hipótese alternativa mais próxima ("
                  + alt + f") difere em pelo menos {fmt(gap, 'V', lang)} em algum nó, acima da incerteza da medição.")
        assume = "Exatamente uma falha; aberto modelado como 1 TΩ e curto como 1 mΩ; medições com 4 algarismos significativos."
    else:
        prompt = ("Bench diagnosis. Nominal DC circuit: " + describe(elements, lang) +
                  ". Expected nominal values: " + node_list(nominal, free, lang) +
                  ". With the supply on, the meter reads: " +
                  "; ".join(f"V({n}) = {fmt(measured[n], 'V', lang)}" for n in free) +
                  ". Assuming a single fault (one resistor open or shorted), which component failed and how?")
        answer = (f"{target.name} {words[mode][1]}. With {target.name} {words[mode][1]}, nodal analysis predicts "
                  + node_list(observed, free, lang) + ", matching the readings. The closest alternative hypothesis ("
                  + alt + f") differs by at least {fmt(gap, 'V', lang)} at some node, beyond measurement resolution.")
        assume = "Exactly one fault; open modelled as 1 TΩ and short as 1 mΩ; readings to 4 significant figures."
    sig = signature_of(elements, mark({src: "src"}, *target.nodes), ["fault", mode])
    bad = faulted(target, mode)
    case = Case("fault", "diagnostico", "", lang, "advanced", prompt, answer, assume, bad, op_commands(free),
                volt_checks(observed, free), sig)
    case.evidence = {"fault": {"component": target.name, "mode": mode}, "closest_alternative": alt,
                     "separation_v": gap}
    return case


def gen_diode(index, rng):
    models = ((2.52e-9, 1.752), (1e-14, 1.0), (3e-7, 1.05), (1e-18, 2.0), (5e-12, 1.4))
    elements, src, free = random_resistive(rng, rng.randint(1, 4), rng.randint(0, 1), False, 2, 4)
    resistors = [e for e in elements if e.kind == "R"]
    count = 1 if len(resistors) < 3 else rng.randint(1, 2)
    picks = rng.sample(resistors, count)
    swapped = []
    for k, e in enumerate(elements):
        if e in picks:
            is_, n = rng.choice(models)
            a, b = e.nodes if rng.random() < 0.7 else e.nodes[::-1]
            swapped.append(Element(f"D{picks.index(e) + 1}", "D", (a, b), 0.0, (("IS", is_), ("N", n))))
        else:
            swapped.append(e)
    elements = swapped
    if not any(e.kind == "R" for e in elements):
        raise ValueError("Diode network needs a resistor")
    volts = dc_solve(elements)
    diodes = [e for e in elements if e.kind == "D"]
    d = rng.choice(diodes)
    vd = volts[d.nodes[0]] - volts[d.nodes[1]]
    from .forge_solvers import _diode
    i_d, _ = _diode(vd, d.p("IS"), d.p("N"))
    lang = "pt" if index % 2 else "en"
    state = ("conduz diretamente" if i_d > 1e-6 else "está bloqueado (corrente desprezível)") if lang == "pt" else \
            ("is forward conducting" if i_d > 1e-6 else "is blocking (negligible current)")
    head = ("Rede DC com diodos modelados pela equação de Shockley a 27 °C. Elementos: " if lang == "pt"
            else "DC network with diodes following the Shockley equation at 27 °C. Elements: ") + describe(elements, lang) + ". "
    ask = (f"Determine a tensão e a corrente de {d.name} (anodo→catodo)." if lang == "pt"
           else f"Find the voltage across and current through {d.name} (anode→cathode).")
    answer = (("Resolvendo KCL nos nós com Newton-Raphson (VT = 25,86 mV): " if lang == "pt"
               else "Solving KCL at the nodes with Newton-Raphson (VT = 25.86 mV): ") + node_list(volts, free, lang) +
              f". V({d.name}) = {fmt(vd, 'V', lang)}, I({d.name}) = {fmt(i_d, 'A', lang)}; {d.name} {state}.")
    free_nodes = [n for n in free]
    checks = volt_checks(volts, free_nodes, 2e-5, 2e-6)
    sig = signature_of(elements, mark({src: "src"}, *d.nodes), ["diode", sorted(e.p("N") for e in diodes)])
    return Case("diode", "componentes", "", lang, "advanced", head + ask, answer,
                "Diodo sem resistência série, capacitância ou ruptura; T = 27 °C; demais componentes ideais." if lang == "pt"
                else "Diode without series resistance, capacitance or breakdown; T = 27 °C; other components ideal.",
                elements, op_commands(free_nodes), checks, sig)


def gen_ac(index, rng):
    sections = rng.randint(1, 3)
    names = rng.sample(LETTERS, sections + 1)
    elements = [Element("V1", "V", (names[0], GROUND), 0.0, (("AC", 1.0),))]
    count = Counter()

    def make(kind, a, b):
        count[kind] += 1
        value = {"R": e12(rng, 2, 4), "C": e12(rng, -9, -7), "L": e12(rng, -5, -3)}[kind]
        return Element(f"{kind}{count[kind]}", kind, (a, b), value)

    for s in range(sections):
        elements.append(make(rng.choice("RRLC"), names[s], names[s + 1]))
        elements.append(make(rng.choice("RCCL"), names[s + 1], GROUND))
    if rng.random() < 0.3:
        elements.append(make("R", names[-1], GROUND))
    if sections >= 2 and rng.random() < 0.25:
        elements.append(make(rng.choice("RC"), names[0], names[2]))
    kinds = {e.kind for e in elements[1:]}
    if kinds <= {"R"}:
        raise ValueError("Filter needs a reactive element")
    rs = [e.value for e in elements if e.kind == "R"] or [1e3]
    cs = [e.value for e in elements if e.kind == "C"]
    ls = [e.value for e in elements if e.kind == "L"]
    corners = [1 / (2 * math.pi * r * c) for r in rs for c in cs] + [r / (2 * math.pi * l) for r in rs for l in ls]
    corners += [1 / (2 * math.pi * math.sqrt(l * c)) for l in ls for c in cs]
    freq = float(f"{rng.choice(corners) * rng.choice((0.25, 0.5, 1, 2, 4)):.2g}")
    if not 1 <= freq <= 5e7:
        raise ValueError("Frequency out of range")
    out = names[-1]
    h = ac_solve(elements, freq)[out]
    db, phase = 20 * math.log10(abs(h)), math.degrees(cmath.phase(h))
    if db < -60:
        raise ValueError("Attenuation too deep for a meaningful check")
    lang = "pt" if index % 2 else "en"
    head = ("Rede passiva excitada por V1 senoidal de 1 V de amplitude (referência de fase 0°). Elementos: " if lang == "pt"
            else "Passive network driven by a 1 V amplitude sinusoidal V1 (0° phase reference). Elements: ")
    shown = [e for e in elements if e.kind != "V"]
    ask = (f" Em f = {fmt(freq, 'Hz', lang)}, qual é o ganho V({out})/V1 em dB e sua fase?" if lang == "pt"
           else f" At f = {fmt(freq, 'Hz', lang)}, what are the gain V({out})/V1 in dB and its phase?")
    answer = (("Com impedâncias complexas (Z_L = jωL, Z_C = 1/(jωC)) e análise nodal: " if lang == "pt"
               else "Using complex impedances (Z_L = jωL, Z_C = 1/(jωC)) and nodal analysis: ") +
              f"|H| = {fmt(abs(h), '', lang)} = {fmt(db, 'dB', lang)}; ∠H = {fmt(phase, '°', lang)}.")
    commands = [f"ac lin 1 {freq:.12g} {freq:.12g}", f"print vdb({out}) vp({out})"]
    checks = [(f"vdb({out})", db, 0, 2e-4), (f"vp({out})", math.radians(phase), 0, 1e-5)]
    sig = signature_of(elements, {names[0]: "src", out: "out"}, ["ac", round(math.log10(freq), 1)])
    return Case("ac", "analogica", "", lang, "advanced", head + describe(shown, lang) + "." + ask, answer,
                "Componentes lineares ideais em regime senoidal permanente." if lang == "pt"
                else "Ideal linear components in sinusoidal steady state.",
                elements, commands, checks, sig)


def gen_rc(index, rng):
    elements, src, free = random_resistive(rng, rng.randint(1, 3), rng.randint(0, 1), False, 2, 4)
    for k, n in enumerate(free, 1):
        elements.append(Element(f"C{k}", "C", (n, GROUND), e12(rng, -9, -6), (("IC0", 1),)))
    _, tau, _ = rc_transient(elements, 0.0)
    t = float(f"{tau * rng.choice((0.3, 0.5, 1, 2, 3)):.2g}")
    vt, tau, vinf = rc_transient(elements, t)
    target = rng.choice(free)
    lang = "pt" if index % 2 else "en"
    head = ("Em t = 0 a fonte V1 é ligada (degrau) e todos os capacitores partem descarregados. Elementos: " if lang == "pt"
            else "At t = 0 the source V1 switches on (step) and every capacitor starts discharged. Elements: ")
    ask = (f" Qual é a tensão do nó {target} em t = {fmt(t, 's', lang)}?" if lang == "pt"
           else f" What is the voltage at node {target} at t = {fmt(t, 's', lang)}?")
    answer = (("Pelo modelo de estados C·dv/dt = −G·v + b, os valores finais são " if lang == "pt"
               else "From the state model C·dv/dt = −G·v + b, the final values are ") +
              "; ".join(f"V({n})(∞) = {fmt(vinf[n], 'V', lang)}" for n in free) +
              (f"; constante de tempo dominante {fmt(tau, 's', lang)}. Em t = {fmt(t, 's', lang)}: V({target}) = {fmt(vt[target], 'V', lang)}."
               if lang == "pt" else
               f"; dominant time constant {fmt(tau, 's', lang)}. At t = {fmt(t, 's', lang)}: V({target}) = {fmt(vt[target], 'V', lang)}."))
    commands = [f"tran {t / 4000:.6g} {t * 1.02:.6g} 0 {t / 4000:.6g} uic", f"meas tran vtarget find v({target}) at={t:.12g}"]
    checks = [("vtarget", vt[target], 2e-3, 1e-6)]
    sig = signature_of(elements, {src: "src", target: "target"}, ["rc", round(t / tau, 2)])
    return Case("rc", "fundamentos", "", lang, "advanced", head + describe(elements, lang) + "." + ask, answer,
                "Componentes ideais; degrau instantâneo; capacitores inicialmente em 0 V." if lang == "pt"
                else "Ideal components; instantaneous step; capacitors initially at 0 V.",
                elements, commands, checks, sig)


def gen_thermal(index, rng):
    devices = rng.randint(1, 4)
    shared = devices == 1 or rng.random() < 0.6
    elements, roles = [], {}
    ta = float(rng.choice((25, 35, 40, 50, 60)))
    elements.append(Element("VTA", "V", ("amb", GROUND), ta))
    sinks = ["s1"] if shared else [f"s{k}" for k in range(1, devices + 1)]
    rcount = Counter()

    def theta(a, b, lo, hi):
        rcount["R"] += 1
        return Element(f"R{rcount['R']}", "R", (a, b), float(f"{rng.uniform(lo, hi):.2g}"))

    for k in range(1, devices + 1):
        elements.append(Element(f"P{k}", "I", (GROUND, f"j{k}"), float(f"{rng.uniform(0.5, 25):.2g}")))
        elements.append(theta(f"j{k}", f"c{k}", 0.2, 4.0))
        elements.append(theta(f"c{k}", sinks[0] if shared else sinks[k - 1], 0.05, 1.0))
        if rng.random() < 0.25:
            elements.append(theta(f"c{k}", "amb", 15, 60))
    for s in sinks:
        elements.append(theta(s, "amb", 0.3, 6.0))
    if not shared and len(sinks) > 1 and rng.random() < 0.5:
        elements.append(theta(sinks[0], sinks[1], 0.5, 5.0))
    volts = dc_solve(elements)
    junctions = [f"j{k}" for k in range(1, devices + 1)]
    hot = max(junctions, key=lambda j: volts[j])
    if volts[hot] > 150.0:
        raise ValueError("Junction above 150 °C; unrealistic operating point")
    lang = "pt" if index % 2 else "en"
    q = rng.choice(("hot", "ambient"))
    units = {"R": "K/W", "V": "°C", "I": "W"}
    text = []
    for e in elements:
        if e.kind == "V":
            text.append(("Temperatura ambiente " if lang == "pt" else "Ambient temperature ") + fmt(ta, "°C", lang))
        elif e.kind == "I":
            text.append((f"dispositivo {e.nodes[1]} dissipa " if lang == "pt" else f"device {e.nodes[1]} dissipates ")
                        + fmt(e.value, "W", lang))
        else:
            text.append(f"θ {e.nodes[0]}–{e.nodes[1]} = {fmt(e.value, 'K/W', lang)}")
    head = ("Rede térmica em regime permanente (nós j = junção, c = encapsulamento, s = dissipador, amb = ambiente): "
            if lang == "pt" else
            "Steady-state thermal network (nodes j = junction, c = case, s = heatsink, amb = ambient): ") + "; ".join(text) + "."
    temps = "; ".join(f"T({j}) = {fmt(volts[j], '°C', lang)}" for j in junctions)
    tjmax = 150.0
    if q == "hot":
        ask = (" Qual junção fica mais quente e qual é sua temperatura?" if lang == "pt"
               else " Which junction runs hottest and at what temperature?")
        final = (f"A mais quente é {hot}, com {fmt(volts[hot], '°C', lang)}." if lang == "pt"
                 else f"The hottest is {hot}, at {fmt(volts[hot], '°C', lang)}.")
    else:
        margin = tjmax - (volts[hot] - ta)
        ask = (f" Mantidas as potências, qual é a temperatura ambiente máxima para nenhuma junção exceder {fmt(tjmax, '°C', lang)}?"
               if lang == "pt" else
               f" Keeping the same dissipation, what is the maximum ambient temperature so no junction exceeds {fmt(tjmax, '°C', lang)}?")
        final = (f"A elevação de {hot} sobre o ambiente é {fmt(volts[hot] - ta, 'K', lang, prefix=False)}; logo Ta,máx = {fmt(margin, '°C', lang)}."
                 if lang == "pt" else
                 f"The rise of {hot} above ambient is {fmt(volts[hot] - ta, 'K', lang, prefix=False)}; hence Ta,max = {fmt(margin, '°C', lang)}.")
    answer = (("Pelo análogo elétrico (potência ↔ corrente, temperatura ↔ tensão) e KCL nos nós térmicos: " if lang == "pt"
               else "Using the electrical analogue (power ↔ current, temperature ↔ voltage) and KCL at thermal nodes: ") + temps + ". " + final)
    free = sorted(n for n in volts if n not in (GROUND, "amb"))
    form = sorted((e.kind, e.nodes[0][0], e.nodes[1][0]) for e in elements)
    sig = hashlib.sha256(json.dumps(["thermal", q, devices, shared, form]).encode()).hexdigest()
    return Case("thermal", "potencia", "", lang, "advanced", head + ask, answer,
                "Resistências térmicas constantes; regime permanente; sem radiação ou dependência com a temperatura." if lang == "pt"
                else "Constant thermal resistances; steady state; no radiation or temperature dependence.",
                elements, op_commands(free), volt_checks(volts, free, 1e-6, 1e-6), sig)


def gen_cauer(index, rng):
    stages = rng.randint(1, 4)
    nodes = ["j"] + [f"n{k}" for k in range(1, stages)]
    elements = [Element("P1", "I", (GROUND, "j"), float(f"{rng.uniform(1, 40):.2g}"))]
    chain = nodes + [GROUND]
    for k in range(stages):
        elements.append(Element(f"R{k + 1}", "R", (chain[k], chain[k + 1]), float(f"{rng.uniform(0.1, 3):.2g}")))
        elements.append(Element(f"C{k + 1}", "C", (chain[k], GROUND), float(f"{rng.uniform(0.01, 50):.2g}"), (("IC0", 1),)))
    _, tau, _ = rc_transient(elements, 0.0)
    t = float(f"{tau * rng.choice((0.2, 0.5, 1, 2)):.2g}")
    rise, tau, final = rc_transient(elements, t)
    ta = float(rng.choice((25, 40, 55)))
    lang = "pt" if index % 2 else "en"
    desc = "; ".join(f"R{k + 1} = {fmt(elements[1 + 2 * k].value, 'K/W', lang)}, C{k + 1} = {fmt(elements[2 + 2 * k].value, 'J/K', lang, prefix=False)}"
                     for k in range(stages))
    if lang == "pt":
        prompt = (f"Modelo térmico Cauer de {stages} estágio(s) da junção j ao ambiente ({fmt(ta, '°C', lang)}): {desc}; "
                  f"cada capacitância térmica é referida ao ambiente. Em t = 0 o dispositivo passa a dissipar "
                  f"{fmt(elements[0].value, 'W', lang)} partindo do equilíbrio. Qual é a temperatura da junção em t = {fmt(t, 's', lang)}?")
        answer = (f"A elevação final é ΔT(∞) = P·ΣR = {fmt(final['j'], 'K', lang, prefix=False)} e a constante dominante é {fmt(tau, 's', lang)}. "
                  f"Resolvendo a rede RC por autovalores, ΔT(t) = {fmt(rise['j'], 'K', lang, prefix=False)}, logo Tj = {fmt(ta + rise['j'], '°C', lang)}.")
    else:
        prompt = (f"{stages}-stage Cauer thermal model from junction j to ambient ({fmt(ta, '°C', lang)}): {desc}; "
                  f"each thermal capacitance is referred to ambient. At t = 0 the device starts dissipating "
                  f"{fmt(elements[0].value, 'W', lang)} from equilibrium. What is the junction temperature at t = {fmt(t, 's', lang)}?")
        answer = (f"The final rise is ΔT(∞) = P·ΣR = {fmt(final['j'], 'K', lang, prefix=False)} and the dominant time constant is {fmt(tau, 's', lang)}. "
                  f"Solving the RC network by eigen-decomposition, ΔT(t) = {fmt(rise['j'], 'K', lang, prefix=False)}, so Tj = {fmt(ta + rise['j'], '°C', lang)}.")
    commands = [f"tran {t / 4000:.6g} {t * 1.02:.6g} 0 {t / 4000:.6g} uic", f"meas tran vtarget find v(j) at={t:.12g}"]
    sig = signature_of(elements, {"j": "j"}, ["cauer", stages, round(t / tau, 2)])
    return Case("cauer", "potencia", "", lang, "advanced", prompt, answer,
                "Parâmetros térmicos constantes; modelo Cauer referido ao ambiente; potência em degrau." if lang == "pt"
                else "Constant thermal parameters; Cauer model referred to ambient; step power.",
                elements, commands, [("vtarget", rise["j"], 2e-3, 1e-6)], sig)


def gen_bjt(index, rng):
    topo = rng.choice(("divider-re", "fixed", "feedback", "divider", "divider-re-load"))
    is_, bf = rng.choice((1e-15, 5e-15, 1e-14)), float(rng.choice((80, 100, 150, 200, 300)))
    vcc = float(rng.choice((9, 12, 15, 24)))
    el = [Element("VCC", "V", ("vcc", GROUND), vcc), Element("Q1", "Q", ("col", "base", "emi" if "re" in topo else GROUND), 0.0,
                                                            (("IS", is_), ("BF", bf)))]
    rc = e12(rng, 3, 3)
    el.append(Element("RC", "R", ("vcc", "col"), rc))
    if topo == "fixed":
        el.append(Element("RB", "R", ("vcc", "base"), e12(rng, 5, 5)))
    elif topo == "feedback":
        el.append(Element("RB", "R", ("col", "base"), e12(rng, 4, 5)))
    else:
        el += [Element("R1", "R", ("vcc", "base"), e12(rng, 4, 4)), Element("R2", "R", ("base", GROUND), e12(rng, 3, 4))]
    if "re" in topo:
        el.append(Element("RE", "R", ("emi", GROUND), e12(rng, 2, 3)))
    if topo.endswith("load"):
        el.append(Element("RL", "R", ("col", GROUND), e12(rng, 4, 4)))
    volts = dc_solve(el)
    emitter = el[1].nodes[2]
    ic, ib = bjt_currents(volts["base"] - volts[emitter], volts["base"] - volts["col"], is_, bf)
    vce = volts["col"] - volts[emitter]
    region = "ativa direta" if vce > 0.3 and ic > 0 else "saturação" if ic > 0 else "corte"
    region_en = {"ativa direta": "forward active", "saturação": "saturation", "corte": "cut-off"}[region]
    lang = "pt" if index % 2 else "en"
    parts = describe([e for e in el if e.kind in "VR"], lang)
    q = rng.choice(("ic", "vce", "region"))
    if lang == "pt":
        prompt = (f"Polarização de um NPN (topologia {topo}) modelado por Gummel-Poon com IS = {is_:.3g} A, BF = {bf:g}, BR = 1, "
                  f"sem Early, a 27 °C. Q1 tem coletor em col, base em base e emissor em {emitter if emitter != GROUND else 'GND'}. Elementos: {parts}. "
                  + {"ic": "Qual é a corrente de coletor?", "vce": "Qual é a tensão VCE?", "region": "Em que região o transistor opera?"}[q])
        answer = (f"Resolvendo KCL com as equações de transporte de Ebers-Moll: V(base) = {fmt(volts['base'], 'V', lang)}, "
                  f"V(col) = {fmt(volts['col'], 'V', lang)}, IB = {fmt(ib, 'A', lang)}, IC = {fmt(ic, 'A', lang)}, "
                  f"VCE = {fmt(vce, 'V', lang)}; região: {region}.")
    else:
        prompt = (f"Bias of an NPN (topology {topo}) using Gummel-Poon with IS = {is_:.3g} A, BF = {bf:g}, BR = 1, "
                  f"no Early effect, at 27 °C. Q1 has collector col, base base and emitter {emitter if emitter != GROUND else 'GND'}. Elements: {parts}. "
                  + {"ic": "What is the collector current?", "vce": "What is VCE?", "region": "In which region does the transistor operate?"}[q])
        answer = (f"Solving KCL with the Ebers-Moll transport equations: V(base) = {fmt(volts['base'], 'V', lang)}, "
                  f"V(col) = {fmt(volts['col'], 'V', lang)}, IB = {fmt(ib, 'A', lang)}, IC = {fmt(ic, 'A', lang)}, "
                  f"VCE = {fmt(vce, 'V', lang)}; region: {region_en}.")
    free = sorted(n for n in volts if n not in (GROUND, "vcc"))
    sig = hashlib.sha256(json.dumps(["bjt", topo, q]).encode()).hexdigest()
    return Case("bjt", "componentes", "", lang, "advanced", prompt, answer,
                "Modelo Gummel-Poon com parâmetros padrão do SPICE além de IS e BF; 27 °C." if lang == "pt"
                else "Gummel-Poon model with SPICE defaults besides IS and BF; 27 °C.",
                el, op_commands(free), volt_checks(volts, free, 5e-5, 5e-6), sig)


def gen_zreal(index, rng):
    count = rng.randint(1, 3)
    builders = []
    el = [Element("IT", "I", (GROUND, "t1"), 0.0, (("AC", 1.0),))]
    node_id = Counter()

    def internal():
        node_id["n"] += 1
        return f"i{node_id['n']}"

    def component(kind, k, a, b):
        if kind == "cap":
            c, esr, esl = e12(rng, -8, -5), e12(rng, -3, -1), e12(rng, -10, -9)
            m1, m2 = internal(), internal()
            el.extend([Element(f"C{k}", "C", (a, m1), c), Element(f"ESR{k}", "R", (m1, m2), esr), Element(f"ESL{k}", "L", (m2, b), esl)])
            return ("capacitor C{k} = {c}, ESR = {r}, ESL = {l}", {"c": fmt(c, "F"), "r": fmt(esr, "Ω"), "l": fmt(esl, "H")})
        if kind == "ind":
            l, dcr, cp = e12(rng, -7, -4), e12(rng, -3, -1), e12(rng, -12, -11)
            m1 = internal()
            el.extend([Element(f"L{k}", "L", (a, m1), l), Element(f"DCR{k}", "R", (m1, b), dcr), Element(f"CP{k}", "C", (a, b), cp)])
            return ("indutor L{k} = {l}, DCR = {r}, Cp = {c}", {"c": fmt(cp, "F"), "r": fmt(dcr, "Ω"), "l": fmt(l, "H")})
        r, ls = e12(rng, 0, 3), e12(rng, -9, -8)
        m1 = internal()
        el.extend([Element(f"R{k}", "R", (a, m1), r), Element(f"LS{k}", "L", (m1, b), ls)])
        return ("resistor R{k} = {r}, indutância parasita {l}", {"r": fmt(r, "Ω"), "l": fmt(ls, "H")})

    kinds = [rng.choice(("cap", "ind", "res")) for _ in range(count)]
    joint = rng.choice(("série", "paralelo")) if count > 1 else "único"
    if joint == "série":
        nodes = ["t1"] + [internal() for _ in range(count - 1)] + [GROUND]
        for k, kind in enumerate(kinds, 1):
            builders.append(component(kind, k, nodes[k - 1], nodes[k]))
    else:
        for k, kind in enumerate(kinds, 1):
            builders.append(component(kind, k, "t1", GROUND))
    reactive = [e for e in el if e.kind in "LC" and not e.name.startswith(("ESL", "LS", "CP"))]
    corner = []
    for e in el:
        if e.kind == "C" and not e.name.startswith("CP"):
            corner.append(1 / (2 * math.pi * math.sqrt(e.value * 1e-9)))
        if e.kind == "L" and e.name.startswith("L"):
            corner.append(1 / (2 * math.pi * math.sqrt(e.value * 1e-11)))
    freq = float(f"{(rng.choice(corner) if corner else 1e6) * rng.choice((0.01, 0.1, 0.5, 1, 2)):.2g}")
    z = ac_solve(el, freq)["t1"]
    lang = "pt" if index % 2 else "en"
    words = {"série": ("em série", "in series"), "paralelo": ("em paralelo", "in parallel"), "único": ("", "")}
    english = {"capacitor": "capacitor", "indutor": "inductor", "resistor": "resistor", "indutância parasita": "parasitic inductance"}
    texts = []
    for template, values in builders:
        if lang == "en":
            for a, b in english.items():
                template = template.replace(a, b)
        texts.append(template.format(k=len(texts) + 1, **{k: v.replace(".", ",") if lang == "pt" else v for k, v in values.items()}))
    joined = "; ".join(texts)
    nature = ("capacitivo" if z.imag < 0 else "indutivo") if lang == "pt" else ("capacitive" if z.imag < 0 else "inductive")
    if lang == "pt":
        prompt = (f"Componentes reais com parasitas ({joined}) ligados {words[joint][0]} entre os terminais t1 e GND. "
                  f"Qual é a impedância vista em t1 em f = {fmt(freq, 'Hz', lang)} (módulo e fase) e ela é capacitiva ou indutiva?").replace("  ", " ")
        answer = (f"Somando as impedâncias complexas de cada modelo (C + ESR + ESL em série; L + DCR em paralelo com Cp; R + L parasita): "
                  f"Z = {fmt(z.real, 'Ω', lang)} {'+' if z.imag >= 0 else '−'} j{fmt(abs(z.imag), 'Ω', lang)}, "
                  f"|Z| = {fmt(abs(z), 'Ω', lang)}, ∠Z = {fmt(math.degrees(cmath.phase(z)), '°', lang)}; comportamento {nature}.")
    else:
        prompt = (f"Real components with parasitics ({joined}) connected {words[joint][1]} between terminals t1 and GND. "
                  f"What impedance is seen at t1 at f = {fmt(freq, 'Hz', lang)} (magnitude and phase), and is it capacitive or inductive?").replace("  ", " ")
        answer = (f"Combining the complex impedance of each model (C + ESR + ESL in series; L + DCR in parallel with Cp; R + parasitic L): "
                  f"Z = {fmt(z.real, 'Ω', lang)} {'+' if z.imag >= 0 else '−'} j{fmt(abs(z.imag), 'Ω', lang)}, "
                  f"|Z| = {fmt(abs(z), 'Ω', lang)}, ∠Z = {fmt(math.degrees(cmath.phase(z)), '°', lang)}; {nature} behaviour.")
    commands = [f"ac lin 1 {freq:.12g} {freq:.12g}", "print vm(t1) vp(t1)"]
    checks = [("vm(t1)", abs(z), 1e-5, 1e-9), ("vp(t1)", cmath.phase(z), 0, 1e-5)]
    sig = hashlib.sha256(json.dumps(["zreal", sorted(kinds), joint, round(math.log10(freq), 1)]).encode()).hexdigest()
    return Case("zreal", "componentes", "", lang, "intermediate", prompt, answer,
                "Modelos lineares de parasitas; sem dependência de tensão, temperatura ou frequência nos parâmetros." if lang == "pt"
                else "Linear parasitic models; parameters independent of bias, temperature and frequency.",
                el, commands, checks, sig)


def gen_buck(index, rng):
    vin = float(rng.choice((5, 12, 24, 48)))
    duty = float(rng.choice((0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75)))
    f = float(rng.choice((100e3, 200e3, 250e3, 500e3, 1e6)))
    lval, cval, rload = e12(rng, -5, -4), e12(rng, -6, -5), e12(rng, 0, 1)
    t_per = 1 / f
    vout = duty * vin
    di = (vin - vout) * duty * t_per / lval
    dv = di / (8 * f * cval)
    if dv > 0.05 * vout or di > 2 * vout / rload:
        raise ValueError("Outside small-ripple CCM assumptions")
    iout = vout / rload
    tr = t_per / 2000
    pw = duty * t_per - tr
    el = [Element("VSW", "V", ("sw", GROUND), 0.0)]
    netlist_parts = [f"VSW sw 0 pulse(0 {vin:g} 0 {tr:.6g} {tr:.6g} {pw:.9g} {t_per:.9g})",
                     f"VS sw x 0", f"L1 x out {lval:.6g} ic={iout - di / 2:.9g}",
                     f"C1 out 0 {cval:.6g} ic={vout - 0:.9g}", f"RL out 0 {rload:.6g}"]
    lang = "pt" if index % 2 else "en"
    q = rng.choice(("di", "dv"))
    if lang == "pt":
        prompt = (f"Buck síncrono ideal em CCM: Vin = {fmt(vin, 'V', lang)}, D = {fmt(duty, '', lang)}, fs = {fmt(f, 'Hz', lang)}, "
                  f"L = {fmt(lval, 'H', lang)}, C = {fmt(cval, 'F', lang)}, carga {fmt(rload, 'Ω', lang)}. "
                  + ("Qual é a ondulação pico a pico da corrente no indutor?" if q == "di"
                     else "Qual é a ondulação pico a pico estimada da tensão de saída?"))
        answer = (f"Vout = D·Vin = {fmt(vout, 'V', lang)}; ΔIL = (Vin − Vout)·D/(fs·L) = {fmt(di, 'A', lang)}"
                  + (f"; ΔVout ≈ ΔIL/(8·fs·C) = {fmt(dv, 'V', lang)}." if q == "dv" else "."))
    else:
        prompt = (f"Ideal synchronous buck in CCM: Vin = {fmt(vin, 'V', lang)}, D = {fmt(duty, '', lang)}, fs = {fmt(f, 'Hz', lang)}, "
                  f"L = {fmt(lval, 'H', lang)}, C = {fmt(cval, 'F', lang)}, load {fmt(rload, 'Ω', lang)}. "
                  + ("What is the peak-to-peak inductor ripple current?" if q == "di"
                     else "What is the estimated peak-to-peak output ripple voltage?"))
        answer = (f"Vout = D·Vin = {fmt(vout, 'V', lang)}; ΔIL = (Vin − Vout)·D/(fs·L) = {fmt(di, 'A', lang)}"
                  + (f"; ΔVout ≈ ΔIL/(8·fs·C) = {fmt(dv, 'V', lang)}." if q == "dv" else "."))
    start, stop = 40 * t_per, 41 * t_per
    commands = [f"tran {t_per / 400:.6g} {stop:.9g} 0 {t_per / 400:.6g} uic",
                f"meas tran ripple_i pp i(vs) from={start:.9g} to={stop:.9g}",
                f"meas tran ripple_v pp v(out) from={start:.9g} to={stop:.9g}"]
    checks = [("ripple_i", di, 0.03, 1e-6)] + ([("ripple_v", dv, 0.12, 1e-6)] if q == "dv" else [])
    sig = hashlib.sha256(json.dumps(["buck", q]).encode()).hexdigest()
    case = Case("buck", "potencia", "", lang, "intermediate", prompt, answer,
                "Chaveamento ideal, componentes sem perdas, regime permanente CCM e pequena ondulação." if lang == "pt"
                else "Ideal switching, lossless components, CCM steady state and small ripple.",
                el, commands, checks, sig)
    case.evidence = {"raw_netlist": netlist_parts}
    return case


GENERATORS = {"dc": gen_dc, "fault": gen_fault, "diode": gen_diode, "ac": gen_ac, "rc": gen_rc,
              "thermal": gen_thermal, "cauer": gen_cauer, "bjt": gen_bjt, "zreal": gen_zreal, "buck": gen_buck}
PLAN = {"dc": 2400, "fault": 1700, "diode": 1500, "ac": 1700, "rc": 1400, "thermal": 400, "cauer": 120,
        "bjt": 60, "zreal": 300, "buck": 40}


def build_deck(case):
    raw = case.evidence.get("raw_netlist")
    if raw:
        lines = [f"* forge {case.kind}", *raw, ".options reltol=1e-6", ".control", "set numdgt=12", *case.commands, "quit", ".endc", ".end"]
        return "\n".join(lines) + "\n"
    return deck(f"forge {case.kind}", case.elements, case.commands)


def realize(payload):
    """Worker: simulate one case, compare, and build the candidate row."""
    case, identifier = payload
    netlist = build_deck(case)
    try:
        values = run_ngspice(netlist)
    except Exception as error:  # noqa: BLE001 - simulator diagnostics are reported, not raised
        return None, f"ngspice: {type(error).__name__}"
    metrics, passed = [], True
    for key, expected, rel, abs_ in case.checks:
        got = values.get(key)
        ok = got is not None and math.isfinite(got) and math.isclose(got, expected, rel_tol=rel, abs_tol=abs_)
        passed &= ok
        metrics.append({"metric": key, "python": expected, "ngspice": got, "rel_tol": rel, "abs_tol": abs_, "passed": ok})
    if not passed:
        return None, "python/ngspice disagreement"
    row = kickoff(identifier, case.domain, case.lang, case.level, "calculation", case.prompt, case.answer,
                  [ORIGINAL], case.family)
    row.update(subdomain=f"forge-{case.kind}", assumptions=[case.assumptions], license=LICENSE,
               validation_method="forge-python-solver-vs-ngspice",
               evidence=[{"netlist": netlist, "netlist_sha256": hashlib.sha256(netlist.encode()).hexdigest(),
                          "metrics": metrics, "simulator": "ngspice-36",
                          **{k: v for k, v in case.evidence.items() if k != "raw_netlist"}}],
               industrial_signature=case.signature)
    return row, None


def generate(kind, count, seed=20261205, attempts_factor=6):
    """Sequential, deterministic case generation with structural de-duplication."""
    seen_sig, seen_shape, out, reasons = set(), set(), [], Counter()
    for attempt in range(count * attempts_factor):
        if len(out) >= count:
            break
        rng = random.Random(f"{seed}-{kind}-{attempt}")
        try:
            case = GENERATORS[kind](attempt, rng)
        except (ValueError, ArithmeticError, ZeroDivisionError, OverflowError, KeyError, IndexError) as error:
            reasons[f"{type(error).__name__}: {str(error)[:60]}"] += 1
            continue
        form = shape(case.prompt)
        if case.signature in seen_sig or form in seen_shape:
            reasons["structural duplicate"] += 1
            continue
        if len(case.prompt) > 1600:
            reasons["prompt too long"] += 1
            continue
        seen_sig.add(case.signature)
        seen_shape.add(form)
        case.family = f"forge-{kind}-" + case.signature[:16]
        out.append((case, f"forge-{kind}-{attempt:05d}"))
    return out, reasons


def produce(output: Path, plan: dict, workers: int, seed=20261205):
    output.mkdir(parents=True, exist_ok=True)
    command = ngspice_command()
    report = {"seed": seed, "plan": plan, "families": {}}
    for kind, count in plan.items():
        target = output / f"procedural-{kind}.jsonl"
        if target.exists() and (output / f"procedural-{kind}.done").exists():
            report["families"][kind] = json.loads((output / f"procedural-{kind}.done").read_text())
            continue
        started = time.time()
        cases, reasons = generate(kind, count, seed)
        kept = 0
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init_worker,
                                 initargs=(command,)) as pool, target.open("w", encoding="utf-8") as stream:
            for row, reason in pool.map(realize, cases, chunksize=8):
                if row is None:
                    reasons[reason] += 1
                    continue
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                kept += 1
        summary = {"requested": count, "generated": len(cases), "validated": kept,
                   "rejections": dict(reasons), "seconds": round(time.time() - started, 1)}
        (output / f"procedural-{kind}.done").write_text(json.dumps(summary, indent=2))
        report["families"][kind] = summary
        print(kind, json.dumps(summary), flush=True)
    (output / "procedural-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    parser.add_argument("--scale", type=float, default=1.0, help="Multiply the default per-family plan")
    parser.add_argument("--only", nargs="*", choices=sorted(GENERATORS))
    args = parser.parse_args()
    plan = {k: max(1, int(v * args.scale)) for k, v in PLAN.items() if not args.only or k in args.only}
    produce(args.output, plan, args.workers)


if __name__ == "__main__":
    main()

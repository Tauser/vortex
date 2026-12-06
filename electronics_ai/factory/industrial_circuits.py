"""Analogue and power scenarios with bounded models and independent references."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import exp, pi, sqrt

from .examples import ORIGINAL, kickoff

OHMS = (680, 1000, 1500, 2200, 3300, 4700, 6800, 10000)
NODES = ("a", "b", "c", "d")
CORE_LINKS = tuple(combinations(NODES, 2))
FIXED = {"p": 12, "n": -3, "g": 0}
ENDS = (("a", "g"), ("b", "g"), ("c", "p"), ("d", "n"))


@dataclass(frozen=True)
class Branch:
    name: str
    a: str
    b: str
    ohm: int


def solve(branches, fixed):
    """Solve nodal equations in rational arithmetic with independent residual checks."""
    nodes = sorted({end for row in branches for end in (row.a, row.b)} - fixed.keys())
    index = {name: i for i, name in enumerate(nodes)}
    rank = len(index)
    matrix = [[Fraction(0) for _ in range(rank + 1)] for _ in nodes]
    for branch in branches:
        if branch.ohm <= 0 or branch.a == branch.b:
            raise ValueError("Invalid resistive network element")
        conductance = Fraction(1, branch.ohm)
        for node, other in ((branch.a, branch.b), (branch.b, branch.a)):
            if node not in index:
                continue
            row = matrix[index[node]]
            row[index[node]] += conductance
            if other in index:
                row[index[other]] -= conductance
            else:
                row[-1] += conductance * fixed[other]
    for col in range(rank):
        try:
            pivot = next(row for row in range(col, rank) if matrix[row][col])
        except StopIteration:
            raise ValueError("Floating or singular network") from None
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        divisor = matrix[col][col]
        matrix[col] = [value / divisor for value in matrix[col]]
        for row in range(rank):
            if row != col and matrix[row][col]:
                coefficient = matrix[row][col]
                matrix[row] = [
                    left - coefficient * right
                    for left, right in zip(matrix[row], matrix[col], strict=True)
                ]
    volts = {name: Fraction(value) for name, value in fixed.items()}
    volts.update({node: matrix[i][-1] for node, i in index.items()})
    flows = {}
    balance = dict.fromkeys(volts, Fraction(0))
    heat = Fraction(0)
    for branch in branches:
        current = (volts[branch.a] - volts[branch.b]) / branch.ohm
        flows[branch.name] = current
        balance[branch.a] += current
        balance[branch.b] -= current
        heat += branch.ohm * current ** 2
    delivered = sum(volts[rail] * balance[rail] for rail in fixed)
    if any(balance[node] for node in nodes) or delivered != heat:
        raise ArithmeticError("Circuit solution violates KCL or conservation of power")
    return volts, flows, balance, heat


def make_example(identifier, domain, family, language, kind, prompt, answer, assumptions, evidence):
    row = kickoff(identifier, domain, language, "advanced", "calculation", prompt, answer, [ORIGINAL], family)
    return dict(
        row, subdomain=kind, assumptions=[assumptions], evidence=[evidence], license="Autoral; uso interno",
        validation_method="fraction-nodal-with-kcl-and-power-balance",
    )


def decimal(value):
    return f"{float(value):.8g}"


def network_case(links, added, case_index):
    # The fixed terminal assignments make branch changes significant in the engineering task.
    specs = (("a", "p"), ("b", "n"), ("c", "g"), ("d", "g"), *links)
    if added is not None:
        specs += (added,)
    resistances = tuple(OHMS[(case_index * 3 + i * 5) % len(OHMS)] for i, _ in enumerate(specs))
    return tuple(Branch(f"R{i+1}", a, b, ohm) for i, ((a, b), ohm) in enumerate(zip(specs, resistances, strict=True)))


def network_variant(branches, identifier, family, case_index, task, language):
    overview = "; ".join(f"{r.name} {r.a}–{r.b} {r.ohm} Ω" for r in branches)
    pt = language == "pt"
    given = ("Os nós p, n e g são fixados em +12 V, −3 V e 0 V por fontes ideais. "
             "Cada entrada abaixo indica resistor, terminais e resistência."
             if pt else "Ideal sources fix p, n and g at +12 V, −3 V and 0 V. "
                        "Each item below lists a resistor, its terminals and its resistance.")
    assumptions = ("Regime DC. Resistor aberto é removido do circuito; a fonte ideal mantém os nós fixos."
                   if pt else "DC steady state, ideal fixed rails, and an open resistor is removed from the graph.")
    nominal_volts, flows, currents, heat = solve(branches, FIXED)
    measured = branches[-1]
    meter = "abcd"[(case_index + 1) % 4]
    mode = (case_index + task) % 6
    final_volts = nominal_volts
    changed = None
    if mode == 0:
        other = "abcd"[(case_index + 2) % 4]
        value = (nominal_volts[meter] - nominal_volts[other]) * 1000
        derivation = f"1000 × (V({meter}) − V({other}))"
        unit = "mV"
        kind = "differential-offset"
        request = (f"Um instrumento ideal mede {meter} menos {other}. Determine a tensão diferencial com sinal em mV."
                   if pt else f"An ideal meter measures {meter} minus {other}. Find the signed differential voltage in mV.")
    elif mode == 1:
        value = flows[measured.name] ** 2 * measured.ohm * 1000
        derivation = f"1000 × (V({measured.a}) − V({measured.b}))² / {measured.ohm} Ω"
        unit = "mW"
        kind = "branch-dissipation"
        request = (f"Para dimensionar {measured.name}, calcule sua dissipação DC em mW."
                   if pt else f"For sizing {measured.name}, find its DC dissipation in mW.")
    elif mode == 2:
        changed = tuple(branch for branch in branches if branch != measured)
        final_volts, *_ = solve(changed, FIXED)
        value = (final_volts[meter] - nominal_volts[meter]) * 1000
        derivation = f"1000 × ({decimal(final_volts[meter])} V − {decimal(nominal_volts[meter])} V)"
        unit = "mV"
        kind = "open-branch-signature"
        request = (f"Durante um teste {measured.name} abre. Determine em mV a variação de V({meter}), valor em falha menos nominal."
                   if pt else f"{measured.name} opens during test. Find the signed change in V({meter}), failed minus nominal, in mV.")
    elif mode == 3:
        changed = tuple(Branch(b.name, b.a, b.b, b.ohm * 2) if b == measured else b for b in branches)
        final_volts, *_ = solve(changed, FIXED)
        value = (final_volts[meter] - nominal_volts[meter]) * 1000
        derivation = f"1000 × ({decimal(final_volts[meter])} V − {decimal(nominal_volts[meter])} V)"
        unit = "mV"
        kind = "component-drift-signature"
        request = (f"O valor de {measured.name} duplica devido a uma falha de montagem. Calcule a variação assinada em V({meter}), em mV."
                   if pt else f"A wrong populated part doubles {measured.name}. Find the signed change in V({meter}) in mV.")
    elif mode == 4:
        value = heat * 1000
        derivation = "1000 × Σ((V(a) − V(b))² / R), " + ("somando cada ramo (a,b)" if pt else "summing over each branch (a,b)")
        unit = "mW"
        kind = "network-power-budget"
        request = ("Para um orçamento térmico preliminar, calcule a potência total dissipada pelos resistores em mW."
                   if pt else "For a preliminary thermal budget, find the total resistor dissipation in mW.")
    else:
        value = currents["n"] * 1000
        neighbors = [(r.b if r.a == "n" else r.a, r.ohm) for r in branches if "n" in (r.a, r.b)]
        terms = " + ".join(f"(V(n) − V({node})) / {ohm} Ω" for node, ohm in neighbors)
        derivation = f"1000 × [{terms}]"
        unit = "mA"
        kind = "negative-rail-current"
        request = ("Determine a corrente no terminal da fonte de −3 V em mA, positiva quando sai do nó n para a rede."
                   if pt else "Find current at the −3 V rail in mA, positive when flowing out of n into the network.")
    measured_volts = ", ".join(f"V({key}) = {decimal(nominal_volts[key])} V" for key in NODES)
    if changed is not None:
        measured_volts += f"; V({meter}) " + ("em falha" if pt else "after fault") + f" = {decimal(final_volts[meter])} V"
    result = decimal(value)
    method = ("Aplicando KCL nos quatro nós, obtém-se"
              if pt else "Applying KCL at the four nodes gives")
    answer = f"{method} {measured_volts}. {'Cálculo' if pt else 'Calculation'}: {derivation} = {result} {unit}."
    evidence = {
        "model": "resistive DC",
        "observed_quantity": kind,
        "topology_fixed_volts": FIXED,
        "nominal_branches": [vars(branch) for branch in branches],
        "changed_branches": [vars(branch) for branch in changed] if changed is not None else None,
        "exact_result": str(value), "unit": unit, "verified_invariants": ["KCL", "power balance"],
    }
    return make_example(
        f"{identifier}-{mode}", "analogica", family, language, kind, f"{given} {request}\n{overview}",
        answer, assumptions, evidence,
    )


def network_candidates(tier):
    modes = ((size, links) for size in (2, 3, 4, 5) for links in combinations(CORE_LINKS, size))
    for index, (_, links) in enumerate(modes):
        if len({node for pair in links for node in pair}) < 4:
            continue
        for design, added in enumerate((None, *ENDS[:3]) if tier == 1 else (None, *ENDS)):
            # Preserve the source group for tasks on the very same installed network.
            family = f"industrial-analog-network-{index:03d}"
            identifier = f"{family}-{design}"
            branches = network_case(links, added, index + 19 * design)
            for task in range(2 if tier == 1 else 3):
                language = "pt" if (index + design + task) % 2 == 0 else "en"
                yield network_variant(branches, identifier, family, index + design, task, language)


@dataclass(frozen=True)
class FormulaTask:
    key: str
    group: str
    domain: str
    fields: str
    equation: str
    unit: str
    pt: str
    en: str
    assumptions_pt: str
    assumptions_en: str
    oracle: object
    settings: tuple[tuple, ...]


ANALOG = (
    FormulaTask("hp-amplitude", "passive-filter", "analogica", "r:kohm c:nF f:kHz v:V",
        "v/sqrt(1+(1/(2*pi*r*c*f))**2)", "V",
        "Uma senoide de amplitude {v} a {f} atravessa um capacitor série {c} e chega ao resistor {r} para terra. Determine a amplitude no resistor.",
        "A sine source with amplitude {v} at {f} drives series capacitor {c} and shunt resistor {r}. Find the steady-state amplitude at the resistor.",
        "Fonte ideal e carga do instrumento desprezível.", "Ideal source and an unloaded, linear measurement.",
        lambda r, c, f, v: v*(x := 2*pi*r*c*f/1000)/sqrt(1+x*x),
        ((22, 33, 0.17, 1.6), (8.2, 12, 2.4, 0.8), (47, 2.2, 18, 2.3))),
    FormulaTask("sallen-key-q", "sallen-key", "analogica", "r1:kohm r2:kohm c1:nF c2:nF",
        "sqrt(r1*r2*c1*c2)/((r1+r2)*c2)", "",
        "Num Sallen–Key passa-baixas unitário, {r1} e {r2} estão em série com a entrada do buffer. {c1} une o nó intermediário à saída; {c2} une a entrada ao terra. Determine o fator Q.",
        "A unity-gain Sallen–Key has {r1} and {r2} in series to the buffer input. Capacitor {c1} joins their midpoint to buffer output; {c2} shunts the input. Find the pole Q.",
        "Seguidor ideal e orientação indicada dos capacitores.", "Ideal unity buffer and stated capacitor orientation.",
        lambda a, b, c, d: sqrt(a*b)*sqrt(c/d)/(a+b),
        ((12, 27, 18, 8.2), (39, 6.8, 6.8, 3.3), (18, 18, 22, 3.3))),
    FormulaTask("sallen-key-f0", "sallen-key", "analogica", "r1:kohm r2:kohm c1:nF c2:nF",
        "1/(2*pi*sqrt(r1*r2*c1*c2))", "kHz",
        "Um filtro Sallen–Key ideal tem resistores {r1}, {r2} e capacitores {c1}, {c2}. Determine a frequência natural dos polos.",
        "An ideal Sallen–Key uses {r1}, {r2}, {c1} and {c2}. Determine the pole natural frequency in kHz.",
        "A frequência natural dos polos não pressupõe pico de resposta.", "Natural pole frequency need not coincide with a response peak.",
        lambda a, b, c, d: 1000/(2*pi*sqrt(a*c)*sqrt(b*d)),
        ((11, 4.7, 6.8, 15), (7.5, 12, 18, 39), (32, 47, 10, 6.2))),
    FormulaTask("three-opamp-instrumentation", "instrumentation", "analogica", "r:kohm rg:kohm k: vp:V vn:V",
        "(1+2*r/rg)*k*(vp-vn)", "mV",
        "Em um amplificador de instrumentação de três operacionais, cada realimentação inicial é {r}, {rg} liga os nós inversores iniciais e a etapa diferencial tem ganho {k}. Determine a saída para entradas positiva {vp} e negativa {vn}.",
        "A three-op-amp instrumentation amplifier has feedback {r} on each front stage, gain resistor {rg} between their inverting inputs and difference-stage gain {k}. Compute output for positive input {vp} and negative input {vn}.",
        "Componentes emparelhados, referência de saída em 0 V e sem saturação.", "Matched components, zero output reference and linear operation.",
        lambda r, rg, k, vp, vn: (vp-vn)*1000*k+(vp-vn)*2000*k*r/rg,
        ((15, 8.2, 1, 1.509, 1.5), (39, 50, 2, 1.02, 1.03), (20, 11, 0.8, 0.8, 0.787))),
    FormulaTask("one-pole-noise", "analog-noise", "analogica", "density:V2/Hz cutoff:kHz",
        "sqrt(density*pi*cutoff/2)", "uV",
        "Uma densidade espectral de ruído branca unilateral {density} atravessa um passa-baixas de um polo, ganho DC unitário e corte {cutoff}. Encontre o ruído eficaz de saída.",
        "Flat one-sided input voltage noise PSD {density} drives a unity-DC-gain one-pole low-pass with cutoff {cutoff}. Calculate the integrated RMS output noise.",
        "Banda equivalente de ruído igual a π/2 vezes a frequência de corte.", "Noise equivalent bandwidth equals π/2 times the cutoff.",
        lambda density, cutoff: 1e6*sqrt(density*(500*pi*cutoff)),
        ((1.21e-16, 4.7), (5.76e-16, 0.8), (2.5e-15, 19))),
    FormulaTask("photodiode-shot-noise", "photodiode", "analogica", "q:C ip:uA band:kHz rt:kohm",
        "rt*sqrt(2*q*ip*band)", "uV",
        "Fotodiodo com corrente DC total {ip}, carga elementar {q}, banda equivalente {band} e transimpedância {rt}. Determine o ruído shot eficaz de saída.",
        "Given total photodiode DC current {ip}, charge {q}, equivalent bandwidth {band} and transimpedance {rt}, find the output RMS shot noise.",
        "Despreze ruídos do circuito e multiplicação interna.", "Ignore thermal and circuit noise and internal avalanche gain.",
        lambda q, ip, band, rt: 1e9*rt*sqrt(2*q*ip*band/1000),
        ((1.6022e-19, 5.1, 20, 47), (1.6022e-19, 0.6, 2.7, 330), (1.6022e-19, 12, 380, 8.2))),
    FormulaTask("adc-acquisition-error", "adc-circuit", "analogica", "r:kohm c:pF t:ns v:V",
        "v*exp(-t/(r*c))", "mV",
        "A amostragem liga {c} à fonte por resistência efetiva {r}. A diferença inicial é {v}; a janela dura {t}. Calcule o erro residual.",
        "Sampling capacitor {c} sees total source resistance {r}, initial voltage difference {v} and acquisition time {t}. Find residual error.",
        "Equivalente RC linear sem injeção de carga da chave.", "Linear RC model and no switch charge injection.",
        lambda r, c, t, v: 1000*v/exp(t/r/c),
        ((1.6, 19, 240, 2.4), (8.2, 23, 1500, 3.3), (2.2, 42, 400, 0.8))),
    FormulaTask("bjt-emitter-degeneration", "bjt-small-signal", "analogica", "gm:mA/V rc:kohm rl:kohm re:ohm",
        "-gm*(rc*rl/(rc+rl))/(1+gm*re)", "",
        "Em emissor comum, o BJT tem gm={gm}, resistor de coletor {rc}, carga AC {rl} e degeneração de emissor {re}. Calcule o ganho incremental de tensão.",
        "A common-emitter BJT has gm={gm}, collector resistor {rc}, AC load {rl} and unbypassed emitter degeneration {re}. Find its incremental voltage gain.",
        "Beta elevado, carga e coletor em paralelo no modelo AC, efeito Early desprezado.", "Large beta, parallel AC load and collector resistances, and no Early effect.",
        lambda gm, rc, rl, re: -(1/(1/(gm*rc)+1/(gm*rl)))/(1+gm*re/1000),
        ((30, 3.3, 12, 120), (50, 4.7, 8.2, 220), (19, 1.8, 6.8, 33))),
    FormulaTask("opamp-offset-budget", "offset-budget", "analogica", "gain: vos:uV ib:nA mismatch:kohm",
        "gain*(vos+ib*mismatch)", "mV",
        "Uma etapa tem ganho de ruído {gain}, offset de entrada {vos}, polarização {ib} e diferença de resistências de Thévenin {mismatch}. Estime o offset de saída no pior sentido.",
        "With noise gain {gain}, input offset {vos}, bias current {ib} and Thevenin-resistance mismatch {mismatch}, bound the worst-direction output offset.",
        "Modele correntes de polarização iguais e some as contribuições no mesmo sentido.", "Assume equal bias currents and add contributions in the same direction.",
        lambda g, v, i, r: g*v/1000+g*i*r/1000,
        ((12, 230, 40, 3.3), (4, 120, 80, 4.7), (28, 75, 10, 8.2))),
    FormulaTask("cascaded-rms-noise", "cascaded-noise", "analogica", "e1:uV e2:uV g1: g2:",
        "g2*sqrt((g1*e1)**2+e2**2)", "uV",
        "As etapas em cascata têm ganhos {g1}, {g2} e ruídos RMS referidos às suas entradas {e1}, {e2}. Determine o ruído eficaz na saída final.",
        "Stages in cascade have gains {g1}, {g2} and input-referred RMS noise {e1}, {e2}, respectively. Calculate final output-referred RMS noise.",
        "Ruídos não correlacionados na mesma banda.", "Uncorrelated noise over the same effective bandwidth.",
        lambda a, b, g1, g2: sqrt((g2*g1*a)**2+(g2*b)**2),
        ((3.2, 8.1, 6, 2), (1.1, 7.4, 16, 0.6), (9.7, 2.7, 0.5, 12))),
    FormulaTask("mosfet-source-follower", "mosfet-small-signal", "analogica", "gm:mA/V ro:kohm rs:kohm rl:kohm",
        "gm/(gm+1/ro+1/rs+1/rl)", "",
        "Um seguidor MOSFET tem gm={gm}; ro={ro}, polarização {rs} e carga {rl} ligam efetivamente a saída ao terra AC. Estime o ganho incremental.",
        "A MOSFET source follower has gm={gm}; ro={ro}, bias resistance {rs}, and load {rl} all shunt to AC ground. Estimate its incremental voltage gain.",
        "Alimentação em terra AC e efeito de corpo desprezado.", "Supply is AC ground and body effect is neglected.",
        lambda gm, ro, rs, rl: 1/(1+(1/ro+1/rs+1/rl)/gm),
        ((3.1, 102, 3.3, 12), (6.1, 25, 12, 4.7), (1.3, 68, 8.2, 100))),
)



POWER = (
    FormulaTask("buck-cap-esr-ripple", "buck-filter-ripple", "potencia", "delta:A f:kHz c:uF esr:mohm",
        "delta/(8*f*c)+delta*esr", "mV",
        "Num buck CCM, a ondulação pico a pico do indutor é {delta}, frequência {f}, capacitância {c} e ESR {esr}. Some os picos das contribuições para uma estimativa conservadora de ondulação de saída.",
        "A CCM buck has inductor ripple {delta}, frequency {f}, capacitance {c} and ESR {esr}. Bound the peak-to-peak output ripple by adding the separate contributions.",
        "Corrente de ondulação triangular. As duas contribuições não precisam atingir pico juntas.",
        "Triangular ripple current. Individual peaks need not coincide.",
        lambda delta, f,c,r: delta*(r+125000/(f*c)),
        ((0.8, 400, 47, 25), (1.7, 220, 120, 15), (0.42, 1000, 22, 40))),
    FormulaTask("buck-triangular-high-side-rms", "buck-switch-current", "potencia", "i:A delta:A d:",
        "sqrt(d*(i**2+delta**2/12))", "A",
        "O buck trabalha em CCM a corrente média de indutor {i}, ondulação triangular pico a pico {delta} e duty {d}. Calcule a corrente eficaz na chave superior ao longo de todo o período.",
        "A CCM buck runs at average inductor current {i}, triangular peak-to-peak ripple {delta}, and duty {d}. Calculate full-period high-side switch RMS current.",
        "Só a chave superior conduz essa corrente dentro da fração ativa.",
        "The high-side switch conducts inductor current only in its active interval.",
        lambda i,da,d: sqrt(d*((i-da/2)**2+(i-da/2)*(i+da/2)+(i+da/2)**2)/3),
        ((1.6, 0.64, 0.3), (3.2, 0.81, 0.6), (5, 1.05, 0.78))),
    FormulaTask("buck-pair-conduction", "buck-switch-current", "potencia", "i:A delta:A d: rh:mohm rl:mohm",
        "(i**2+delta**2/12)*(d*rh+(1-d)*rl)", "mW",
        "Num buck síncrono CCM, {i} é a corrente média e {delta} a ondulação pico a pico. Com duty {d} e resistências das chaves {rh} e {rl}, estime a perda de condução total.",
        "A CCM synchronous buck has average current {i}, peak-to-peak ripple {delta}, duty {d} and upper/lower channel resistances {rh} and {rl}. Find total conduction loss.",
        "Apenas perdas de canal em regime permanente.", "Channel conduction only at the stated temperature.",
        lambda i, da, d, h, l: (i*i+da*da/12)*(h*d) + (i*i+da*da/12)*(l*(1-d)),
        ((1.6, 0.64, 0.3, 35, 20), (3.2, 0.81, 0.6, 14, 38), (5, 1.05, 0.78, 25, 27))),
    FormulaTask("buck-input-cap-rms", "buck-input-filter", "potencia", "i:A d:",
        "i*sqrt(d*(1-d))", "A",
        "Um buck retira da entrada pulsos retangulares de amplitude {i} na fração {d}. A fonte entrega o valor médio. Determine a corrente eficaz alternada do capacitor de entrada.",
        "A buck draws rectangular input pulses of amplitude {i} at duty {d}. The source supplies the average. Find RMS AC current in the input capacitor.",
        "Ondulação do indutor e ondulação da fonte desprezíveis.", "Neglect inductor ripple and source AC contribution.",
        lambda i,d: sqrt(d*(i-i*d)**2+(1-d)*(i*d)**2),
        ((2.6, 0.45), (7.2, 0.12), (1.05, 0.6))),
    FormulaTask("buck-boundary-load", "buck-boundary", "potencia", "v:V d: l:uH f:kHz",
        "v*d*(1-d)/(2*l*f)", "A",
        "Buck ideal: entrada {v}, duty {d}, indutor {l} e frequência {f}. Qual corrente de carga corresponde ao limite entre CCM e DCM?",
        "An ideal buck operates at input {v}, duty {d}, inductance {l} and frequency {f}. Find the load current at the CCM/DCM boundary.",
        "Na fronteira, o vale da corrente do indutor é zero.", "At the boundary the inductor current switches through zero at its valley.",
        lambda v,d,l,f: 500*(v-v*d)*d/l/f,
        ((19, 0.26, 15, 380), (9, 0.45, 39, 260), (28, 0.55, 22, 180))),
    FormulaTask("boost-channel-loss", "boost-channel-ccm", "potencia", "load:A d: r:mohm",
        "(load/(1-d))**2*d*r", "mW",
        "Um boost CCM alimenta carga {load} com duty {d}. A chave tem Rds(on)={r}. Estime perda de condução da chave usando o balanço de corrente na saída.",
        "A CCM boost supplies {load} at duty {d}. Switch Rds(on) is {r}. Estimate switch conduction loss using output current balance.",
        "Ondulação do indutor pequena e conversão ideal para calcular a corrente.", "Small inductor ripple and ideal current balance.",
        lambda i,d,r: r*d*(i*i)/(1-2*d+d*d),
        ((0.7, 0.38, 27), (0.15, 0.65, 18), (1.5, 0.22, 45))),
    FormulaTask("boost-off-slew", "boost-inductor-off", "potencia", "vi:V vo:V vf:V l:uH",
        "(vi-vo-vf)/l", "A/us",
        "Durante o intervalo desligado de um boost, o indutor {l} liga entrada {vi} ao diodo cuja queda é {vf}; a saída vale {vo}. Determine di/dt em A/µs com sinal.",
        "During the off interval of a boost, inductor {l} connects input {vi} to a diode with forward drop {vf}. Output is {vo}. Compute signed di/dt in A/us.",
        "A tensão e a queda direta são tratadas como constantes nesse pequeno intervalo.",
        "Treat terminal voltages as constant over the interval.",
        lambda vi,vo,vf,l: -(vo+vf-vi)/l,
        ((8.8, 19, 0.4, 27), (5.5, 13, 0.56, 15), (12, 26, 0.62, 39))),
    FormulaTask("inverting-buckboost", "inverting-buckboost-ccm", "potencia", "v:V d:",
        "-v*d/(1-d)", "V",
        "Conversor buck-boost inversor, entrada {v} e duty {d}. Qual a tensão de saída com sinal, referida ao retorno da entrada?",
        "An inverting buck-boost has input {v} and duty {d}. Find its signed output relative to the input return.",
        "CCM ideal, polaridade inversora e nenhum componente parasita.",
        "Ideal CCM, inverting polarity and negligible parasitics.",
        lambda v,d: -(v/(1/d-1)),
        ((7.2, 0.37), (15, 0.65), (27, 0.3))),
    FormulaTask("flyback-blocking-budget", "flyback-primary-stress", "potencia", "vin:V n: vo:V vf:V spike:V",
        "vin+n*(vo+vf)+spike", "V",
        "Durante o desligamento de um flyback, a entrada é {vin}, Np/Ns={n}, saída {vo}, queda de retificação {vf} e pico adicional já medido {spike}. Estime o máximo VDS.",
        "A flyback sees input {vin}, Np/Ns={n}, output {vo}, secondary rectifier drop {vf} and an independently measured additional spike {spike}. Estimate blocking voltage peak.",
        "Modelo refletido ideal, pico transitório explicitamente fornecido e sem extrapolar a margem do componente.",
        "Ideal reflected voltage with the measured transient spike included.",
        lambda vi,n,vo,vf,s: vi+s+n*vo+n*vf,
        ((45, 2.3, 12, 0.46, 21), (28, 1.8, 9, 0.6, 9), (52, 2.8, 8, 0.38, 16))),
    FormulaTask("capacitive-inrush", "startup-rail-ramp", "potencia", "c:uF dv:V t:ms bias:mA",
        "c*dv/t+bias", "mA",
        "Durante a partida, um trilho carrega {c} numa rampa de {dv} em {t}; a carga simultânea consome {bias}. Calcule a corrente total exigida durante a rampa.",
        "At startup, a rail charges {c} through a linear {dv} ramp lasting {t}; its concurrent load draws {bias}. Determine charging plus load current.",
        "Capacitância e carga constantes.", "Linear ramp with constant capacitance and background load.",
        lambda c,v,t,i: i+(v/t)*c,
        ((220, 5, 18, 22), (330, 3.3, 7, 8), (680, 2.4, 25, 40))),
    FormulaTask("constant-current-softstart", "startup-rail-ramp", "potencia", "c:nF vi:V vf:V i:uA",
        "c*(vf-vi)/i", "ms",
        "Uma fonte de corrente {i} carrega o pino de soft-start com capacitor {c}, de {vi} até {vf}. Determine o intervalo.",
        "A soft-start pin receives {i} into capacitor {c} from {vi} until {vf}. Find the elapsed time.",
        "Corrente da fonte constante e fugas desprezíveis.", "Constant source current and negligible leakage.",
        lambda c,a,b,i: c*b/i-c*a/i,
        ((15, 0.3, 1.2, 2.2), (68, 0.12, 2.45, 12), (82, 0.6, 1.8, 24))),
    FormulaTask("thermal-step-first-order", "single-pole-thermal-transient", "potencia",
        "ambient:degC p:W r:degC/W t:s tau:s", "ambient+p*r*(1-exp(-t/tau))", "degC",
        "Um módulo inicialmente em equilíbrio a {ambient} passa a dissipar {p}. Sua resposta térmica é de um polo, Rθ={r}, τ={tau}. Determine a temperatura após {t}.",
        "A module initially at ambient {ambient} steps to {p} dissipation. Its thermal path has Rθ={r}, time constant {tau}. Find temperature at {t}.",
        "Temperatura ambiente fixa e modelo de primeira ordem.", "Fixed surroundings and one-pole thermal model.",
        lambda a,p,r,t,tau: (a+p*r)-p*r/exp(t/tau),
        ((34, 3.2, 11, 18, 42), (22, 1.5, 32, 9, 18), (41, 4.8, 5.5, 80, 105))),
    FormulaTask("regulator-dropout-budget", "ldo-distribution-budget", "potencia", "vo:V i:A wire:mohm dropout:V ripple:V",
        "vo+i*wire+dropout+ripple", "V",
        "A carga precisa de {vo}, consome {i}, e os condutores entre regulador e carga somam {wire}. O dropout garantido é {dropout} e a entrada tem excursão de vale {ripple} abaixo da média. Determine a entrada média mínima.",
        "The load needs {vo}, draws {i}, and regulator-to-load wiring totals {wire}. Guaranteed dropout is {dropout}; input trough is {ripple} below its mean. Find minimum mean input.",
        "Hipóteses de pior caso ocorrem juntas e a realimentação mede no regulador.",
        "The specified worst cases coincide and sensing is at the regulator.",
        lambda vo,i,w,d,r: ((vo+d)+r)+w*i/1000,
        ((3.3, 0.75, 82, 0.36, 0.1), (1.8, 0.33, 135, 0.17, 0.08), (5, 0.6, 68, 0.6, 0.12))),
    FormulaTask("converter-full-loss-budget", "converter-efficiency-budget", "potencia",
        "out:W in_v:V iq:mA switch:W magnetic:W", "out/(out+in_v*iq+switch+magnetic)", "%",
        "O conversor entrega {out}. A entrada {in_v} alimenta um controlador que consome {iq}; somam-se perdas de chave {switch} e magnéticas {magnetic}. Calcule a eficiência total.",
        "A converter delivers {out}. Its controller draws {iq} from input {in_v}; switch loss is {switch} and magnetics loss is {magnetic}. Find total efficiency.",
        "Orçamento de perdas completo para a condição avaliada.", "Treat the loss budget as complete for this operating point.",
        lambda p,v,i,s,m: 100/(1+(v*i/1000+s+m)/p),
        ((24, 19, 12, 0.85, 0.56), (7.6, 14, 5, 0.25, 0.33), (41, 24, 19, 1.2, 0.7))),
)



POWER += (
    FormulaTask("deadtime-diode-power", "synchronous-dead-time", "potencia", "vf:V i:A td:ns f:kHz",
        "2*vf*i*td*f", "mW",
        "A corrente do indutor é {i}. Durante dois tempos mortos de {td} por ciclo, o diodo conduz com queda {vf}. A frequência é {f}. Estime apenas essa perda.",
        "Inductor current is {i}. During each of two dead times of {td} per cycle, a body diode conducts at drop {vf}. Frequency is {f}. Estimate only that loss.",
        "Mesma corrente e tempo nos dois intervalos. Recuperação reversa excluída.",
        "Equal current and dead times; reverse recovery excluded.",
        lambda v,i,t,f: (v*i)*(2*t*f)/1000,
        ((0.78, 4.1, 65, 440), (0.61, 1.6, 105, 215), (0.95, 5.6, 38, 650))),
    FormulaTask("minimum-offtime-frequency", "controller-timing-constraints", "potencia", "d: off:ns",
        "(1-d)/off", "kHz",
        "Um controlador exige tempo desligado de pelo menos {off} e o ponto de operação usa duty {d}. Qual frequência máxima respeita essa regra?",
        "A regulator needs minimum off time {off} at operating duty {d}. Calculate the largest frequency consistent with that requirement.",
        "Duty constante. Considere somente a restrição mínima do tempo desligado.",
        "Fixed duty and only the minimum-off-time constraint.",
        lambda d,t: 1e6/t-1e6*d/t,
        ((0.89, 120), (0.68, 170), (0.93, 155))),
    FormulaTask("ldo-output-droop", "ldo-load-step", "potencia", "i:A esr:mohm t:us c:uF",
        "i*esr+i*t/c", "mV",
        "Um LDO recebe degrau de carga de {i}. Por {t}, o capacitor {c} de ESR {esr} fornece todo o incremento. Calcule a queda no fim dessa janela.",
        "An LDO sees a load step {i}. During the initial {t}, capacitor {c} with ESR {esr} supplies the entire increment. Find droop by the end of the window.",
        "Inclua salto resistivo instantâneo e rampa capacitiva; desconsidere ESL.",
        "Include the instantaneous ESR step and linear capacitive ramp; neglect ESL.",
        lambda i,r,t,c: i*(r+1000*t/c),
        ((0.21, 18, 16, 47), (0.52, 25, 8, 100), (0.08, 12, 22, 22))),
    FormulaTask("parallel-cap-initial-current", "capacitor-bank-current-sharing", "potencia", "i:A r1:mohm r2:mohm",
        "i*r2/(r1+r2)", "A",
        "Dois capacitores em paralelo, inicialmente à mesma tensão, recebem um degrau de {i}. Suas ESR são {r1} e {r2}. Determine a corrente inicial no primeiro.",
        "Two parallel capacitors at equal initial voltage receive a current step {i}. ESRs are {r1} and {r2}. Find the initial current in the first capacitor.",
        "Apenas a divisão pelas ESR no instante inicial, sem ESL.",
        "Initial ESR-only division with no inductive spike.",
        lambda i,r1,r2: i/(1+r1/r2),
        ((0.9, 26, 42), (1.8, 12, 88), (0.72, 52, 32))),
    FormulaTask("linear-load-energy-limit", "current-limiter-pulse-energy", "potencia", "energy:mJ v:V i:A",
        "energy/(v*i)", "ms",
        "Em um fixture de baixa tensão, um limitador em modo linear tem queda {v} e corrente {i}. A especificação do ensaio fornece energia máxima {energy}. Qual tempo máximo pelo critério de energia?",
        "A low-voltage linear limiter drops {v} at {i}. The fixture specifies energy budget {energy}. Find maximum dwell according to that criterion.",
        "A energia é apenas uma restrição; capacidade de pulso e SOA são verificações separadas.",
        "This is an energy-only criterion; SOA and pulse ratings are separate checks.",
        lambda e,v,i: (e/i)/v,
        ((72, 8, 1.8), (27, 3.3, 0.9), (115, 10.8, 2.2))),
    FormulaTask("magnetic-flux-ramp", "magnetic-voltseconds", "potencia", "v:V t:us n: area:mm2",
        "v*t/(n*area)", "mT",
        "O enrolamento de {n} espiras recebe {v} constantes por {t}, com seção efetiva {area}. Calcule a variação ideal de densidade de fluxo.",
        "A winding with {n} turns receives constant {v} for {t} over effective core area {area}. Find the ideal flux-density increment.",
        "Fluxo uniforme, desprezando queda resistiva e dispersão.",
        "Uniform core flux, negligible winding resistance and leakage.",
        lambda v,t,n,a: (v/n)*(t/a)*1000,
        ((18, 5.3, 32, 55), (9, 4.2, 18, 48), (30, 3.8, 45, 79))),
    FormulaTask("ramp-peak-current-dcm", "inductor-dcm-current", "potencia", "v:V ton:us l:uH",
        "v*ton/l", "A",
        "Num ciclo DCM, a corrente começa em zero e o indutor {l} recebe {v} durante {ton}. Calcule a corrente de pico.",
        "A DCM cycle starts at zero current and applies {v} across inductor {l} during {ton}. Find peak inductor current.",
        "Indutor linear e tensão efetiva constante no intervalo.",
        "Linear inductance and constant inductor voltage.",
        lambda v,t,l: (v/l)*t,
        ((9.7, 1.15, 13), (18.4, 0.9, 31), (4.9, 3.2, 18))),
    FormulaTask("boost-diode-average", "boost-rectifier", "potencia", "i:A d:",
        "i*(1-d)", "A",
        "Num boost ideal, a corrente média do indutor é {i} e o duty da chave é {d}. Calcule a corrente média no retificador.",
        "An ideal boost has average inductor current {i} and switch duty {d}. Find full-period average rectifier current.",
        "CCM, corrente média no intervalo de descarga igual à média do período.",
        "CCM with a linear current ramp, so interval and full-cycle inductor averages coincide.",
        lambda i,d: i-i*d,
        ((2.8, 0.37), (1.25, 0.62), (3.9, 0.24))),
    FormulaTask("regulator-dissipative-load-step", "linear-power-budget", "potencia", "vi:V vo:V load:A iq:mA",
        "(vi-vo)*load+vi*iq", "W",
        "Um regulador linear recebe {vi}, sai a {vo}, alimenta {load} e drena {iq} adicionais da própria entrada. Determine a perda total.",
        "A linear regulator receives {vi}, outputs {vo} to load {load}, and draws extra input ground current {iq}. Find total internal dissipation.",
        "O consumo de terra não chega ao terminal de saída.",
        "Ground-pin current comes from input and does not reach the output.",
        lambda vi,vo,i,q: vi*(i+q/1000)-vo*i,
        ((14, 5, 0.32, 3.8), (6.8, 3.3, 0.13, 2.1), (8.9, 6, 0.58, 5.2))),
    FormulaTask("thermal-interface-resistance", "thermal-interface", "potencia", "t:mm k:W/m/K area:mm2",
        "t/(k*area)", "K/W",
        "Uma camada térmica uniforme tem espessura {t}, condutividade {k} e área efetiva {area}. Determine sua resistência de condução.",
        "A uniform thermal interface has thickness {t}, conductivity {k}, and effective area {area}. Determine its conduction resistance.",
        "Condução unidimensional e sem resistência adicional de contato.",
        "One-dimensional conduction with no additional contact resistance.",
        lambda t,k,a: (t/a)*1000/k,
        ((0.2, 3.5, 125), (0.08, 0.9, 80), (0.35, 5.2, 206))),
    FormulaTask("bypass-cap-loss", "power-capacitor-esr", "potencia", "i:A esr:mohm d:",
        "i**2*esr*d", "mW",
        "Um capacitor de bypass sofre corrente de módulo {i} somente durante a fração {d} de um pulso periódico. ESR {esr}. Estime a dissipação média.",
        "A bypass capacitor carries current magnitude {i} only over fraction {d} of a repeating pulse period, with ESR {esr}. Find average loss.",
        "Os dois sinais da corrente podem existir dentro da janela; assume-se módulo constante.",
        "Assume constant current magnitude whenever active; either sign may appear.",
        lambda i,r,d: (i*sqrt(d))**2*r,
        ((1.25, 29, 0.4), (0.96, 42, 0.7), (3.1, 15, 0.22))),
    FormulaTask("pass-element-junction-limit", "shared-heatsink-budget", "potencia", "ta:degC p1:W p2:W rair:K/W rlocal:K/W",
        "ta+(p1+p2)*rair+p1*rlocal", "degC",
        "Dois dispositivos dissipam {p1} e {p2} no mesmo dissipador. Ambiente {ta}, Rθ dissipador-ambiente {rair}, e o caminho local do primeiro é {rlocal}. Encontre Tj do primeiro.",
        "Two devices dissipate {p1} and {p2} on one heat sink. Ambient is {ta}, sink-to-air resistance {rair}, and the first device local resistance {rlocal}. Find first-device junction temperature.",
        "Dissipador isotérmico no modelo e regime permanente.",
        "Isothermal sink approximation and steady state.",
        lambda t,a,b,r,s: t+a*(r+s)+b*r,
        ((35, 4, 7, 3.2, 1.9), (24, 2.7, 8.8, 2.6, 3.8), (42, 6, 3.1, 4, 1.05))),
)


def formula_candidates(tier):
    for index, item in enumerate((*ANALOG, *POWER)):
        family = f"industrial-{item.domain}-{item.group}"
        columns = [field.split(":") for field in item.fields.split()]
        for scenario, numbers in enumerate(item.settings[:2] if tier == 1 else item.settings):
            values = {
                key: f"{value:g}" + (f" {unit}" if unit else "")
                for (key, unit), value in zip(columns, numbers, strict=True)
            }
            # A separate scalar calculation operates on component values in their labeled units.
            reference = item.oracle(*numbers)
            language = "pt" if (index + scenario) % 2 == 0 else "en"
            prompt = item.pt if language == "pt" else item.en
            if item.unit:
                prompt += (" Expresse em " if language == "pt" else " Give the result in ") + item.unit + "."
            yield {
                "id": f"industrial-{item.domain}-{item.key}-{scenario}",
                "domain": item.domain, "lang": language, "level": "advanced", "prompt": prompt,
                "values": values, "equation": item.equation, "unit": item.unit,
                "expected": f"{reference:.13g}",
                "assumption": item.assumptions_pt if language == "pt" else item.assumptions_en,
                "family": family,
            }


def candidates(tier: int):
    """Yield stable authored families; tier 2 expands coverage rather than exhausting arbitrary values."""
    if tier not in (1, 2):
        raise ValueError("Supported circuit generation tiers are 1 and 2")
    yield from network_candidates(tier)
    yield from formula_candidates(tier)


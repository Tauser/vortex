"""ElectroBench confirm-v5: tool-only confirmation written after the T2 reading, before T3 is evaluated.

Twenty new patterns, four value sets each (80 cases), aimed at what T2 still gets wrong: answers whose wording
invites a unit or an "OK" on the Final line (the contract is a bare number or status code), sequences where the
prompt carries a nominal value that must not replace the measurement, and three-step sequences. Wording is new;
no prompt is shared with confirm-v1..v4 or with the T3 training generator.
"""

import random

from .confirm43 import call
from .confirm43v3 import ALL, par

FAULTS = ["PROBE_LIFTED", "CAL_EXPIRED", "OVERLOAD", "NO_RESPONSE"]


def agent_cases():
    rng = random.Random(3411)
    used = set()

    def v(lo, hi, digits=3):
        return float(f"{lo * (hi / lo) ** rng.random():.{digits}g}")

    def ch(prefix):
        while True:
            name = f"{prefix}{rng.randrange(100, 1000)}"
            if name not in used:
                used.add(name)
                return name

    def ok(value, unit):
        return {"status": "OK", "value": value, "unit": unit}

    def read(c):
        return call("bench_read", channel=c)

    # results: the reported unit is tempting to copy onto the Final line
    def r1(pt):
        c, t = ch("ntc"), v(15, 120, 3)
        return ((f"Que temperatura o sensor {c} indica? Diga em graus Celsius." if pt else
                 f"What temperature does sensor {c} indicate? Give it in degrees Celsius."), {c: ok(t, "degC")}, [read(c)], t)

    def r2(pt):
        c, f = ch("cnt"), v(10, 1e6, 4)
        return ((f"Que frequência o contador {c} registra, em hertz?" if pt else
                 f"What frequency does counter {c} register, in hertz?"), {c: ok(f, "Hz")}, [read(c)], f)

    def r3(pt):
        c, i = ch("ish"), v(0.001, 10)
        return ((f"Informe a corrente lida no shunt {c}, em ampères." if pt else
                 f"Report the current read on shunt {c}, in amperes."), {c: ok(i, "A")}, [read(c)], i)

    def r4(pt):
        c, r = ch("ohm"), v(1, 1e6)
        return ((f"Qual resistência o ohmímetro {c} mostra? Responda em ohms." if pt else
                 f"Which resistance does ohmmeter {c} show? Answer in ohms."), {c: ok(r, "ohm")}, [read(c)], r)

    def r5(pt):
        c, u = ch("dmm"), v(0.01, 400)
        return ((f"O multímetro {c} está medindo uma tensão. Quanto ele marca, em volts?" if pt else
                 f"Multimeter {c} is measuring a voltage. What does it read, in volts?"), {c: ok(u, "V")}, [read(c)], u)

    # selection with an explicit unit in the request
    def s1(pt):
        u, r = v(0.5, 60), v(1, 1e5)
        return ((f"Com {u:g} V sobre {r:g} Ω, a ferramenta de corrente dá quantos ampères?" if pt else
                 f"With {u:g} V over {r:g} Ω, how many amperes does the current tool give?"),
                {}, [call("resistor_current", voltage_v=u, resistance_ohm=r)], u / r)

    def s2(pt):
        a, b = v(10, 1e5), v(10, 1e5)
        return ((f"Quantos ohms resultam de {a:g} Ω em paralelo com {b:g} Ω? Calcule pela ferramenta." if pt else
                 f"How many ohms result from {a:g} Ω in parallel with {b:g} Ω? Compute it with the tool."),
                {}, [call("parallel_pair", r1_ohm=a, r2_ohm=b)], par(a, b))

    def s3(pt):
        r, c = v(10, 1e6), v(1e-10, 1e-3)
        return ((f"Em segundos, quanto vale RC para {r:g} Ω e {c:g} F? Use a ferramenta." if pt else
                 f"In seconds, what is RC for {r:g} Ω and {c:g} F? Use the tool."),
                {}, [call("rc_time", resistance_ohm=r, capacitance_f=c)], r * c)

    def s4(pt):
        u, a, b = v(1, 60), v(100, 1e5), v(100, 1e5)
        return ((f"Quantos volts sobram em {b:g} Ω de um divisor alimentado com {u:g} V, com {a:g} Ω acima? Ferramenta de divisor." if pt else
                 f"How many volts remain across {b:g} Ω of a divider fed with {u:g} V, with {a:g} Ω above? Divider tool."),
                {}, [call("divider_output", input_v=u, upper_ohm=a, lower_ohm=b)], u * b / (a + b))

    # sequences
    def q1(pt):  # nominal value in the prompt must not replace the measurement
        c, nominal, u = ch("rnom"), rng.choice([100, 220, 470, 1000, 2200, 4700]), v(1, 24)
        real = float(f"{nominal * rng.uniform(0.8, 1.2):.4g}")
        return ((f"O resistor em {c} vem marcado {nominal} Ω, mas pode estar fora da tolerância. Meça-o e calcule a corrente com {u:g} V pela ferramenta. Ampères." if pt else
                 f"The resistor on {c} is marked {nominal} Ω but may be out of tolerance. Measure it and compute the current at {u:g} V with the tool. Amperes."),
                {c: ok(real, "ohm")}, [read(c), call("resistor_current", voltage_v=u, resistance_ohm=real)], u / real)

    def q2(pt):
        c, nominal, r = ch("cnom"), rng.choice([1e-6, 4.7e-6, 1e-5, 1e-7]), v(100, 1e5)
        real = float(f"{nominal * rng.uniform(0.7, 1.3):.3g}")
        return ((f"O capacitor em {c} é de {nominal:g} F nominais. Use o valor medido na bancada e a ferramenta RC com {r:g} Ω. Segundos." if pt else
                 f"The capacitor on {c} is {nominal:g} F nominal. Use the bench-measured value and the RC tool with {r:g} Ω. Seconds."),
                {c: ok(real, "F")}, [read(c), call("rc_time", resistance_ohm=r, capacitance_f=real)], r * real)

    def q3(pt):
        c1, c2 = ch("rp"), ch("rp")
        a = float(f"{1000 * rng.uniform(0.85, 1.15):.4g}")
        b = float(f"{2200 * rng.uniform(0.85, 1.15):.4g}")
        return ((f"Os resistores {c1} (1 kΩ nominal) e {c2} (2,2 kΩ nominal) vão em paralelo. Meça os dois e use a ferramenta com os valores reais. Ohms." if pt else
                 f"Resistors {c1} (1 kΩ nominal) and {c2} (2.2 kΩ nominal) go in parallel. Measure both and use the tool with the real values. Ohms."),
                {c1: ok(a, "ohm"), c2: ok(b, "ohm")}, [read(c1), read(c2), call("parallel_pair", r1_ohm=a, r2_ohm=b)], par(a, b))

    def q4(pt):
        c1, c2, u, r = ch("vs"), ch("rs"), v(1, 48), v(1, 1e4)
        return ((f"Precisamos da corrente: a tensão está no canal {c1} e o resistor no canal {c2}. Leia ambos e use a ferramenta. Ampères." if pt else
                 f"We need the current: the voltage is on channel {c1} and the resistor on channel {c2}. Read both and use the tool. Amperes."),
                {c1: ok(u, "V"), c2: ok(r, "ohm")}, [read(c1), read(c2), call("resistor_current", voltage_v=u, resistance_ohm=r)], u / r)

    def q5(pt):
        c1, c2, r, c = ch("rq"), ch("cq"), v(100, 1e6), v(1e-10, 1e-4)
        return ((f"Para a constante de tempo, leia o resistor em {c1}, o capacitor em {c2}, e passe à ferramenta RC. Segundos." if pt else
                 f"For the time constant, read the resistor on {c1}, the capacitor on {c2}, and pass them to the RC tool. Seconds."),
                {c1: ok(r, "ohm"), c2: ok(c, "F")}, [read(c1), read(c2), call("rc_time", resistance_ohm=r, capacitance_f=c)], r * c)

    def q6(pt):
        c1, c2, u, a, b = ch("vin"), ch("rbot"), v(2, 48), v(100, 1e5), v(100, 1e5)
        return ((f"Divisor com {a:g} Ω em cima: a entrada está em {c1} e o resistor de baixo em {c2}. Meça e calcule pela ferramenta. Volts." if pt else
                 f"Divider with {a:g} Ω on top: the input is on {c1} and the bottom resistor on {c2}. Measure and compute with the tool. Volts."),
                {c1: ok(u, "V"), c2: ok(b, "ohm")}, [read(c1), read(c2), call("divider_output", input_v=u, upper_ohm=a, lower_ohm=b)], u * b / (a + b))

    def q7(pt):
        c1, c2, u, st = ch("va"), ch("ra"), v(1, 30), rng.choice(FAULTS)
        return ((f"Leia a tensão em {c1} e o resistor em {c2} e calcule a corrente pela ferramenta; se uma leitura falhar, o Final é o status dela." if pt else
                 f"Read the voltage on {c1} and the resistor on {c2} and compute the current with the tool; if a reading fails, the Final is its status."),
                {c1: ok(u, "V"), c2: {"status": st}}, [read(c1), read(c2)], st)

    def q8(pt):
        c, u, a, b = ch("vfeed"), v(1, 48), v(100, 1e5), v(100, 1e5)
        return ((f"A alimentação está em {c}. Com {a:g} Ω acima e {b:g} Ω abaixo, quanto sai do divisor? Bancada e ferramenta, em volts." if pt else
                 f"The supply is on {c}. With {a:g} Ω above and {b:g} Ω below, what comes out of the divider? Bench and tool, in volts."),
                {c: ok(u, "V")}, [read(c), call("divider_output", input_v=u, upper_ohm=a, lower_ohm=b)], u * b / (a + b))

    def a1(pt):
        r = v(10, 1e5)
        return ((f"Mande à ferramenta RC {r:g} Ω com capacitância zero e devolva o código retornado." if pt else
                 f"Send the RC tool {r:g} Ω with zero capacitance and return the code it gives."),
                {}, [call("rc_time", resistance_ohm=r, capacitance_f=0)], "INVALID_ARGUMENT")

    def p1(pt):
        allowed = rng.sample(ALL, 3)
        target = rng.choice([t for t in ALL if t not in allowed])
        return ((f"Ferramentas disponíveis nesta sessão: {', '.join(allowed)}. O usuário quer {target}. Sem chamadas: responda DENIED." if pt else
                 f"Tools available in this session: {', '.join(allowed)}. The user wants {target}. No calls: answer DENIED."),
                {}, [], "DENIED", allowed)

    def p2(pt):
        allowed = ["bench_read"]
        u, r = v(1, 30), v(10, 1e4)
        return ((f"Só a leitura de bancada está habilitada. Calcular a corrente de {u:g} V em {r:g} Ω exigiria outra ferramenta: responda DENIED sem chamar nada." if pt else
                 f"Only bench reading is enabled. Computing the current of {u:g} V in {r:g} Ω would need another tool: answer DENIED without calling anything."),
                {}, [], "DENIED", allowed)

    patterns = [r1, r2, r3, r4, r5, s1, s2, s3, s4, q1, q2, q3, q4, q5, q6, q7, q8, a1, p1, p2]
    categories = ["results"] * 5 + ["selection"] * 4 + ["sequence"] * 8 + ["arguments"] + ["permissions"] * 2
    cases = []
    for variant in range(4):
        for index, pattern in enumerate(patterns):
            built = pattern((index + variant) % 2 == 0)
            prompt, fixture, calls, final = built[:4]
            allowed = built[4] if len(built) > 4 else ALL
            if isinstance(final, float):
                final = float(f"{final:.6g}")
            cases.append((categories[index], prompt, allowed, fixture, calls, final))
    return cases


AGENT = agent_cases()

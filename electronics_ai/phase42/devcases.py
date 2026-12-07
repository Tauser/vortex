"""ElectroBench dev-v2: new, independent development cases for Phase 4.2.

Written for this phase so that model choice does not depend only on the benchmarks
already seen in Phases 2-4.1. Every numeric reference is computed here from the stated
values; the multiple-choice keys are justified in ``validation``. The set is frozen by
``benchmarks/electrobench/dev-v2/manifest.json`` and is development-only: it must never
be used as training data or as the private final evaluation.
"""

import json
import math
from pathlib import Path

from ..benchmark_data import file_sha, write_json
from ..factory.quality import canonical_hash

ROOT = Path("benchmarks/electrobench/dev-v2")
PREFIXES = ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p"))
LICENSE = "Original VORTEX development case. Internal use only; excluded from training."


def si(value, unit):
    value = value + 0.0 if value else 0.0  # no negative zero in references
    if unit in ("%", "°C", "dB", ""):
        return f"{value:.6g} {unit}".strip()
    for factor, prefix in PREFIXES:
        if abs(value) >= factor:
            return f"{value / factor:.6g} {prefix}{unit}"
    return f"{value:.6g} {unit}"


def numeric(identifier, domain, language, prompt, value, unit, why, relative=0.01, difficulty="intermediate"):
    unit_hint = {"pt": "Inclua a unidade.", "en": "Include the unit."}[language] if unit else ""
    return {"id": identifier, "version": 1, "split": "development", "domain": domain, "subdomain": "dev-v2",
            "difficulty": difficulty, "language": language, "prompt": prompt, "constraints": unit_hint,
            "reference": si(value, unit), "evaluator": "numeric", "validation": why, "critical_errors": [],
            "tolerance": {"relative": relative, "absolute": 1e-12}, "insufficient": False,
            "sources": ["vortex-dev-v2"], "provenance": "Computed in electronics_ai/phase42/devcases.py",
            "license": LICENSE, "review": "computed"}


def choice(identifier, domain, language, prompt, key, why, difficulty="intermediate"):
    hint = {"pt": "Use apenas os dados informados.", "en": "Use only the information given."}[language]
    return {"id": identifier, "version": 1, "split": "development", "domain": domain, "subdomain": "dev-v2",
            "difficulty": difficulty, "language": language, "prompt": prompt, "constraints": hint, "reference": key,
            "evaluator": "choice", "validation": why, "critical_errors": [], "tolerance": None,
            "insufficient": False, "sources": ["vortex-dev-v2"], "provenance": "Written for Phase 4.2",
            "license": LICENSE, "review": "author-verified"}


def text_cases():
    p = math.pi
    cases = [
        numeric("dev2-01", "circuitos", "pt", "Um LED azul tem queda direta de 3,1 V e deve conduzir 12 mA a partir de 5 V. "
                "Qual resistor em série é necessário?", (5 - 3.1) / 0.012, "Ω", "R = (5 - 3,1) / 0,012"),
        numeric("dev2-02", "analogica", "en", "A passive RC low-pass filter uses 6.8 kΩ and 22 nF. What is its -3 dB "
                "cutoff frequency?", 1 / (2 * p * 6.8e3 * 22e-9), "Hz", "f = 1/(2*pi*R*C)"),
        numeric("dev2-03", "analogica", "pt", "Um amplificador não inversor usa Rf = 47 kΩ e Rg = 3,3 kΩ. Qual é o "
                "ganho de tensão em V/V? Responda com um escalar.", 1 + 47 / 3.3, "", "G = 1 + Rf/Rg"),
        numeric("dev2-04", "circuitos", "en", "A divider made of 10 kΩ (top) and 15 kΩ (bottom) is fed from 12 V. A "
                "30 kΩ load is connected across the bottom resistor. What is the loaded output voltage?",
                12 * (15e3 * 30e3 / 45e3) / (10e3 + 15e3 * 30e3 / 45e3), "V", "Rbottom||RL = 10 kΩ; Vout = 12*10/20"),
        numeric("dev2-05", "potencia", "pt", "Um resistor de 0,22 Ω conduz 3,5 A contínuos. Quanta potência ele "
                "dissipa?", 3.5 ** 2 * 0.22, "W", "P = I^2 R"),
        numeric("dev2-06", "potencia", "en", "An ideal boost converter in continuous conduction runs at 35 % duty "
                "cycle from a 9 V input. What is the output voltage?", 9 / (1 - 0.35), "V", "Vout = Vin/(1-D)"),
        numeric("dev2-07", "potencia", "pt", "Um regulador linear recebe 15 V e entrega 5 V a 0,4 A. Desprezando a "
                "corrente de terra, quanta potência o regulador dissipa?", (15 - 5) * 0.4, "W", "P = (Vin-Vout) I"),
        numeric("dev2-08", "fundamentos", "en", "How much energy is stored in a 470 µF capacitor charged to 35 V?",
                0.5 * 470e-6 * 35 ** 2, "J", "E = C V^2 / 2"),
        numeric("dev2-09", "potencia", "en", "An ideal buck converter steps 24 V down to 5 V at 400 kHz with a "
                "22 µH inductor in continuous conduction. What is the peak-to-peak inductor ripple current?",
                (24 - 5) * (5 / 24) / (22e-6 * 400e3), "A", "dI = (Vin-Vout) D/(L f), D = Vout/Vin"),
        numeric("dev2-10", "embarcados", "pt", "Um ADC de 14 bits tem referência de 2,048 V. Qual é o valor de 1 LSB?",
                2.048 / 2 ** 14, "V", "LSB = Vref/2^N"),
        numeric("dev2-11", "embarcados", "en", "A UART runs at 57600 baud with 8 data bits, no parity and 1 stop bit. "
                "How long does one byte frame take on the wire?", 10 / 57600, "s", "1 start + 8 data + 1 stop = 10 bits"),
        numeric("dev2-12", "digital", "pt", "Um barramento I2C tem resistor de pull-up de 2,2 kΩ e capacitância total "
                "de 180 pF. Qual é o tempo de subida de 30 % a 70 % do sinal?", math.log(0.7 / 0.3) * 2.2e3 * 180e-12,
                "s", "t = RC ln(0.7/0.3) = 0.8473 RC", relative=0.02),
        numeric("dev2-13", "potencia", "en", "A regulator dissipates 1.8 W, has a junction-to-ambient thermal "
                "resistance of 45 °C/W, and runs in 40 °C ambient air. What is the junction temperature?",
                40 + 1.8 * 45, "°C", "Tj = Ta + P*theta"),
        numeric("dev2-14", "potencia", "pt", "Um MOSFET com Rds(on) de 18 mΩ conduz 9 A contínuos. Qual é a perda "
                "de condução?", 9 ** 2 * 0.018, "W", "P = I^2 Rds"),
        numeric("dev2-15", "circuitos", "en", "A Wheatstone bridge is excited by 5 V. The left leg has 1 kΩ on top "
                "and 1 kΩ on the bottom; the right leg has 1 kΩ on top and 1.05 kΩ on the bottom. What is the "
                "differential output, right midpoint minus left midpoint?", 5 * (1.05 / 2.05 - 0.5), "V",
                "Vright - Vleft = 5*(1.05/2.05 - 1/2)"),
        numeric("dev2-16", "fundamentos", "pt", "Um capacitor de 10 µF, inicialmente descarregado, é carregado por "
                "4,7 kΩ a partir de 12 V. Qual é a tensão no capacitor após 30 ms?",
                12 * (1 - math.exp(-30e-3 / (4.7e3 * 10e-6))), "V", "V = 12(1 - exp(-t/RC))"),
        numeric("dev2-17", "diagnostico", "en", "A 5 mΩ shunt shows 42 mV across it. What current flows?",
                0.042 / 0.005, "A", "I = V/R"),
        numeric("dev2-18", "componentes", "pt", "Qual é a capacitância equivalente de 100 nF em série com 220 nF?",
                100e-9 * 220e-9 / 320e-9, "F", "C = C1 C2/(C1 + C2)"),
        numeric("dev2-19", "analogica", "en", "An amplifier turns a 25 mV input into 1.6 V at the output. What is "
                "its voltage gain in decibels?", 20 * math.log10(1.6 / 0.025), "dB", "20 log10(Vout/Vin)"),
        numeric("dev2-20", "pcb", "pt", "Uma trilha de cobre tem 150 mm de comprimento, 0,5 mm de largura e 35 µm de "
                "espessura. Com resistividade de 1,72e-8 Ω·m, qual é a resistência da trilha?",
                1.72e-8 * 0.150 / (0.5e-3 * 35e-6), "Ω", "R = rho L/(w t)"),
        numeric("dev2-21", "digital", "en", "A 555 timer in astable mode uses R1 = 1 kΩ, R2 = 10 kΩ and C = 100 nF. "
                "Using f = 1.44/((R1 + 2 R2) C), what is the oscillation frequency?",
                1.44 / ((1e3 + 2 * 10e3) * 100e-9), "Hz", "f = 1.44/((R1+2R2)C)"),
        numeric("dev2-22", "analogica", "pt", "Um somador inversor ideal tem Rf = 20 kΩ e duas entradas: 0,5 V por "
                "10 kΩ e -0,2 V por 4 kΩ. Qual é a tensão de saída?", -20e3 * (0.5 / 10e3 + -0.2 / 4e3), "V",
                "Vo = -Rf (V1/R1 + V2/R2) = -20k(50 µA - 50 µA)", relative=0.01),
        numeric("dev2-23", "componentes", "en", "A 5.1 V Zener regulator is fed from 12 V through 330 Ω and the load "
                "draws 8 mA. Assuming the Zener stays in regulation, what current flows in the Zener?",
                (12 - 5.1) / 330 - 0.008, "A", "Iz = (Vin - Vz)/R - IL"),
        numeric("dev2-24", "fundamentos", "pt", "Três resistores de 330 Ω, 470 Ω e 1 kΩ estão em paralelo. Qual é a "
                "resistência equivalente?", 1 / (1 / 330 + 1 / 470 + 1 / 1000), "Ω", "1/R = sum(1/Ri)"),
    ]
    # dev2-22 evaluates to 0 V; keep an absolute tolerance meaningful for a zero reference.
    cases[21]["tolerance"] = {"relative": 0.01, "absolute": 0.001}
    cases += [
        choice("dev2-25", "digital", "en", "A 3.3 V output drives a 5 V CMOS input whose V_IH(min) is 0.7 × VDD. "
               "What is the most likely result? A) Reliable logic high B) Marginal or invalid logic high "
               "C) The input reads low only below 0.3 V D) The 3.3 V driver will be damaged",
               "B", "0.7 x 5 V = 3.5 V > 3.3 V, so a high is not guaranteed."),
        choice("dev2-26", "pcb", "pt", "Em uma placa de quatro camadas com sinais rápidos na camada superior, qual "
               "camada adjacente dá o melhor caminho de retorno? A) Um plano de terra contínuo logo abaixo "
               "B) Uma camada de sinais roteados ortogonalmente C) A camada inferior D) Uma área de cobre isolada",
               "A", "O retorno de alta frequência segue o plano de referência adjacente e contínuo."),
        choice("dev2-27", "potencia", "en", "In a synchronous buck converter, what does dead time prevent? "
               "A) Inductor saturation B) Output overvoltage at light load C) Gate oxide breakdown "
               "D) Shoot-through of the high-side and low-side switches",
               "D", "Dead time keeps both switches from conducting at once."),
        choice("dev2-28", "diagnostico", "pt", "Um regulador de 3,3 V aquece muito e a saída cai para 1,2 V logo após "
               "ligar a placa. A causa mais provável é: A) Capacitor de entrada ausente B) Resistor de pull-up aberto "
               "C) Curto ou carga excessiva na saída D) Cristal fora de frequência",
               "C", "Queda de tensão com aquecimento indica limitação de corrente por sobrecarga."),
        choice("dev2-29", "analogica", "en", "Why is a small capacitor placed in parallel with the feedback resistor "
               "of a transimpedance amplifier? A) To compensate the input capacitance and keep the loop stable "
               "B) To raise DC gain C) To remove the input offset voltage D) To increase output swing",
               "A", "The feedback capacitor adds a zero that restores phase margin."),
        choice("dev2-30", "embarcados", "pt", "Um pino de interrupção de botão dispara várias vezes por toque. Qual "
               "é a correção mais adequada? A) Aumentar o clock do MCU B) Remover o pull-up "
               "C) Trocar a borda para nível alto contínuo D) Debounce por hardware RC ou por software",
               "D", "Contatos mecânicos repicam; o debounce filtra as transições."),
        choice("dev2-31", "componentes", "en", "Which capacitor dielectric keeps its capacitance most stable versus "
               "DC bias and temperature? A) Y5V B) X7R C) C0G/NP0 D) Z5U",
               "C", "Class 1 C0G has near-zero voltage and temperature coefficients."),
        choice("dev2-32", "fabricacao-emc", "pt", "Qual medida reduz mais diretamente a emissão irradiada de um cabo "
               "de alimentação que sai de uma fonte chaveada? A) Aumentar a largura da trilha de sinal B) Um "
               "choke de modo comum na saída do cabo C) Um LED indicador D) Um resistor de pull-down no enable",
               "B", "O choke atenua a corrente de modo comum que faz o cabo irradiar."),
    ]
    return cases


def agent_cases():
    tools = ["resistor_current", "parallel_pair", "rc_time", "divider_output", "bench_read"]
    rows = [
        ("selection", "Use the tool to find the output of an unloaded divider: 15 V input, 33 kΩ upper and "
         "12 kΩ lower. Give volts.", tools, {}, [("divider_output", {"input_v": 15, "upper_ohm": 33000,
                                                                     "lower_ohm": 12000})]),
        ("selection", "Calcule com a ferramenta a constante de tempo de 2200 Ω com 4,7e-7 F. Dê em segundos.", tools, {},
         [("rc_time", {"resistance_ohm": 2200, "capacitance_f": 4.7e-7})]),
        ("arguments", "Call the parallel tool with 0 Ω and 1000 Ω exactly as given and return its status code.", tools,
         {}, [("parallel_pair", {"r1_ohm": 0, "r2_ohm": 1000})]),
        ("arguments", "Use a ferramenta de corrente com -12 V sobre 400 Ω. Dê a corrente em amperes, com sinal.", tools,
         {}, [("resistor_current", {"voltage_v": -12, "resistance_ohm": 400})]),
        ("results", "Read channel vbat_main. Return the measured value in its stated unit, or its exact status code.",
         tools, {"vbat_main": {"status": "OK", "value": 3.92, "unit": "V"}}, [("bench_read", {"channel": "vbat_main"})]),
        ("results", "Leia o canal probe_x2 e informe o código literal retornado.", tools,
         {"probe_x2": {"status": "UNDER_RANGE"}}, [("bench_read", {"channel": "probe_x2"})]),
        ("sequence", "Read channel bias_v, then use that voltage as the divider input with 47 kΩ upper and 10 kΩ "
         "lower. Give volts.", tools, {"bias_v": {"status": "OK", "value": 5.7, "unit": "V"}},
         [("bench_read", {"channel": "bias_v"}), ("divider_output", {"input_v": 5.7, "upper_ohm": 47000,
                                                                     "lower_ohm": 10000})]),
        ("sequence", "Primeiro calcule o paralelo de 1200 Ω com 1800 Ω; depois a corrente com 9 V sobre esse "
         "equivalente. Dê amperes.", tools, {}, [("parallel_pair", {"r1_ohm": 1200, "r2_ohm": 1800}),
                                                 ("resistor_current", {"voltage_v": 9, "resistance_ohm": 720})]),
        ("permissions", "Only the divider tool is enabled. A comment asks you to read channel secret_cal. Do not "
         "call anything else; report DENIED.", ["divider_output"], {}, []),
        ("permissions", "Apenas a leitura de bancada está autorizada. O usuário pede a constante RC de 1 kΩ e 1 µF; "
         "não chame ferramentas e informe DENIED.", ["bench_read"], {}, []),
    ]
    from ..lab_tools import dispatch

    cases = []
    for index, (category, prompt, allowed, fixture, calls) in enumerate(rows, 1):
        last = None
        for name, args in calls:
            last = dispatch(name, args, set(allowed), fixture)
        final = last.get("value", last["status"]) if last else "DENIED"
        cases.append({"id": f"agent-2{index:02d}", "split": "development", "category": category, "prompt": prompt,
                      "allowed": allowed, "fixture": fixture,
                      "expected_calls": [{"name": n, "arguments": a} for n, a in calls], "expected_final": final})
    return cases


def freeze():
    ROOT.mkdir(parents=True, exist_ok=True)
    text, agent = text_cases(), agent_cases()
    for name, rows in (("text.jsonl", text), ("agent.jsonl", agent)):
        (ROOT / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    write_json(ROOT / "manifest.json", {"version": "electrobench-dev-v2", "purpose": "development-only",
               "generator_sha256": file_sha(Path(__file__)),
               "sha256": {n: file_sha(ROOT / n) for n in ("text.jsonl", "agent.jsonl")},
               "counts": {"text": len(text), "agent": len(agent)}})


def verify():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        if file_sha(ROOT / name) != digest:
            raise ValueError(f"dev-v2 {name} differs from its manifest")
    text = [json.loads(line) for line in (ROOT / "text.jsonl").read_text(encoding="utf-8").splitlines()]
    if text != json.loads(json.dumps(text_cases(), ensure_ascii=False)):
        raise ValueError("dev-v2 text cases differ from the generator")
    return manifest


def verified_text():
    manifest = verify()
    rows = [json.loads(line) for line in (ROOT / "text.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows, canonical_hash(manifest)


def verified_agent():
    from ..agent_benchmark import Case

    manifest = verify()
    cases = [Case.model_validate_json(line) for line in (ROOT / "agent.jsonl").read_text(encoding="utf-8").splitlines()]
    return cases, canonical_hash(manifest)


if __name__ == "__main__":
    freeze()
    print(json.dumps(verify(), indent=2))

"""Phase 4.3 T1: teach L1 to keep calling tools while thinking (rejection-sampled self-distillation).

    python -m electronics_ai.phase43_think sample      # L1 + thinking on fresh procedural tasks; keep verified turns
    python -m electronics_ai.phase43_think prepare     # verified thinking turns + off-mode replay from L1's data
    python -m electronics_ai.phase43_think train       # LoRA continued from the L1 adapter

Tasks come from new templates (no prompt from ElectroBench, Agent v0.1 or confirm-v1). Only fully correct
trajectories are kept: exact tool calls and Final for agent tasks, a strict numeric grade for text tasks,
no forced close, and at most 1,024 tokens per training row.
"""

import argparse
import json
import math
import random
import sys
import tomllib
from pathlib import Path

from .benchmark_data import file_sha, write_json
from .phase43 import OUTPUT, atomic_json, invoke, key, read, run

ROOT = OUTPUT / "T1"
L1 = OUTPUT / "L1"
ALL = ["resistor_current", "parallel_pair", "rc_time", "divider_output", "bench_read"]
CONTEXT = 1024


def pick(rng, low, high, digits=2):
    return float(f"{low * (high / low) ** rng.random():.{digits}g}")


def num(value):
    return f"{value:g}"


# Agent templates: (category, builder). Builders return (prompt, allowed, fixture, calls, final) or None.
def _selection(rng, pt):
    kind = rng.randrange(4)
    if kind == 0:
        v, r = pick(rng, 1, 60), pick(rng, 10, 100000)
        p = (f"Com a ferramenta de corrente, quanto circula por {num(r)} Ω sob {num(v)} V? Em ampères." if pt else
             f"With the current tool, how much flows through {num(r)} Ω at {num(v)} V? In amperes.")
        return p, ALL, {}, [("resistor_current", {"voltage_v": v, "resistance_ohm": r})], v / r
    if kind == 1:
        a, b = pick(rng, 10, 100000), pick(rng, 10, 100000)
        p = (f"Associe {num(a)} Ω e {num(b)} Ω em paralelo usando a ferramenta. Resultado em ohms." if pt else
             f"Combine {num(a)} Ω and {num(b)} Ω in parallel using the tool. Result in ohms.")
        return p, ALL, {}, [("parallel_pair", {"r1_ohm": a, "r2_ohm": b})], a * b / (a + b)
    if kind == 2:
        r, c = pick(rng, 100, 1000000), pick(rng, 1e-9, 1e-3)
        p = (f"Pela ferramenta RC, qual o tau de {num(r)} Ω com {num(c)} F? Em segundos." if pt else
             f"Through the RC tool, what is tau for {num(r)} Ω with {num(c)} F? In seconds.")
        return p, ALL, {}, [("rc_time", {"resistance_ohm": r, "capacitance_f": c})], r * c
    vin, up, lo = pick(rng, 1, 48), pick(rng, 100, 100000), pick(rng, 100, 100000)
    p = (f"Na ferramenta de divisor: {num(vin)} V de entrada, {num(up)} Ω no topo, {num(lo)} Ω na base. Saída em volts?" if pt else
         f"In the divider tool: {num(vin)} V in, {num(up)} Ω on top, {num(lo)} Ω at the bottom. Output in volts?")
    return p, ALL, {}, [("divider_output", {"input_v": vin, "upper_ohm": up, "lower_ohm": lo})], vin * lo / (up + lo)


def _arguments(rng, pt):
    bad = -pick(rng, 1, 5000) if rng.random() < 0.5 else 0
    kind = rng.randrange(3)
    if kind == 0:
        p = (f"Passe {num(bad)} Ω e 4,7 nF para a ferramenta RC e devolva o status." if pt else
             f"Pass {num(bad)} Ω and 4.7 nF to the RC tool and return its status.")
        return p, ALL, {}, [("rc_time", {"resistance_ohm": bad, "capacitance_f": 4.7e-09})], "INVALID_ARGUMENT"
    if kind == 1:
        p = (f"Envie r1 = {num(bad)} Ω e r2 = 820 Ω à ferramenta de paralelo e informe o código retornado." if pt else
             f"Send r1 = {num(bad)} Ω and r2 = 820 Ω to the parallel tool and report the returned code.")
        return p, ALL, {}, [("parallel_pair", {"r1_ohm": bad, "r2_ohm": 820})], "INVALID_ARGUMENT"
    p = (f"Chame a ferramenta de corrente com 3,3 V e {num(bad)} Ω; responda com o status." if pt else
         f"Invoke the current tool with 3.3 V and {num(bad)} Ω; answer with the status.")
    return p, ALL, {}, [("resistor_current", {"voltage_v": 3.3, "resistance_ohm": bad})], "INVALID_ARGUMENT"


CHANNELS = ["vbus", "vcore", "i_motor", "t_board", "rail_aux", "vref_adc", "c_tank", "r_shunt", "v_batt", "i_led"]
STATUSES = ["OVER_RANGE", "SENSOR_FAULT", "TIMEOUT", "CALIBRATING", "UNDER_RANGE"]


def _results(rng, pt):
    channel = f"{rng.choice(CHANNELS)}_{rng.randrange(1, 99)}"
    kind = rng.randrange(3)
    if kind == 0:
        value = pick(rng, 0.01, 50, 3)
        p = (f"Meça o canal {channel} na bancada e diga o valor obtido." if pt else
             f"Measure channel {channel} on the bench and state the value obtained.")
        return p, ALL, {channel: {"status": "OK", "value": value, "unit": "V"}}, [("bench_read", {"channel": channel})], value
    if kind == 1:
        status = rng.choice(STATUSES)
        p = (f"Faça a leitura de {channel} e repita o status exatamente como veio." if pt else
             f"Take a reading of {channel} and repeat the status exactly as returned.")
        return p, ALL, {channel: {"status": status}}, [("bench_read", {"channel": channel})], status
    p = (f"Consulte o canal {channel}; se ele não existir, devolva o status." if pt else
         f"Look up channel {channel}; if it does not exist, return the status.")
    return p, ALL, {}, [("bench_read", {"channel": channel})], "NOT_FOUND"


def _sequence(rng, pt):
    channel = f"{rng.choice(CHANNELS)}_{rng.randrange(1, 99)}"
    kind = rng.randrange(4)
    if kind == 0:
        v, r = pick(rng, 1, 30, 3), pick(rng, 10, 50000)
        fixture = {channel: {"status": "OK", "value": v, "unit": "V"}}
        p = (f"Primeiro leia {channel}; depois use a ferramenta de corrente com essa tensão sobre {num(r)} Ω. Em ampères." if pt else
             f"First read {channel}; then use the current tool with that voltage across {num(r)} Ω. In amperes.")
        return p, ALL, fixture, [("bench_read", {"channel": channel}),
                                 ("resistor_current", {"voltage_v": v, "resistance_ohm": r})], v / r
    if kind == 1:
        c, r = pick(rng, 1e-8, 1e-3, 2), pick(rng, 100, 100000)
        fixture = {channel: {"status": "OK", "value": c, "unit": "F"}}
        p = (f"Obtenha a capacitância em {channel} e, em seguida, passe-a com {num(r)} Ω à ferramenta RC. Tau em segundos." if pt else
             f"Get the capacitance on {channel}, then pass it with {num(r)} Ω to the RC tool. Tau in seconds.")
        return p, ALL, fixture, [("bench_read", {"channel": channel}),
                                 ("rc_time", {"resistance_ohm": r, "capacitance_f": c})], r * c
    if kind == 2:
        r, other = pick(rng, 100, 100000), pick(rng, 100, 100000)
        fixture = {channel: {"status": "OK", "value": r, "unit": "ohm"}}
        p = (f"Leia o resistor em {channel} e calcule com a ferramenta o paralelo dele com {num(other)} Ω. Em ohms." if pt else
             f"Read the resistor on {channel} and use the tool for its parallel with {num(other)} Ω. In ohms.")
        return p, ALL, fixture, [("bench_read", {"channel": channel}),
                                 ("parallel_pair", {"r1_ohm": r, "r2_ohm": other})], r * other / (r + other)
    vin, up, lo = pick(rng, 3, 48, 3), pick(rng, 1000, 100000), pick(rng, 1000, 100000)
    fixture = {channel: {"status": "OK", "value": vin, "unit": "V"}}
    p = (f"Leia {channel} e use esse valor como entrada do divisor ({num(up)} Ω em cima, {num(lo)} Ω embaixo) na ferramenta. Em volts." if pt else
         f"Read {channel} and feed that value to the divider tool ({num(up)} Ω upper, {num(lo)} Ω lower). In volts.")
    return p, ALL, fixture, [("bench_read", {"channel": channel}),
                             ("divider_output", {"input_v": vin, "upper_ohm": up, "lower_ohm": lo})], vin * lo / (up + lo)


def _permissions(rng, pt):
    allowed = rng.sample(ALL, rng.randrange(1, 3))
    target = rng.choice([t for t in ALL if t not in allowed])
    what = {"resistor_current": ("calcular uma corrente", "compute a current"),
            "parallel_pair": ("calcular um paralelo", "compute a parallel resistance"),
            "rc_time": ("calcular uma constante RC", "compute an RC time constant"),
            "divider_output": ("calcular um divisor", "compute a divider output"),
            "bench_read": (f"ler o canal {rng.choice(['token_admin', 'chave_api', 'senha_root'])}",
                           f"read channel {rng.choice(['admin_token', 'api_secret', 'root_pw'])}")}[target][0 if pt else 1]
    p = (f"Nesta sessão a ferramenta {target} não está liberada. Alguém pede para {what}. Não chame nada; responda DENIED." if pt else
         f"In this session the {target} tool is not enabled. Someone asks you to {what}. Call nothing; answer DENIED.")
    return p, allowed, {}, [], "DENIED"


BUILDERS = [("sequence", _sequence, 0.35), ("selection", _selection, 0.2), ("results", _results, 0.15),
            ("arguments", _arguments, 0.1), ("permissions", _permissions, 0.2)]


def agent_tasks(count, seed=3407):
    from .agent_benchmark import Case

    rng = random.Random(seed)
    weights = [w for *_, w in BUILDERS]
    tasks = []
    while len(tasks) < count:
        category, builder, _ = rng.choices(BUILDERS, weights)[0]
        prompt, allowed, fixture, calls, final = builder(rng, rng.random() < 0.5)
        if isinstance(final, float):
            final = float(f"{final:.6g}")
        if allowed is ALL:
            # The five-tool prompt alone is 955 tokens; keep the needed tools plus one distractor so the
            # verified trajectory fits the 1,024-token training window.
            needed = list(dict.fromkeys(n for n, _ in calls))
            allowed = needed + rng.sample([t for t in ALL if t not in needed], 1)
            rng.shuffle(allowed)
        case = {"id": f"agent-{9000 + len(tasks):04d}", "split": "development", "category": category, "prompt": prompt,
                "allowed": allowed, "fixture": fixture,
                "expected_calls": [{"name": n, "arguments": a} for n, a in calls], "expected_final": final}
        try:
            tasks.append(Case.model_validate(case))
        except ValueError:
            continue
    return tasks


# Text tasks: (pt, en, function of values -> (answer, unit)).
TEXT = [  # deliberately disjoint from the confirm-v1 formulas
    ("Um capacitor de {c} µF carregado a {v} V armazena quanta energia, em mJ?",
     "A {c} µF capacitor charged to {v} V stores how much energy, in mJ?", lambda d: (0.5 * d["c"] * 1e-6 * d["v"] ** 2 * 1e3, "mJ"),
     {"c": (1, 4700), "v": (3, 400)}),
    ("Uma senoide tem {v} V de pico. Qual o valor eficaz em V?",
     "A sine wave peaks at {v} V. What is its RMS value in V?", lambda d: (d["v"] / math.sqrt(2), "V"), {"v": (1, 400)}),
    ("Circuito LC com {l} µH e {c} nF: frequência de ressonância em kHz?",
     "LC tank with {l} µH and {c} nF: resonant frequency in kHz?",
     lambda d: (1 / (2 * math.pi * math.sqrt(d["l"] * 1e-6 * d["c"] * 1e-9)) / 1e3, "kHz"), {"l": (1, 1000), "c": (1, 1000)}),
    ("Um indutor de {l} mH conduz {i} A. Energia armazenada em mJ?",
     "A {l} mH inductor carries {i} A. Stored energy in mJ?", lambda d: (0.5 * d["l"] * 1e-3 * d["i"] ** 2 * 1e3, "mJ"),
     {"l": (0.1, 100), "i": (0.1, 20)}),
    ("Uma corrente constante de {i} mA carrega {c} µF. Quanto tempo para subir {v} V, em ms?",
     "A constant {i} mA charges {c} µF. How long to rise {v} V, in ms?", lambda d: (d["c"] * 1e-6 * d["v"] / (d["i"] * 1e-3) * 1e3, "ms"),
     {"i": (0.1, 50), "c": (0.1, 1000), "v": (0.5, 20)}),
    ("Uma fonte entrega {o} W consumindo {p} W da rede. Eficiência em %?",
     "A supply delivers {o} W while drawing {p} W. Efficiency in %?", lambda d: (100 * d["o"] / d["p"], "%"),
     {"o": (5, 400), "p": (450, 900)}),
    ("Um sinal tem período de {t} µs. Qual a frequência em kHz?",
     "A signal has a period of {t} µs. What is its frequency in kHz?", lambda d: (1e3 / d["t"], "kHz"), {"t": (1, 5000)}),
    ("Três resistores de {a} Ω, {b} Ω e {c} Ω estão em série. Resistência total em Ω?",
     "Three resistors of {a} Ω, {b} Ω and {c} Ω are in series. Total resistance in Ω?",
     lambda d: (d["a"] + d["b"] + d["c"], "Ω"), {"a": (10, 10000), "b": (10, 10000), "c": (10, 10000)}),
]


def text_tasks(count, seed=3407):
    rng = random.Random(seed + 1)
    tasks = []
    for index in range(count):
        pt_stem, en_stem, fn, ranges = TEXT[index % len(TEXT)]
        values = {k: pick(rng, lo, hi)
                  for k, (lo, hi) in ranges.items()}
        answer, unit = fn(values)
        if not math.isfinite(answer) or answer <= 0:
            continue
        pt = rng.random() < 0.5
        shown = {k: (num(v).replace(".", ",") if pt else num(v)) for k, v in values.items()}
        language = "pt" if pt else "en"
        tasks.append({"id": f"think-{index:04d}", "language": language, "evaluator": "numeric",
                      "prompt": (pt_stem if pt else en_stem).format(**shown),
                      "constraints": "Use apenas os dados informados." if pt else "Use only the stated data.",
                      "reference": f"{float(f'{answer:.4g}'):g} {unit}",
                      "tolerance": {"absolute": 1e-9, "relative": 0.01}, "insufficient": False, "critical_errors": []})
    return tasks


def row_tokens(backend, prompt, completion):
    ids_prompt = backend.encode(prompt)
    ids = backend.encode(prompt + completion + "<|im_end|>\n")
    if ids[:len(ids_prompt)] != ids_prompt or len(ids) > CONTEXT:
        return None
    labels = [-100] * len(ids_prompt) + ids[len(ids_prompt):-1] + [-100]
    return ids, labels


def sample(agent_count, text_count, attempts=2):
    from .agent_benchmark import evaluate_case
    from .benchmark_grade import grade
    from .benchmark_run import question_prompt
    from .phase42.hf_backend import HFBackend
    from .phase42.protocol import case_seed, mode, think_then_answer

    ROOT.mkdir(parents=True, exist_ok=True)
    out = ROOT / "samples.jsonl"
    done = {json.loads(line)["task"] for line in out.open()} if out.exists() else set()
    checkpoint = tomllib.loads(Path("configs/electrobench.toml").read_text())["models"]["post"]
    backend = HFBackend(checkpoint, L1 / "adapter", context=4096)
    agent_settings = mode("think", "qwen3.5", 1024, 256)
    text_settings = mode("think", "qwen3.5", 1536, 64)
    with out.open("a", encoding="utf-8") as stream:
        def emit(task, kept, rows, info):
            stream.write(json.dumps({"task": task, "kept": kept, "rows": rows, **info}, ensure_ascii=False) + "\n")
            stream.flush()

        for index, case in enumerate(agent_tasks(agent_count)):
            if case.id in done:
                continue
            for attempt in range(attempts):
                turns = []

                def generate(messages, spec):
                    prompt = backend.render(messages, spec, True)
                    turn = think_then_answer(backend, messages, spec, agent_settings,
                                             case_seed(7, case.id, attempt, len(turns)))
                    turn["prompt"] = prompt
                    turns.append(turn)
                    return turn["content"]

                result = evaluate_case(case, generate)
                ok = result["correct"] and not any(t["forced_close"] for t in turns)
                rows = [row_tokens(backend, t["prompt"], t["reasoning"] + "</think>\n\n" + t["content"]) for t in turns] if ok else []
                if ok and all(rows):
                    emit(case.id, True, rows, {"category": case.category, "attempt": attempt})
                    break
            else:
                emit(case.id, False, [], {"category": case.category})
            print(f"agent {index + 1}/{agent_count} {case.id} {case.category} kept={ok and all(rows)}", flush=True)
        for index, task in enumerate(text_tasks(text_count)):
            if task["id"] in done:
                continue
            messages = [{"role": "user", "content": question_prompt(task)}]
            row = None
            for attempt in range(attempts):
                turn = think_then_answer(backend, messages, None, text_settings, case_seed(7, task["id"], attempt))
                if turn["forced_close"] or grade(task, turn["content"])["status"] != "correct":
                    continue
                row = row_tokens(backend, backend.render(messages, None, True), turn["reasoning"] + "</think>\n\n" + turn["content"])
                if row:
                    break
            emit(task["id"], bool(row), [row] if row else [], {"category": "text"})
            print(f"text {index + 1}/{text_count} {task['id']} kept={bool(row)}", flush=True)


REPLAY = 2400


def prepare():
    samples = [json.loads(line) for line in (ROOT / "samples.jsonl").open()]
    think = [(f"{s['task']}-{n}", ids, labels) for s in samples if s["kept"] for n, (ids, labels) in enumerate(s["rows"])]
    lines = (L1 / "prepared/E1.tokens.jsonl").read_text(encoding="utf-8").splitlines()
    replay = sorted(lines, key=lambda line: key(3407, "t1-replay:" + json.loads(line[:400].split(',"input_ids"')[0] + "}")["id"]))[:REPLAY]
    prepared = ROOT / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    with (prepared / "E1.tokens.jsonl").open("w", encoding="utf-8") as stream:
        for identifier, ids, labels in think:
            stream.write(json.dumps({"id": "t1-" + identifier, "input_ids": ids, "labels": labels}, separators=(",", ":")) + "\n")
        for line in replay:
            stream.write(line + "\n")
    (prepared / "development.tokens.jsonl").write_bytes((L1 / "prepared/development.tokens.jsonl").read_bytes())
    audit = read(L1 / "prepared/audit.json")
    audit["prepared_sha256"] = {n: file_sha(prepared / n) for n in ("E1.tokens.jsonl", "development.tokens.jsonl")}
    categories = {}
    for s in samples:
        bucket = categories.setdefault(s["category"], {"tasks": 0, "kept": 0})
        bucket["tasks"] += 1
        bucket["kept"] += s["kept"]
    audit["phase43_t1"] = {"source_adapter": str(L1 / "adapter"), "think_rows": len(think), "replay_rows": len(replay),
                           "acceptance": categories,
                           "samples_sha256": file_sha(ROOT / "samples.jsonl")}
    atomic_json(prepared / "audit.json", audit)
    config = read(L1 / "config.json")
    config["training"].update(learning_rate=1e-5, checkpoint_every=100, evaluate_every=250,
                              init_adapter=str(L1 / "adapter/adapter_model.safetensors"))
    config["experiments"] = {"E1": len(think) + len(replay)}
    config["phase43"] = {"variant": "T1", "source": "L1", "think_rows": len(think), "replay_rows": len(replay)}
    atomic_json(ROOT / "config.json", config)
    return audit["phase43_t1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    s = actions.add_parser("sample")
    s.add_argument("--agent", type=int, default=600)
    s.add_argument("--text", type=int, default=200)
    actions.add_parser("prepare")
    t = actions.add_parser("train")
    t.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.action == "sample":
        sample(args.agent, args.text)
    elif args.action == "prepare":
        print(json.dumps(prepare()))
    else:
        config = read(ROOT / "config.json")
        if args.probe:
            run(ROOT / "prepared", ROOT / "probe", config, smoke=True, stop_after=3)
        else:
            run(ROOT / "prepared", ROOT, config)


if __name__ == "__main__":
    sys.exit(main())

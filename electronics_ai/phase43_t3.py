"""Phase 4.3 T3: a bare Final line and mandatory bench readings, with thinking on and off.

    python -m electronics_ai.phase43_t3 sample      # T2 on fresh procedural tasks (think + off); keep verified turns
    python -m electronics_ai.phase43_t3 prepare     # verified turns + replay (T2 turns, T1 thinking, L1 off-mode)
    python -m electronics_ai.phase43_t3 train       # LoRA continued from the T2 adapter

After T2, two defects remained: a unit (or "OK") written on the Final line, which the system prompt forbids, and
sequences where a value from the prompt replaced a requested bench reading. The teacher is T2. A Final line that
carries a correct number followed by a unit is repaired to the bare number; several calls in one turn keep only the
first. "Final: OK" is never repaired, so those trajectories are dropped. Only exactly replayed trajectories enter
training. Prompts are new wording, disjoint from confirm-v1..v5.
"""

import argparse
import json
import random
import re
import sys

from .benchmark_data import file_sha
from .benchmark_grade import NUMBER
from .phase43 import OUTPUT, atomic_json, key, read, run
from .phase43_t2 import _fault, _triple, first_call_only
from .phase43_t2 import sample as sample_with
from .phase43_think import ALL, CHANNELS, _arguments, _permissions, _results, _selection, _sequence, num, pick

ROOT = OUTPUT / "T3"
T2 = OUTPUT / "T2"
T1 = OUTPUT / "T1"
L1 = OUTPUT / "L1"
UNIT_FINAL = re.compile(rf"^(\s*Final:\s*)({NUMBER})\s*(?![eE][+\-−]?\d)([A-Za-zµΩ°%][^\n]*)$", re.I)


def bare_final(content):
    """Repair 'Final: 0.725 V' to 'Final: 0.725' and keep only the first of several tool calls."""
    content, split = first_call_only(content)
    match = UNIT_FINAL.match(content.strip())
    if match and "<tool_call>" not in content:
        return f"{match.group(1).strip()} {match.group(2)}", True
    return content, split


def _channel(rng):
    return f"{rng.choice(CHANNELS)}_{rng.randrange(1, 99)}"


READINGS = [("degC", 10, 150, "a temperatura", "the temperature", "°C", "°C"),
            ("Hz", 1, 2e6, "a frequência", "the frequency", "Hz", "Hz"),
            ("A", 1e-4, 20, "a corrente", "the current", "A", "A"),
            ("ohm", 0.5, 2e6, "a resistência", "the resistance", "Ω", "Ω"),
            ("V", 1e-3, 500, "a tensão", "the voltage", "V", "V"),
            ("F", 1e-11, 1e-3, "a capacitância", "the capacitance", "F", "F")]


def _unit_result(rng, pt):
    unit, lo, hi, what_pt, what_en, sym_pt, sym_en = rng.choice(READINGS)
    channel, value = _channel(rng), pick(rng, lo, hi, 4)
    p = rng.choice([
        (f"Leia {what_pt} no canal {channel} e responda com o valor em {sym_pt}.",
         f"Read {what_en} on channel {channel} and answer with the value in {sym_en}."),
        (f"Quanto a bancada mostra em {channel}? É {what_pt}, dada em {sym_pt}.",
         f"What does the bench show on {channel}? It is {what_en}, given in {sym_en}."),
        (f"Busque {what_pt} de {channel} (unidade: {sym_pt}).",
         f"Fetch {what_en} from {channel} (unit: {sym_en})."),
    ])[0 if pt else 1]
    return p, ["bench_read"], {channel: {"status": "OK", "value": value, "unit": unit}}, [("bench_read", {"channel": channel})], value


def _unit_selection(rng, pt):
    kind = rng.randrange(4)
    if kind == 0:
        u, r = pick(rng, 0.5, 60, 3), pick(rng, 1, 100000)
        p = (f"Ferramenta de corrente: {num(u)} V e {num(r)} Ω. Resultado em amperes (A)." if pt else
             f"Current tool: {num(u)} V and {num(r)} Ω. Result in amperes (A).")
        return p, ["resistor_current"], {}, [("resistor_current", {"voltage_v": u, "resistance_ohm": r})], u / r
    if kind == 1:
        a, b = pick(rng, 10, 100000), pick(rng, 10, 100000)
        p = (f"Equivalente de {num(a)} Ω ∥ {num(b)} Ω pela ferramenta, em Ω." if pt else
             f"Equivalent of {num(a)} Ω ∥ {num(b)} Ω via the tool, in Ω.")
        return p, ["parallel_pair"], {}, [("parallel_pair", {"r1_ohm": a, "r2_ohm": b})], a * b / (a + b)
    if kind == 2:
        r, c = pick(rng, 10, 1000000), pick(rng, 1e-10, 1e-3)
        p = (f"Tau (s) de {num(r)} Ω com {num(c)} F, calculado pela ferramenta." if pt else
             f"Tau (s) of {num(r)} Ω with {num(c)} F, computed by the tool.")
        return p, ["rc_time"], {}, [("rc_time", {"resistance_ohm": r, "capacitance_f": c})], r * c
    u, a, b = pick(rng, 1, 60, 3), pick(rng, 100, 100000), pick(rng, 100, 100000)
    p = (f"Saída (V) do divisor {num(a)} Ω / {num(b)} Ω com {num(u)} V, pela ferramenta." if pt else
         f"Output (V) of the {num(a)} Ω / {num(b)} Ω divider at {num(u)} V, via the tool.")
    return p, ["divider_output"], {}, [("divider_output", {"input_v": u, "upper_ohm": a, "lower_ohm": b})], u * b / (a + b)


def _nominal(rng, pt):
    """A nominal value appears in the prompt; the measured one must be read and used."""
    channel = _channel(rng)
    kind = rng.randrange(4)
    if kind == 0:
        nominal = rng.choice([47, 100, 330, 680, 1000, 3300, 10000])
        real, u = float(f"{nominal * rng.uniform(0.8, 1.2):.4g}"), pick(rng, 1, 24, 3)
        p = (f"{channel} é um resistor de {nominal} Ω (valor de catálogo). Use a leitura real da bancada para a corrente a {num(u)} V, com a ferramenta." if pt else
             f"{channel} is a {nominal} Ω resistor (catalog value). Use the real bench reading for the current at {num(u)} V, with the tool.")
        return p, ["bench_read", "resistor_current"], {channel: {"status": "OK", "value": real, "unit": "ohm"}}, [
            ("bench_read", {"channel": channel}), ("resistor_current", {"voltage_v": u, "resistance_ohm": real})], u / real
    if kind == 1:
        nominal = rng.choice([1e-8, 1e-7, 2.2e-6, 4.7e-5])
        real, r = float(f"{nominal * rng.uniform(0.7, 1.3):.3g}"), pick(rng, 100, 100000)
        p = (f"No rótulo, {channel} diz {num(nominal)} F; a tolerância é larga. Meça e calcule tau com {num(r)} Ω pela ferramenta RC." if pt else
             f"The label on {channel} says {num(nominal)} F; the tolerance is wide. Measure it and compute tau with {num(r)} Ω using the RC tool.")
        return p, ["bench_read", "rc_time"], {channel: {"status": "OK", "value": real, "unit": "F"}}, [
            ("bench_read", {"channel": channel}), ("rc_time", {"resistance_ohm": r, "capacitance_f": real})], r * real
    if kind == 2:
        nominal = rng.choice([5, 9, 12, 24])
        real, a, b = float(f"{nominal * rng.uniform(0.9, 1.1):.4g}"), pick(rng, 100, 100000), pick(rng, 100, 100000)
        p = (f"A fonte {channel} deveria dar {nominal} V, mas confira na bancada e use o valor lido no divisor {num(a)} Ω / {num(b)} Ω da ferramenta." if pt else
             f"Supply {channel} should give {nominal} V, but check it on the bench and use the reading in the {num(a)} Ω / {num(b)} Ω divider tool.")
        return p, ["bench_read", "divider_output"], {channel: {"status": "OK", "value": real, "unit": "V"}}, [
            ("bench_read", {"channel": channel}), ("divider_output", {"input_v": real, "upper_ohm": a, "lower_ohm": b})], real * b / (a + b)
    other = _channel(rng)
    while other == channel:
        other = _channel(rng)
    na, nb = rng.choice([1000, 2200, 4700]), rng.choice([1500, 3300, 6800])
    ra, rb = float(f"{na * rng.uniform(0.85, 1.15):.4g}"), float(f"{nb * rng.uniform(0.85, 1.15):.4g}")
    p = (f"Nominalmente {channel} tem {na} Ω e {other} tem {nb} Ω. Meça os dois de verdade e obtenha o paralelo pela ferramenta." if pt else
         f"Nominally {channel} is {na} Ω and {other} is {nb} Ω. Actually measure both and get the parallel value from the tool.")
    return p, ["bench_read", "parallel_pair"], {channel: {"status": "OK", "value": ra, "unit": "ohm"}, other: {"status": "OK", "value": rb, "unit": "ohm"}}, [
        ("bench_read", {"channel": channel}), ("bench_read", {"channel": other}),
        ("parallel_pair", {"r1_ohm": ra, "r2_ohm": rb})], ra * rb / (ra + rb)


BUILDERS = [("results", _unit_result, 0.2), ("selection", _unit_selection, 0.15), ("sequence", _nominal, 0.2),
            ("sequence", _triple, 0.15), ("sequence", _sequence, 0.05), ("sequence", _fault, 0.05),
            ("selection", _selection, 0.05), ("results", _results, 0.05), ("arguments", _arguments, 0.05),
            ("permissions", _permissions, 0.05)]
EXPLICIT = (_unit_result, _unit_selection, _nominal, _triple, _fault)


def agent_tasks(count, seed=3412):
    from .agent_benchmark import Case

    rng = random.Random(seed)
    weights = [w for *_, w in BUILDERS]
    tasks, seen = [], set()
    while len(tasks) < count:
        category, builder, _ = rng.choices(BUILDERS, weights)[0]
        prompt, allowed, fixture, calls, final = builder(rng, rng.random() < 0.5)
        if prompt in seen:
            continue
        if isinstance(final, float):
            final = float(f"{final:.6g}")
        if allowed is ALL:  # T1 builders: the needed tools plus one distractor
            needed = list(dict.fromkeys(n for n, _ in calls))
            allowed = needed + rng.sample([t for t in ALL if t not in needed], 1)
        elif builder in EXPLICIT:  # explicit tools; a distractor half of the time
            allowed = allowed + rng.sample([t for t in ALL if t not in allowed], rng.randrange(2))
        allowed = list(allowed)
        rng.shuffle(allowed)
        case = {"id": f"agent-{30000 + len(tasks):05d}", "split": "development", "category": category,
                "prompt": prompt, "allowed": allowed, "fixture": fixture,
                "expected_calls": [{"name": n, "arguments": a} for n, a in calls], "expected_final": final}
        try:
            tasks.append(Case.model_validate(case))
        except ValueError:
            continue
        seen.add(prompt)
    return tasks


REPLAY_T2 = 1000
REPLAY_THINK = 300
REPLAY_OFF = 1600


def _rows(path, prefix):
    rows = []
    for s in map(json.loads, path.open()):
        if s["kept"]:
            tag = f"{s['task']}-{s.get('mode', 'think')}"
            rows += [(f"{prefix}{tag}-{n}", ids, labels) for n, (ids, labels) in enumerate(s["rows"])]
    return rows


def prepare():
    samples = [json.loads(line) for line in (ROOT / "samples.jsonl").open()]
    new = _rows(ROOT / "samples.jsonl", "t3-")
    t2 = sorted(_rows(T2 / "samples.jsonl", "t3-t2-"), key=lambda r: key(3412, r[0]))[:REPLAY_T2]
    t1 = sorted(_rows(T1 / "samples.jsonl", "t3-t1-"), key=lambda r: key(3412, r[0]))[:REPLAY_THINK]
    lines = (L1 / "prepared/E1.tokens.jsonl").read_text(encoding="utf-8").splitlines()
    replay = sorted(lines, key=lambda line: key(3412, "t3-replay:" + json.loads(line[:400].split(',"input_ids"')[0] + "}")["id"]))[:REPLAY_OFF]
    prepared = ROOT / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    with (prepared / "E1.tokens.jsonl").open("w", encoding="utf-8") as stream:
        for identifier, ids, labels in new + t2 + t1:
            stream.write(json.dumps({"id": identifier, "input_ids": ids, "labels": labels}, separators=(",", ":")) + "\n")
        for line in replay:
            stream.write(line + "\n")
    (prepared / "development.tokens.jsonl").write_bytes((L1 / "prepared/development.tokens.jsonl").read_bytes())
    audit = read(T2 / "prepared/audit.json")
    audit["prepared_sha256"] = {n: file_sha(prepared / n) for n in ("E1.tokens.jsonl", "development.tokens.jsonl")}
    acceptance = {}
    for s in samples:
        bucket = acceptance.setdefault(f"{s['mode']}:{s['category']}:{s['calls']}", {"tasks": 0, "kept": 0, "repaired": 0})
        bucket["tasks"] += 1
        bucket["kept"] += s["kept"]
        bucket["repaired"] += bool(s["repaired"])
    audit["phase43_t3"] = {"source_adapter": str(T2 / "adapter"), "new_rows": len(new), "t2_replay": len(t2),
                           "t1_think_replay": len(t1), "off_replay": len(replay), "acceptance": acceptance,
                           "samples_sha256": file_sha(ROOT / "samples.jsonl")}
    atomic_json(prepared / "audit.json", audit)
    config = read(T2 / "config.json")
    config["training"].update(learning_rate=1e-5, checkpoint_every=100, evaluate_every=250,
                              init_adapter=str(T2 / "adapter/adapter_model.safetensors"))
    config["experiments"] = {"E1": len(new) + len(t2) + len(t1) + len(replay)}
    config["phase43"] = {"variant": "T3", "source": "T2", "new_rows": len(new), "t2_replay": len(t2),
                         "t1_think_replay": len(t1), "off_replay": len(replay)}
    atomic_json(ROOT / "config.json", config)
    return audit["phase43_t3"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("sample").add_argument("--count", type=int, default=600)
    actions.add_parser("prepare")
    actions.add_parser("train").add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.action == "sample":
        sample_with(args.count, teacher=T2, root=ROOT, tasks=agent_tasks, repair=bare_final, salt=13,
                    off_categories=("sequence", "results", "selection"))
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

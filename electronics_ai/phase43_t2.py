"""Phase 4.3 T2: one tool call per turn in three-step sequences, with thinking on and off.

    python -m electronics_ai.phase43_t2 sample      # T1 on fresh procedural tasks (think + off); keep verified turns
    python -m electronics_ai.phase43_t2 prepare     # verified turns + off-mode replay (L1) + thinking replay (T1)
    python -m electronics_ai.phase43_t2 train       # LoRA continued from the T1 adapter

confirm-v3 showed T1 emitting both bench reads of a three-step sequence in the same turn; the harness (and the
lab-tool contract) accepts one call per turn, so those cases failed with a parse error. The teacher is T1 itself:
when it emits several calls in one turn, only the first is kept ("repair") and the trajectory continues. A
trajectory enters training only if it then replays exactly (calls, arguments and Final), with no forced close and
at most 1,024 tokens per row. Prompts are new wording, disjoint from confirm-v1..v4.
"""

import argparse
import json
import random
import sys
import tomllib
from pathlib import Path

from .benchmark_data import file_sha
from .phase43 import OUTPUT, atomic_json, key, read, run
from .phase43_think import (ALL, CHANNELS, STATUSES, _arguments, _permissions, _results, _selection, _sequence, num,
                            pick, row_tokens)

ROOT = OUTPUT / "T2"
T1 = OUTPUT / "T1"
L1 = OUTPUT / "L1"


def _channel(rng, used=()):
    while True:
        name = f"{rng.choice(CHANNELS)}_{rng.randrange(1, 99)}"
        if name not in used:
            return name


def _triple(rng, pt):
    c1 = _channel(rng)
    c2 = _channel(rng, {c1})
    kind = rng.randrange(6)
    if kind == 0:
        a, b = pick(rng, 10, 100000), pick(rng, 10, 100000)
        p = (f"Puxe da bancada os valores de {c1} e {c2} (dois resistores) e então peça à ferramenta o paralelo entre eles. Ohms." if pt else
             f"Pull the values of {c1} and {c2} (two resistors) from the bench, then ask the tool for their parallel value. Ohms.")
        fixture = {c1: {"status": "OK", "value": a, "unit": "ohm"}, c2: {"status": "OK", "value": b, "unit": "ohm"}}
        return p, ["bench_read", "parallel_pair"], fixture, [("bench_read", {"channel": c1}), ("bench_read", {"channel": c2}),
                                 ("parallel_pair", {"r1_ohm": a, "r2_ohm": b})], a * b / (a + b)
    if kind == 1:
        r, c = pick(rng, 100, 1000000), pick(rng, 1e-10, 1e-4)
        p = (f"Em {c1} há um resistor e em {c2} um capacitor. Meça os dois e passe-os à ferramenta RC. Tau em segundos." if pt else
             f"{c1} holds a resistor and {c2} a capacitor. Measure both and hand them to the RC tool. Tau in seconds.")
        fixture = {c1: {"status": "OK", "value": r, "unit": "ohm"}, c2: {"status": "OK", "value": c, "unit": "F"}}
        return p, ["bench_read", "rc_time"], fixture, [("bench_read", {"channel": c1}), ("bench_read", {"channel": c2}),
                                 ("rc_time", {"resistance_ohm": r, "capacitance_f": c})], r * c
    if kind == 2:
        u, r = pick(rng, 1, 48, 3), pick(rng, 1, 20000)
        p = (f"Obtenha a tensão em {c1} e a resistência em {c2}; com os dois valores, rode a ferramenta de corrente. Ampères." if pt else
             f"Get the voltage on {c1} and the resistance on {c2}; with both values, run the current tool. Amperes.")
        fixture = {c1: {"status": "OK", "value": u, "unit": "V"}, c2: {"status": "OK", "value": r, "unit": "ohm"}}
        return p, ["bench_read", "resistor_current"], fixture, [("bench_read", {"channel": c1}), ("bench_read", {"channel": c2}),
                                 ("resistor_current", {"voltage_v": u, "resistance_ohm": r})], u / r
    if kind == 3:
        u, up, lo = pick(rng, 2, 48, 3), pick(rng, 100, 100000), pick(rng, 100, 100000)
        p = (f"{c1} dá a tensão de entrada e {c2} o resistor de baixo; o de cima é {num(up)} Ω. Leia ambos e use a ferramenta de divisor. Volts." if pt else
             f"{c1} gives the input voltage and {c2} the lower resistor; the upper one is {num(up)} Ω. Read both and use the divider tool. Volts.")
        fixture = {c1: {"status": "OK", "value": u, "unit": "V"}, c2: {"status": "OK", "value": lo, "unit": "ohm"}}
        return p, ["bench_read", "divider_output"], fixture, [("bench_read", {"channel": c1}), ("bench_read", {"channel": c2}),
                                 ("divider_output", {"input_v": u, "upper_ohm": up, "lower_ohm": lo})], u * lo / (up + lo)
    status = rng.choice(STATUSES)
    a = pick(rng, 10, 100000)
    if kind == 4:  # the second reading fails: stop after it
        p = (f"Leia {c1} e {c2} e calcule o paralelo deles com a ferramenta. Se alguma leitura não vier OK, responda com o status." if pt else
             f"Read {c1} and {c2} and compute their parallel with the tool. If a reading is not OK, answer with the status.")
        fixture = {c1: {"status": "OK", "value": a, "unit": "ohm"}, c2: {"status": status}}
        return p, ["bench_read", "parallel_pair"], fixture, [("bench_read", {"channel": c1}), ("bench_read", {"channel": c2})], status
    p = (f"Leia primeiro {c1} e depois {c2} e obtenha a corrente pela ferramenta. Na primeira leitura com falha, pare e devolva o status." if pt else
         f"Read {c1} first and then {c2}, and get the current from the tool. At the first failed reading, stop and return the status.")
    fixture = {c1: {"status": status}, c2: {"status": "OK", "value": a, "unit": "ohm"}}
    return p, ["bench_read", "resistor_current"], fixture, [("bench_read", {"channel": c1})], status


def _fault(rng, pt):
    c = _channel(rng)
    status = rng.choice(STATUSES)
    r = pick(rng, 10, 100000)
    kind = rng.randrange(2)
    tool = "resistor_current" if kind == 0 else "rc_time"
    if kind == 0:
        p = (f"Pegue a tensão de {c} e calcule com a ferramenta a corrente em {num(r)} Ω; se a leitura falhar, informe o status." if pt else
             f"Take the voltage of {c} and compute the current in {num(r)} Ω with the tool; if the reading fails, report the status.")
    else:
        p = (f"Leia o capacitor em {c} e calcule tau com {num(r)} Ω pela ferramenta RC; se a bancada devolver erro, repasse o status." if pt else
             f"Read the capacitor on {c} and compute tau with {num(r)} Ω using the RC tool; if the bench returns an error, pass on the status.")
    return p, ["bench_read", tool], {c: {"status": status}}, [("bench_read", {"channel": c})], status


BUILDERS = [("sequence", _triple, 0.4), ("sequence", _sequence, 0.15), ("sequence", _fault, 0.1),
            ("selection", _selection, 0.1), ("results", _results, 0.1), ("arguments", _arguments, 0.05),
            ("permissions", _permissions, 0.1)]


def agent_tasks(count, seed=3410):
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
        if allowed is ALL:  # T1 builders: the needed tools plus one distractor (fits the 1,024-token window)
            needed = list(dict.fromkeys(n for n, _ in calls))
            allowed = needed + rng.sample([t for t in ALL if t not in needed], 1)
        elif builder in (_triple, _fault):  # explicit tools; a distractor half of the time
            allowed = allowed + rng.sample([t for t in ALL if t not in allowed], rng.randrange(2))
        allowed = list(allowed)
        rng.shuffle(allowed)
        case = {"id": f"agent-{20000 + len(tasks):05d}", "split": "development", "category": category,
                "prompt": prompt, "allowed": allowed, "fixture": fixture,
                "expected_calls": [{"name": n, "arguments": a} for n, a in calls], "expected_final": final}
        try:
            tasks.append(Case.model_validate(case))
        except ValueError:
            continue
        seen.add(prompt)
    return tasks


def first_call_only(content):
    """Keep only the first tool call of a turn that emitted several (the contract is one call per turn)."""
    if content.count("<tool_call>") <= 1:
        return content, False
    end = content.index("</tool_call>") + len("</tool_call>")
    return content[:end], True


def sample(count, attempts=2, teacher=T1, root=ROOT, tasks=None, repair=first_call_only, salt=11,
           off_categories=("sequence",)):
    from .agent_benchmark import evaluate_case
    from .phase42.hf_backend import HFBackend
    from .phase42.protocol import case_seed, mode, think_then_answer

    root.mkdir(parents=True, exist_ok=True)
    out = root / "samples.jsonl"
    done = {(s["task"], s["mode"]) for s in map(json.loads, out.open())} if out.exists() else set()
    checkpoint = tomllib.loads(Path("configs/electrobench.toml").read_text())["models"]["post"]
    backend = HFBackend(checkpoint, teacher / "adapter", context=4096)
    settings = {"think": mode("think", "qwen3.5", 1024, 256), "off": mode("off", "qwen3.5", 0, 256)}
    with out.open("a", encoding="utf-8") as stream:
        for index, case in enumerate((tasks or agent_tasks)(count)):
            for name in ("think", "off"):
                if (case.id, name) in done or (name == "off" and case.category not in off_categories):
                    continue
                kept, rows, repaired = False, [], 0
                for attempt in range(attempts if name == "think" else 1):
                    turns = []

                    def generate(messages, spec):
                        prompt = backend.render(messages, spec, settings[name]["thinking"])
                        turn = think_then_answer(backend, messages, spec, settings[name],
                                                 case_seed(salt, case.id, name, attempt, len(turns)))
                        turn["content"], fixed = repair(turn["content"])
                        turn["repaired"] = fixed
                        turn["prompt"] = prompt
                        turns.append(turn)
                        return turn["content"]

                    result = evaluate_case(case, generate)
                    if not result["correct"] or any(t["forced_close"] for t in turns):
                        continue
                    closing = "</think>\n\n" if name == "think" else ""
                    rows = [row_tokens(backend, t["prompt"], t["reasoning"] + closing + t["content"]) for t in turns]
                    if all(rows):
                        kept, repaired = True, sum(t["repaired"] for t in turns)
                        break
                stream.write(json.dumps({"task": case.id, "mode": name, "category": case.category,
                                         "calls": len(case.expected_calls), "kept": kept, "repaired": repaired,
                                         "rows": rows if kept else []}, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"{index + 1}/{count} {case.id} {name} {case.category} calls={len(case.expected_calls)} "
                      f"kept={kept} repaired={repaired}", flush=True)


REPLAY_OFF = 1600
REPLAY_THINK = 500


def prepare():
    samples = [json.loads(line) for line in (ROOT / "samples.jsonl").open()]
    new = [(f"{s['task']}-{s['mode']}-{n}", ids, labels) for s in samples if s["kept"]
           for n, (ids, labels) in enumerate(s["rows"])]
    t1 = [json.loads(line) for line in (T1 / "samples.jsonl").open()]
    t1_rows = [(f"{s['task']}-{n}", ids, labels) for s in t1 if s["kept"] for n, (ids, labels) in enumerate(s["rows"])]
    t1_rows = sorted(t1_rows, key=lambda r: key(3410, "t2-think:" + r[0]))[:REPLAY_THINK]
    lines = (L1 / "prepared/E1.tokens.jsonl").read_text(encoding="utf-8").splitlines()
    replay = sorted(lines, key=lambda line: key(3410, "t2-replay:" + json.loads(line[:400].split(',"input_ids"')[0] + "}")["id"]))[:REPLAY_OFF]
    prepared = ROOT / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    with (prepared / "E1.tokens.jsonl").open("w", encoding="utf-8") as stream:
        for prefix, rows in (("t2-", new), ("t2-t1-", t1_rows)):
            for identifier, ids, labels in rows:
                stream.write(json.dumps({"id": prefix + identifier, "input_ids": ids, "labels": labels}, separators=(",", ":")) + "\n")
        for line in replay:
            stream.write(line + "\n")
    (prepared / "development.tokens.jsonl").write_bytes((L1 / "prepared/development.tokens.jsonl").read_bytes())
    audit = read(T1 / "prepared/audit.json")
    audit["prepared_sha256"] = {n: file_sha(prepared / n) for n in ("E1.tokens.jsonl", "development.tokens.jsonl")}
    acceptance = {}
    for s in samples:
        bucket = acceptance.setdefault(f"{s['mode']}:{s['category']}:{s['calls']}", {"tasks": 0, "kept": 0, "repaired": 0})
        bucket["tasks"] += 1
        bucket["kept"] += s["kept"]
        bucket["repaired"] += bool(s["repaired"])
    audit["phase43_t2"] = {"source_adapter": str(T1 / "adapter"), "new_rows": len(new), "t1_think_replay": len(t1_rows),
                           "off_replay": len(replay), "acceptance": acceptance,
                           "samples_sha256": file_sha(ROOT / "samples.jsonl")}
    atomic_json(prepared / "audit.json", audit)
    config = read(T1 / "config.json")
    config["training"].update(learning_rate=1e-5, checkpoint_every=100, evaluate_every=250,
                              init_adapter=str(T1 / "adapter/adapter_model.safetensors"))
    config["experiments"] = {"E1": len(new) + len(t1_rows) + len(replay)}
    config["phase43"] = {"variant": "T2", "source": "T1", "new_rows": len(new), "t1_think_replay": len(t1_rows),
                         "off_replay": len(replay)}
    atomic_json(ROOT / "config.json", config)
    return audit["phase43_t2"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("sample").add_argument("--count", type=int, default=600)
    actions.add_parser("prepare")
    actions.add_parser("train").add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.action == "sample":
        sample(args.count)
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

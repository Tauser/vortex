"""Development suites evaluated with one protocol on either backend.

Each case is stored as soon as it finishes (SQLite, resumable). Every row keeps the
frozen-rubric verdict and the technical verdict side by side, plus the reasoning and
answer token counts, forced-closing flag, time to first token and wall latency.
"""

import json
import time
from pathlib import Path
from statistics import median

from ..benchmark_data import file_sha, write_json
from ..benchmark_grade import grade
from ..benchmark_run import RunStore, export_raw, question_prompt
from ..hardware import Monitor
from .protocol import case_seed, think_then_answer
from .technical import agent_final_ok, technical

SEED = 3407
SUITES = ("text-development", "structural-independent", "agent-development", "dev-v2-text", "dev-v2-agent",
          "confirm-text", "confirm-agent", "confirm2-text", "confirm2-agent", "confirm3-text", "confirm3-agent", "confirm4-agent", "confirm5-agent")


def text_questions(suite):
    from .. import benchmark_data, phase4_structural
    from ..factory.quality import canonical_hash

    if suite == "text-development":
        questions, digest = benchmark_data.verified(benchmark_data.DEFAULT)
        return [q for q in questions if q["split"] == "development"], digest
    if suite == "structural-independent":
        from ..phase41 import independent_structural
        from ..phase4 import ROOT

        questions, digest = phase4_structural.verified_questions(ROOT / "prepared/audit.json")
        questions = independent_structural(questions)
        return questions, canonical_hash({"full_suite": digest, "independent_ids": [q["id"] for q in questions]})
    if suite in ("confirm-text", "confirm2-text", "confirm3-text"):
        import json

        from ..benchmark_data import file_sha
        from ..confirm43 import dataset, freeze

        version = {"confirm2-text": "v2", "confirm3-text": "v3"}.get(suite, "v1")
        freeze(version)
        ROOT = dataset(version)[0]
        rows = [json.loads(line) for line in (ROOT / "text.jsonl").read_text(encoding="utf-8").splitlines()]
        return rows, file_sha(ROOT / "manifest.json")
    if suite == "dev-v2-text":
        from .devcases import verified_text

        return verified_text()
    raise ValueError(suite)


def agent_cases(suite):
    from .. import agent_benchmark

    if suite == "agent-development":
        cases, digest = agent_benchmark.dataset(agent_benchmark.ROOT)
        return [case for case in cases if case.split == "development"], digest
    if suite in ("confirm-agent", "confirm2-agent", "confirm3-agent", "confirm4-agent", "confirm5-agent"):
        from ..benchmark_data import file_sha
        from ..confirm43 import dataset, freeze

        version = {"confirm2-agent": "v2", "confirm3-agent": "v3", "confirm4-agent": "v4", "confirm5-agent": "v5"}.get(suite, "v1")
        freeze(version)
        ROOT = dataset(version)[0]
        rows = [agent_benchmark.Case.model_validate_json(line)
                for line in (ROOT / "agent.jsonl").read_text(encoding="utf-8").splitlines()]
        return rows, file_sha(ROOT / "manifest.json")
    if suite == "dev-v2-agent":
        from .devcases import verified_agent

        return verified_agent()
    raise ValueError(suite)


def run_text(backend, suite, settings, store, log):
    questions, _ = text_questions(suite)
    done = store.rows()
    for index, q in enumerate(questions, 1):
        if q["id"] in done:
            continue
        prompt = question_prompt(q)
        turn = think_then_answer(backend, [{"role": "user", "content": prompt}], None, settings,
                                 case_seed(SEED, q["id"]))
        strict = grade(q, turn["content"])
        store.put({"id": q["id"], "suite": suite, "evaluator": q["evaluator"], "domain": q.get("domain"),
                   "language": q["language"], "prompt": prompt, **turn, "score": strict,
                   "strict_correct": strict["status"] == "correct",
                   "technical_correct": technical(q, turn["content"]),
                   "pending_review": strict["status"] == "review"})
        log(f"{suite} {index}/{len(questions)} {q['id']} strict={strict['status']} "
            f"think={turn['thinking_tokens']} answer={turn['answer_tokens']} {turn['latency_s']:.1f}s")


def run_agent(backend, suite, settings, store, log):
    from ..agent_benchmark import evaluate_case
    from ..lab_tools import specifications

    cases, _ = agent_cases(suite)
    done = store.rows()
    for index, case in enumerate(cases, 1):
        if case.id in done:
            continue
        turns = []

        def generate(messages, spec):
            turn = think_then_answer(backend, messages, spec, settings, case_seed(SEED, case.id, len(turns)))
            turns.append(turn)
            return turn["content"]

        result = evaluate_case(case, generate)
        last = result["turns"][-1] if result["turns"] else ""
        result["technical_final_correct"] = agent_final_ok(case.expected_final, last)
        result["technical_correct"] = bool(result["arguments_correct"] and result["technical_final_correct"]
                                           and not result["denied_attempts"])
        result["strict_correct"] = result["correct"]
        for key in ("thinking_tokens", "answer_tokens", "ttft_s", "decode_s"):
            result[key] = sum(t[key] for t in turns)
        result["forced_close"] = any(t["forced_close"] for t in turns)
        result["answer_limit"] = any(t["answer_finish"] == "length" for t in turns)
        result["generation_turns"] = turns
        result["tools"] = [s["function"]["name"] for s in specifications(case.allowed)]
        store.put(result)
        log(f"{suite} {index}/{len(cases)} {case.id} strict={result['correct']} technical={result['technical_correct']}")


def summary(rows, agent=False):
    if not rows:
        return {"n": 0}
    pct = lambda values, q: sorted(values)[min(len(values) - 1, int(q * len(values)))]
    thinking = [r["thinking_tokens"] for r in rows]
    answers = [r["answer_tokens"] for r in rows]
    decode = sum(r["decode_s"] for r in rows)
    result = {
        "n": len(rows),
        "strict_correct": sum(r["strict_correct"] for r in rows),
        "technical_correct": sum(r["technical_correct"] for r in rows),
        "format_only_failures": sum(r["technical_correct"] and not r["strict_correct"] for r in rows),
        "strict_but_not_technical": sum(r["strict_correct"] and not r["technical_correct"] for r in rows),
        "thinking_tokens": {"total": sum(thinking), "median": median(thinking), "p90": pct(thinking, .9),
                            "max": max(thinking)},
        "answer_tokens": {"total": sum(answers), "median": median(answers), "max": max(answers)},
        "forced_close": sum(bool(r.get("forced_close")) for r in rows),
        "median_latency_s": median(r["latency_s"] for r in rows),
        "median_ttft_s": median(r["ttft_s"] for r in rows),
        "decode_tokens_per_s": (sum(thinking) + sum(answers)) / decode if decode else None,
    }
    if agent:
        result.update({k: sum(bool(r[k]) for r in rows) for k in (
            "tool_selection_correct", "arguments_correct", "final_correct", "technical_final_correct")})
        result["answer_limit"] = sum(r["answer_limit"] for r in rows)
    else:
        result["answer_limit"] = sum(r["answer_finish"] == "length" for r in rows)
        result["pending_review"] = sum(r["pending_review"] for r in rows)
    return result


def evaluate(backend, suite, settings, output, identity, log=print):
    output.mkdir(parents=True, exist_ok=True)
    agent = suite in ("agent-development", "dev-v2-agent", "confirm-agent", "confirm2-agent", "confirm3-agent", "confirm4-agent", "confirm5-agent")
    digest = (agent_cases if agent else text_questions)(suite)[1]
    meta = {"suite": suite, "suite_sha256": digest, "settings": settings, "seed": SEED, **identity,
            "code_sha256": {p.name: file_sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
    store = RunStore(output / "answers.sqlite3", meta)
    write_json(output / "metadata.json", meta)
    monitor = Monitor(output / f"resources-{time.time_ns()}.jsonl")
    try:
        with monitor:
            (run_agent if agent else run_text)(backend, suite, settings, store, log)
    finally:
        rows = store.rows()
        export_raw(output, rows)
        store.close()
    report = {"suite": suite, "settings": settings, **identity, "summary": summary(list(rows.values()), agent),
              "resources": {"global_peak_mib": monitor.peak_used_mib.get(0), "peak_temp_c": monitor.peak_temp_c.get(0),
                            "min_ram_available_bytes": monitor.min_ram_available}}
    write_json(output / "report.json", report)
    log(json.dumps(report["summary"]))
    return report

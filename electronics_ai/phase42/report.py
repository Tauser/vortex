"""Consolidate Phase 4.2 results, including a read-only technical rescoring of Phase 4.1 answers."""

import json
from pathlib import Path
from statistics import median

from ..benchmark_data import write_json
from .technical import agent_final_ok, technical

ORIGINAL = {  # thinking-off answers produced by Phase 4.1 with the expanded 256-token budget
    "E0": {"text-development": "runs/phase41/diagnostic/E0/text-development",
           "agent-development": "runs/phase41/diagnostic/E0/agent-development",
           "structural": "runs/phase41/diagnostic/E0/structural"},
    "E1.1-B": {"text-development": "runs/phase41/E1.1-B/bench/text-development",
               "structural-independent": "runs/phase41/E1.1-B/bench/structural-independent",
               "agent-development": "runs/phase41/E1.1-B/bench/agent-development"},
}


def rows(path):
    file = Path(path) / "answers.jsonl"
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()] if file.exists() else []


def rescore_original(model):
    """Strict scores stay as recorded; the technical verdict is computed on the stored raw text."""
    from .suites import agent_cases, text_questions

    result = {}
    for suite, folder in ORIGINAL[model].items():
        answers = rows(folder)
        if suite == "agent-development":
            cases = {c.id: c for c in agent_cases(suite)[0]}
            answers = [a for a in answers if a["id"] in cases]
            technical_ok = [bool(a["arguments_correct"] and not a["denied_attempts"] and
                                 agent_final_ok(cases[a["id"]].expected_final, a["turns"][-1] if a["turns"] else ""))
                            for a in answers]
            result[suite] = {"n": len(answers), "strict_correct": sum(a["correct"] for a in answers),
                             "technical_correct": sum(technical_ok),
                             "median_latency_s": median(a["latency_s"] for a in answers), "thinking_tokens": 0}
            continue
        name = "structural-independent" if suite == "structural" else suite
        questions = {q["id"]: q for q in text_questions(name)[0]}
        answers = [a for a in answers if a["id"] in questions]
        result[name] = {"n": len(answers),
                        "strict_correct": sum(a["score"]["status"] == "correct" for a in answers),
                        "technical_correct": sum(technical(questions[a["id"]], a["raw"]) for a in answers),
                        "median_latency_s": median(a["latency_s"] for a in answers if "latency_s" in a),
                        "median_answer_tokens": median(a["new_tokens"] for a in answers), "thinking_tokens": 0}
    return result


VISION = {"E0": "runs/phase41/diagnostic/E0/vision/report.json",  # Phase 4.1 multimodal regression, greedy
          "E1.1-B": "runs/phase41/E1.1-B/bench/vision/report.json"}


def collect(root):
    matrix = {}
    for model in ("E0", "E1.1-B"):
        cells = matrix.setdefault(model, {})["off (Phase 4.1 answers)"] = rescore_original(model)
        vision = json.loads(Path(VISION[model]).read_text(encoding="utf-8"))
        cells["vision"] = {"correct": vision["correct"], "total": vision["total"]}
    for report in sorted(root.glob("*/*/*/report.json")):
        model, mode, suite = report.parts[-4:-1]
        # invalid first Qwen4 passes (control tokens dropped, see FASE42_QWEN4.md) stay on disk, out of the matrix
        if model in ("capacity", "servers", "oracle") or mode.endswith(".no-special") or suite.endswith(".no-special"):
            continue
        data = json.loads(report.read_text(encoding="utf-8"))
        cell = data.get("summary") or {k: data[k] for k in ("correct", "total", "lost_vs_E0", "gained_vs_E0") if k in data}
        matrix.setdefault(model, {}).setdefault(mode, {})[suite] = cell
    return matrix


def markdown(matrix, oracle):
    suites = ("text-development", "structural-independent", "agent-development", "dev-v2-text", "dev-v2-agent",
              "vision")
    lines = ["| Model | Mode | " + " | ".join(suites) + " |", "| --- | --- |" + " ---: |" * len(suites)]
    for model, modes in matrix.items():
        for mode, cells in modes.items():
            values = []
            for suite in suites:
                cell = cells.get(suite)
                if not cell:
                    values.append("—")
                elif "correct" in cell and "total" in cell:
                    values.append(f"{cell['correct']}/{cell['total']}")
                else:
                    values.append(f"{cell['strict_correct']}/{cell['n']} ({cell['technical_correct']})")
            lines.append(f"| {model} | {mode} | " + " | ".join(values) + " |")
    if oracle:
        lines.append(f"\nDeterministic oracle, structural-independent: {oracle['strict_correct']}/{oracle['n']}")
    lines.append("\nCells: strict (frozen rubric) / n, technical verdict in parentheses.")
    return "\n".join(lines)


def consolidate(root):
    matrix = collect(root)
    teacher = {}
    for report in sorted(root.glob("*/teacher-*/report.json")):
        data = json.loads(report.read_text(encoding="utf-8"))
        teacher[f"{report.parts[-3]}/{report.parts[-2]}"] = {
            k: data[k] for k in ("n", "validated", "by_kind", "technical_correct", "seconds_per_validated",
                                 "validated_per_hour", "forced_close") if k in data} | {
            "answer_budget": data["settings"]["answer_budget"], "thinking": data["settings"]["thinking"]}
    oracle_path = root / "oracle/report.json"
    oracle = json.loads(oracle_path.read_text()) if oracle_path.exists() else None
    if oracle:
        oracle = {k: v for k, v in oracle.items() if k != "rows"}
    write_json(root / "matrix.json", {"matrix": matrix, "oracle": oracle, "teacher": teacher})
    text = markdown(matrix, oracle)
    for name, row in teacher.items():
        text += (f"\nTeacher pilot {name} (thinking={row['thinking']}, answer budget {row['answer_budget']}): "
                 f"{row['validated']}/{row['n']} validated by ngspice, {row['validated_per_hour']:.0f}/h")
    (root / "matrix.md").write_text(text + "\n", encoding="utf-8")
    print(text)

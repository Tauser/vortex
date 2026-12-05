"""Coverage-aware summaries and matched-model comparisons."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from .benchmark_data import write_json

SCORED = {"correct", "incorrect"}


def metrics(rows):
    status = Counter(r["status"] for r in rows)
    scored = sum(status[key] for key in SCORED)
    attempted = len(rows) - status["missing"]
    insufficient = [r for r in rows if r["insufficient"] and r["status"] in SCORED]
    latencies = [r["latency_s"] for r in rows if "latency_s" in r]
    tokens = sum(r.get("new_tokens", 0) for r in rows)
    reasons = Counter(r.get("reason") for r in rows)
    errors_by_unit = {}
    for unit in sorted({r["unit_dimension"] for r in rows if "unit_dimension" in r}):
        values = [r["absolute_error_si"] for r in rows if r.get("unit_dimension") == unit]
        errors_by_unit[unit] = {"n": len(values), "mean_absolute_error_si": mean(values)}
    fabricated = [r["unsupported"] for r in rows if r.get("unsupported") is not None]
    failures = {
        "unit_errors": reasons["unit"],
        "critical_errors": sum(bool(row.get("critical")) for row in rows),
        "incomplete": sum(bool(row.get("incomplete")) for row in rows),
        "token_limit_reached": sum(bool(row.get("token_limit_reached")) for row in rows),
    }
    return {
        "total": len(rows), "attempted": attempted, "scored": scored,
        "correct": status["correct"], "incorrect": status["incorrect"],
        "pending_review": status["review"], "failed": status["error"], "missing": status["missing"],
        "accuracy": status["correct"] / scored if scored else None,
        "failures": failures,
        "incomplete_rate": failures["incomplete"] / attempted if attempted else None,
        "insufficient": {"correct": sum(r["status"] == "correct" for r in insufficient), "scored": len(insufficient),
                         "total": sum(r["insufficient"] for r in rows)},
        "unsupported_rate": sum(fabricated) / len(fabricated) if fabricated else None,
        "unsupported_reviewed": len(fabricated),
        "numeric_absolute_error_by_dimension": errors_by_unit,
        "median_latency_s": median(latencies) if latencies else None,
        "tokens_per_s": tokens / sum(latencies) if latencies else None,
    }


def load_reviews(path):
    if path is None:
        return {}
    results = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        review = json.loads(line)
        identifier = review["id"]
        if identifier in results or not review["reviewer"].strip() or not review["rationale"].strip():
            raise ValueError(f"Revisão duplicada, sem autor ou sem justificativa: {identifier}")
        for field in ("correct", "critical", "incomplete", "unsupported"):
            if type(review[field]) is not bool:
                raise ValueError(f"Campo de revisão inválido: {field}")
        results[identifier] = review
    return results


def summarize(output, questions, results, review_path=None):
    reviews = load_reviews(review_path)
    rows = []
    for q in questions:
        raw = results.get(q["id"], {})
        score = raw.get("score", {"status": "missing"})
        review = reviews.pop(q["id"], None)
        if review is not None:
            if score["status"] != "review":
                raise ValueError(f"Revisão inválida para questão fora da fila: {q['id']}")
            score = {k: review[k] for k in ("critical", "incomplete", "unsupported")}
            score.update(status="correct" if review["correct"] else "incorrect", reason="human_rubric", review=review)
        row = {k: q[k] for k in ("id", "domain", "difficulty", "language", "evaluator", "insufficient")}
        row.update({k: raw[k] for k in ("latency_s", "new_tokens", "token_limit_reached") if k in raw}, **score)
        rows.append(row)
    if reviews:
        raise ValueError(f"IDs de revisão fora da seleção: {sorted(reviews)}")
    meta = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    report = {"metadata": meta, "overall": metrics(rows), "rows": rows}
    for field in ("domain", "difficulty", "language", "evaluator"):
        report[f"by_{field}"] = {
            key: metrics([r for r in rows if r[field] == key]) for key in sorted({r[field] for r in rows})
        }
    samples = [json.loads(p.read_text(encoding="utf-8")) for p in output.glob("hardware-*.json")]
    report["hardware"] = {
        key: max((sample[key] for sample in samples if sample.get(key) is not None), default=None)
        for key in ("global_peak_mib", "torch_peak_allocated_bytes", "torch_peak_reserved_bytes", "peak_temp_c")
    }
    write_json(output / "report.json", report)
    fields = ["id", "domain", "difficulty", "language", "evaluator", "insufficient", "status", "reason",
              "critical", "incomplete", "unsupported", "input_tokens", "new_tokens", "latency_s",
              "token_limit_reached", "raw", "unit_dimension", "absolute_error_si", "relative_error"]
    with (output / "report.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            raw = results.get(row["id"], {})
            values = {**raw, **row}
            for field in ("raw", "reason"):
                value = values.get(field)
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    values[field] = "'" + value
            writer.writerow(values)
    title = meta["model"]["id"]
    lines = [f"# ElectroBench · {title}", "", "## Pontuação", "",
             "| Grupo | Corretas / pontuadas | Total | Pendentes | Falhas | Ausentes |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, item in [("Total", report["overall"]), *report["by_domain"].items(), *report["by_difficulty"].items()]:
        lines.append(f"| {name} | {item['correct']} / {item['scored']} | {item['total']} | "
                     f"{item['pending_review']} | {item['failed']} | {item['missing']} |")
    overall = report["overall"]
    lines.extend(["", f"- Manifesto: `{meta['benchmark_sha256']}`.",
                  f"- Revisão do modelo: `{meta['model']['revision']}`.",
                  f"- Pico de VRAM global medido (MiB): {report['hardware']['global_peak_mib']}.",
                  f"- Latência mediana (s): {overall['median_latency_s']}.",
                  f"- Respostas revisadas para afirmações sem suporte: {overall['unsupported_reviewed']}."
                  ])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def compare(left: Path, right: Path, output: Path):
    a, b = [json.loads(p.read_text(encoding="utf-8")) for p in (left, right)]
    shared_meta = ("benchmark_sha256", "split", "mode", "scorer_sha256", "protocol_sha256", "generation", "precision", "quantized")
    if any(a["metadata"][field] != b["metadata"][field] for field in shared_meta):
        raise ValueError("Os relatórios foram produzidos com protocolos ou conjuntos diferentes.")
    aa, bb = ({r["id"]: r for r in item["rows"]} for item in (a, b))
    matched = sorted(q for q in aa.keys() & bb.keys() if aa[q]["status"] in SCORED and bb[q]["status"] in SCORED)
    ids = [item["metadata"]["model"]["id"] for item in (a, b)]
    summary = {
        "models": ids, "matched_count": len(matched), "shared_total": len(aa.keys() & bb.keys()),
        "matched_ids": matched, "correct": [sum(rows[q]["status"] == "correct" for q in matched) for rows in (aa, bb)],
        "only_correct": [sum(x[q]["status"] == "correct" and y[q]["status"] == "incorrect" for q in matched)
                         for x, y in ((aa, bb), (bb, aa))],
        "by_domain": {},
    }
    for domain in sorted({aa[q]["domain"] for q in matched}):
        group = [q for q in matched if aa[q]["domain"] == domain]
        summary["by_domain"][domain] = {"matched": len(group), "correct": [
            sum(rows[q]["status"] == "correct" for q in group) for rows in (aa, bb)
        ]}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "comparison.json", summary)
    lines = ["# ElectroBench · Comparação pareada", "",
             f"Questões pontuadas nos dois modelos: {len(matched)} de {summary['shared_total']} em comum.", "",
             f"| Domínio | Questões | {ids[0]} | {ids[1]} |", "| --- | ---: | ---: | ---: |"]
    for key, group in summary["by_domain"].items():
        lines.append(f"| {key} | {group['matched']} | {group['correct'][0]} | {group['correct'][1]} |")
    lines.append(f"| Total | {len(matched)} | {summary['correct'][0]} | {summary['correct'][1]} |")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary

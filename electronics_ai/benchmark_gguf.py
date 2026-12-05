"""Exploratory, unassisted text evaluation of a local quantized GGUF."""

import argparse
import json
import re
import time
from pathlib import Path

from .benchmark_data import DEFAULT, file_sha, verified, write_json
from .benchmark_grade import grade
from .benchmark_report import summarize
from .benchmark_run import RunStore, export_raw, question_prompt
from .hardware import Monitor
from .local_llama import call, serve
from .vision_gguf import gguf_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--quantization", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        parser.error("Informe a revisão de 40 caracteres do checkpoint")
    examples, sha = verified(args.dataset)
    questions = [q for q in examples if q["split"] == "evaluation" and q["domain"] == args.domain]
    if not questions:
        parser.error("Nenhuma questão para o domínio solicitado")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    meta = {
        "benchmark_sha256": sha, "split": "evaluation", "mode": "unassisted_text",
        "model": {"id": args.model_id, "revision": args.revision, "gguf_sha256": gguf_hash(args.gguf)},
        "scorer_sha256": file_sha(Path(__file__).with_name("benchmark_grade.py")),
        "protocol_sha256": file_sha(Path(__file__)),
        "precision": args.quantization, "quantized": True,
        "generation": {"context": 512, "max_new_tokens": 64, "seed": 3407, "batch_size": 1},
        "backend": "llama-server CPU", "template_policy": "embedded; enable_thinking=false",
    }
    write_json(output / "metadata.json", meta)
    store = RunStore(output / "answers.sqlite3", meta)
    monitor = Monitor(output / "resources.jsonl")
    timestamp = time.time_ns()
    try:
        with monitor, serve(args.server, args.gguf, output / "server.log", 512, 0) as port:
            for q in questions:
                prompt = question_prompt(q)
                start = time.perf_counter()
                cap = 64 if q["evaluator"] == "rubric" else 32
                response = call(port, "/v1/chat/completions", {
                    "model": "local-export", "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0, "seed": 3407, "max_tokens": cap,
                })
                latency = time.perf_counter() - start
                choice = response["choices"][0]
                raw = choice["message"]["content"] or ""
                usage = response["usage"]
                store.put({"id": q["id"], "raw": raw, "prompt": prompt, "latency_s": latency,
                           "input_tokens": usage["prompt_tokens"], "new_tokens": usage["completion_tokens"],
                           "token_limit_reached": choice["finish_reason"] == "length", "score": grade(q, raw)})
    finally:
        results = store.rows()
        export_raw(output, results)
        store.close()
        write_json(output / f"hardware-{timestamp}.json", {
            "global_peak_mib": monitor.peak_used_mib.get(0), "peak_temp_c": monitor.peak_temp_c.get(0),
        })
    result = summarize(output, questions, results)
    print(json.dumps(result["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

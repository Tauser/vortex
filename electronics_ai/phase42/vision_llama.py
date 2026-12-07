"""ElectroBench-Vision v1 on Qwen4 through llama-server with the matching mmproj."""

import json
import time

from ..benchmark_data import file_sha, write_json
from ..hardware import Monitor
from ..vision_data import DEFAULT, load_samples, visual_grade
from ..vision_gguf import visual_payload
from .llama_backend import call
from .protocol import case_seed


def run_vision(backend, settings, output, identity, log):
    if not backend.vision:
        raise RuntimeError("Start the server with the mmproj for vision")
    output.mkdir(parents=True, exist_ok=True)
    samples = load_samples(DEFAULT)
    answer_budget = 64
    rows = []
    monitor = Monitor(output / f"resources-{time.time_ns()}.jsonl")
    with monitor:
        for sample in samples:
            payload = visual_payload(sample, DEFAULT, answer_budget)
            sampling = settings["sampling"]
            payload.update(temperature=sampling.get("temperature", 0.0), top_p=sampling.get("top_p", 1.0),
                           top_k=sampling.get("top_k", 1) if sampling.get("temperature", 0) else 1,
                           min_p=sampling.get("min_p", 0.0), presence_penalty=sampling.get("presence_penalty", 0.0),
                           seed=case_seed(3407, sample.id), reasoning_format="deepseek",
                           chat_template_kwargs=({"enable_thinking": True, "reasoning_effort": "high"} if settings["thinking"]
                                                 else {"enable_thinking": False}),
                           max_tokens=answer_budget + settings["thinking_budget"])
            started = time.perf_counter()
            reply = call(backend.port, "/v1/chat/completions", payload)
            message = reply["choices"][0]["message"]
            raw = message.get("content") or ""
            score = visual_grade(sample, raw)
            usage, timings = reply.get("usage", {}), reply.get("timings", {})
            rows.append({"id": sample.id, "category": sample.category, "raw": raw,
                         "reasoning_chars": len(message.get("reasoning_content") or ""), "score": score,
                         "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
                         "finish_reason": reply["choices"][0].get("finish_reason"),
                         "ttft_s": timings.get("prompt_ms", 0) / 1000, "latency_s": time.perf_counter() - started})
            log(f"vision {sample.id} {score['status']} {raw.strip()[:40]!r}")
    baseline = json.loads(open("runs/phase4-forge-v21/E0/vision/report.json", encoding="utf-8").read())
    before = {row["id"]: row["score"]["status"] for row in baseline["rows"]}
    report = {"suite": "vision", **identity, "settings": settings, "answer_budget": answer_budget,
              "dataset_sha256": file_sha(DEFAULT / "manifest.json"),
              "projector_sha256_head": file_sha(backend.mmproj_path)[:16] if backend.mmproj_path else None,
              "correct": sum(r["score"]["status"] == "correct" for r in rows), "total": len(rows),
              "lost_vs_E0": [r["id"] for r in rows if before.get(r["id"]) == "correct" and r["score"]["status"] != "correct"],
              "gained_vs_E0": [r["id"] for r in rows if before.get(r["id"]) != "correct" and r["score"]["status"] == "correct"],
              "rows": rows, "resources": {"global_peak_mib": monitor.peak_used_mib.get(0),
                                          "peak_temp_c": monitor.peak_temp_c.get(0)}}
    write_json(output / "report.json", report)
    log(f"vision {report['correct']}/{report['total']} lost={report['lost_vs_E0']}")
    return report

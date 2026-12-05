"""Acceptance test for future GGUF export, using local llama-server and its projector."""

import argparse
import base64
import json
import time
from pathlib import Path

from .benchmark_data import file_sha, write_json
from .hardware import Monitor
from .local_llama import call, serve
from .vision_data import DEFAULT, load_samples, visual_grade, visual_prompt


def gguf_hash(path):
    with path.open("rb") as file:
        if file.read(4) != b"GGUF":
            raise ValueError(f"Not a GGUF artifact: {path}")
    return file_sha(path)


def visual_payload(sample, dataset, max_tokens):
    content = []
    for media in sample.media:
        source = (dataset / "images" / media.path).read_bytes()
        data = base64.b64encode(source).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:{media.mime_type};base64,{data}"}})
    content.append({"type": "text", "text": visual_prompt(sample)})
    return {"model": "local-export", "messages": [{"role": "user", "content": content}],
            "temperature": 0, "seed": 3407, "max_tokens": max_tokens}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model-gguf", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("native_baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.model_gguf.resolve() == args.mmproj.resolve():
        parser.error("The language model and projector must be separate artifacts")
    hashes = {"model_sha256": gguf_hash(args.model_gguf), "projector_sha256": gguf_hash(args.mmproj)}
    samples = load_samples(args.dataset)
    baseline = json.loads(args.native_baseline.read_text(encoding="utf-8"))
    if (
        baseline["status"] != "passed"
        or baseline["dataset_sha256"] != file_sha(args.dataset / "manifest.json")
        or baseline["grader_sha256"] != file_sha(Path(__file__).with_name("vision_data.py"))
    ):
        parser.error("Native visual baseline is incomplete or uses a different fixture manifest")
    before = {row["id"]: row for row in baseline["rows"]}
    if before.keys() != {sample.id for sample in samples} or not baseline["correct"]:
        parser.error("Native baseline must cover all cases and contain correct results")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    monitor = Monitor(args.output / "resources.jsonl")
    with monitor, serve(args.server, args.model_gguf, args.output / "server.log",
                        2048, args.gpu_layers, args.mmproj) as port:
        for sample in samples:
            start = time.perf_counter()
            reply = call(port, "/v1/chat/completions", visual_payload(
                sample, args.dataset, baseline["generation"]["max_new_tokens"]
            ))
            raw = reply["choices"][0]["message"]["content"] or ""
            score = visual_grade(sample, raw)
            rows.append({"id": sample.id, "raw": raw, "score": score, "latency_s": time.perf_counter() - start})
    lost = [r["id"] for r in rows if before[r["id"]]["score"]["status"] == "correct"
            and r["score"]["status"] != "correct"]
    report = {**hashes, "native_baseline_sha256": file_sha(args.native_baseline),
              "dataset_sha256": baseline["dataset_sha256"], "backend": "llama-server", "rows": rows,
              "passed": not lost, "lost_case_ids": lost, "global_peak_mib": monitor.peak_used_mib.get(0)}
    write_json(args.output / "report.json", report)
    print(json.dumps({"passed": not lost, "lost_case_ids": lost}, indent=2))
    return int(bool(lost))


if __name__ == "__main__":
    raise SystemExit(main())

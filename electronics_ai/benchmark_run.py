"""Local generation, crash-safe resume and scoring for ElectroBench."""

import fcntl
import hashlib
import json
import os
import sqlite3
import time
from importlib.metadata import version
from pathlib import Path

from .benchmark_data import file_sha, write_json
from .benchmark_grade import grade
from .hardware import Monitor


class RunStore:
    def __init__(self, path, metadata):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK(id=1), metadata TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS answers (id TEXT PRIMARY KEY, result TEXT NOT NULL)")
        saved = self.db.execute("SELECT metadata FROM run WHERE id=1").fetchone()
        canonical = json.dumps(metadata, sort_keys=True, ensure_ascii=False)
        if saved and saved[0] != canonical:
            self.db.close()
            raise ValueError("Identidade diferente da execução existente. Use outra pasta.")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO run VALUES (1, ?)", (canonical,))

    def close(self):
        self.db.close()

    def rows(self):
        return {
            identifier: json.loads(payload)
            for identifier, payload in self.db.execute("SELECT id,result FROM answers ORDER BY id")
        }

    def put(self, output):
        with self.db:
            self.db.execute("INSERT INTO answers VALUES (?, ?)", (
                output["id"], json.dumps(output, ensure_ascii=False, allow_nan=False),
            ))


def question_prompt(q):
    if q["language"] == "pt":
        instructions = {
            "choice": "Responda apenas com a letra da alternativa.",
            "numeric": "Responda apenas com o número e a unidade solicitada, se houver.",
            "rubric": "Responda em até duas frases.",
        }
        tail = instructions.get(q["evaluator"], "Dê apenas a resposta solicitada.")
    else:
        instructions = {
            "choice": "Answer with the option letter only.",
            "numeric": "Answer with the number and requested unit, if any, only.",
            "rubric": "Answer in no more than two sentences.",
        }
        tail = instructions.get(q["evaluator"], "Output only the requested answer.")
    return f"{q['prompt']}\n{q['constraints']} {tail}"


def run(args, questions, manifest_sha, model, generation):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta_path = output / "metadata.json"
        meta = {
            "benchmark_sha256": manifest_sha,
            "scorer_sha256": file_sha(Path(__file__).with_name("benchmark_grade.py")),
            "protocol_sha256": file_sha(Path(__file__)),
            "model": model, "generation": generation, "split": args.split,
            "precision": "bf16", "quantized": False, "mode": "unassisted_text",
            "template_policy": "checkpoint_chat_template; enable_thinking=false",
            "packages": {package: version(package) for package in ("torch", "transformers", "unsloth", "sympy")},
        }
        if adapter := getattr(args, "adapter", None):
            meta["adapter_sha256"] = adapter_digest(adapter, model)
        store = RunStore(output / "answers.sqlite3", meta)
        try:
            write_json(meta_path, meta)
            existing = store.rows()
            pending = [q for q in questions if q["id"] not in existing]
            if pending:
                try:
                    generate(output, pending, model, generation, store, adapter)
                finally:
                    export_raw(output, store.rows())
            else:
                export_raw(output, existing)
            return store.rows()
        finally:
            store.close()


def export_raw(output, results):
    partial = output / "answers.jsonl.tmp"
    with partial.open("w", encoding="utf-8") as file:
        for result in results.values():
            file.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    partial.replace(output / "answers.jsonl")


def adapter_digest(adapter, checkpoint):
    evidence = json.loads((adapter.parent / "result.json").read_text(encoding="utf-8"))
    digest = file_sha(adapter / "adapter_model.safetensors")
    if (evidence["model"] != {**checkpoint, "text_only": True} or evidence["adapter_sha256"] != digest):
        raise ValueError("Adapter checkpoint provenance does not match")
    return {"weights": digest, "configuration": file_sha(adapter / "adapter_config.json")}


def attach_adapter(model, adapter, checkpoint):
    from peft import PeftModel

    adapter_digest(adapter, checkpoint)
    restored = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    return restored.eval()


def generate(output, questions, checkpoint, settings, store, adapter=None):
    from unsloth import FastLanguageModel
    import torch
    from transformers import set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Avaliação requer CUDA BF16.")
    set_seed(settings["seed"])
    torch.cuda.reset_peak_memory_stats()
    timestamp = time.time_ns()
    monitor = Monitor(output / f"resources-{timestamp}.jsonl")
    try:
        with monitor:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=checkpoint["id"], revision=checkpoint["revision"], max_seq_length=settings["context"],
                dtype=torch.bfloat16, load_in_4bit=False, load_in_16bit=True, text_only=True,
                use_exact_model_name=True, device_map={"": 0}, local_files_only=True, trust_remote_code=False,
            )
            if model.dtype != torch.bfloat16 or not all(p.is_cuda for p in model.parameters()):
                raise RuntimeError("Modelo não foi carregado na GPU em BF16.")
            tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
            template = json.dumps(tokenizer.chat_template, ensure_ascii=False, sort_keys=True)
            write_json(output / "template.json", {
                "sha256": hashlib.sha256(template.encode()).hexdigest(), "template": tokenizer.chat_template,
            })
            stop_ids = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")} - {None})
            if adapter is not None:
                model = attach_adapter(model, adapter, checkpoint)
            FastLanguageModel.for_inference(model)
            for index, q in enumerate(questions, 1):
                prompt = question_prompt(q)
                message = [{"role": "user", "content": prompt}]
                encoded = tokenizer.apply_chat_template(
                    message, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
                )
                requested = (settings["max_new_tokens"] if q["evaluator"] == "rubric"
                             else min(settings["max_new_tokens"], settings.get("objective_max_new_tokens", 32)))
                envelope = {"id": q["id"], "prompt": prompt, "input_tokens": len(encoded), "raw": "", "new_tokens": 0}
                if len(encoded) + requested > settings["context"]:
                    envelope["score"] = {"status": "error", "reason": "context_limit", "incomplete": None}
                    store.put(envelope)
                    continue
                ids = torch.tensor([encoded], device="cuda")
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=ids, attention_mask=torch.ones_like(ids),
                        max_new_tokens=requested, do_sample=False, eos_token_id=stop_ids,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                torch.cuda.synchronize()
                latency = time.perf_counter() - start
                tokens = generated[0, ids.shape[1]:].tolist()
                raw = tokenizer.decode(tokens, skip_special_tokens=True)
                score = grade(q, raw)
                incomplete = len(tokens) == requested and (not tokens or tokens[-1] not in stop_ids)
                envelope.update(raw=raw, new_tokens=len(tokens), latency_s=latency,
                                tokens_per_s=len(tokens)/latency, token_limit_reached=incomplete, score=score)
                if settings.get("record_termination"):
                    envelope.update(
                        completion_token_ids=tokens, stop_token_ids=stop_ids,
                        finish_reason="eos" if tokens and tokens[-1] in stop_ids else "length" if incomplete else "other",
                        generation_budget=requested,
                    )
                store.put(envelope)
                if index == len(questions) or index % 10 == 0:
                    print(f"{checkpoint['id']} {index}/{len(questions)}", flush=True)
    finally:
        write_json(output / f"hardware-{timestamp}.json", {
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "global_peak_mib": monitor.peak_used_mib.get(0),
            "peak_temp_c": monitor.peak_temp_c.get(0), "min_ram_available_bytes": monitor.min_ram_available,
        })

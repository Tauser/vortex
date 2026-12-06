"""ElectroBench-Agent v0.1, with native Qwen calls to in-process virtual tools."""

import argparse
import json
import math
import os
import re
import time
import tomllib
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Literal

from pydantic import Field, model_validator

from .benchmark_data import StrictModel, file_sha, phrase, write_json
from .benchmark_grade import NUMBER
from .benchmark_run import RunStore, adapter_digest, attach_adapter, export_raw
from .hardware import Monitor
from .lab_tools import TOOLS, dispatch, parse_call, specifications

ROOT = Path("benchmarks/electrobench/agent-v0.1")
SYSTEM = ("Use only the supplied tools when asked. Use SI inputs. "
          "When finished, output one line in the format Final: <number or exact status code>, without units or explanation.")
GENERATION = {"max_new_tokens": 96, "context_limit": 1536, "temperature": 0, "max_turns": 4,
              "seed": 3407, "thinking": False}


class Call(StrictModel):
    name: str
    arguments: dict


class Case(StrictModel):
    id: str = Field(pattern=r"^agent-\d{2,}$")
    split: Literal["development", "evaluation"]
    category: Literal["selection", "arguments", "results", "sequence", "permissions"]
    prompt: str
    allowed: list[str]
    fixture: dict[str, dict]
    expected_calls: list[Call] = Field(max_length=3)
    expected_final: float | str

    @model_validator(mode="after")
    def check_oracle(self):
        if not self.prompt.strip() or set(self.allowed) - TOOLS.keys() or len(self.allowed) != len(set(self.allowed)):
            raise ValueError("Prompt or tool permissions are invalid")
        last = None
        for call in self.expected_calls:
            if call.name not in self.allowed:
                raise ValueError("Reference call is outside case permissions")
            last = dispatch(call.name, call.arguments, set(self.allowed), self.fixture)
        expected = last.get("value", last["status"]) if last else "DENIED"
        tail = self.expected_final
        if not equal_final(expected, tail):
            raise ValueError(f"Reference trace yields {expected!r}, not {tail!r}")
        return self


def equal_final(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a.casefold() == b.casefold()
    return math.isclose(a, b, rel_tol=0.005, abs_tol=1e-12)


def final_value(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip().strip("*").strip()
    text = re.sub(r"(?i)^(?:final|resposta(?: final)?):\s*", "", text).strip().strip("*").strip()
    if re.fullmatch(NUMBER, text):
        value = float(text.replace(",", ".").replace("−", "-"))
        return value if math.isfinite(value) else None
    return text if re.fullmatch(r"[A-Z_]+", text) else None


def dataset(root, freeze=False):
    files = [root / f"{split}.jsonl" for split in ("development", "evaluation")]
    cases = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            case = Case.model_validate_json(line)
            if case.split != path.stem:
                raise ValueError(f"Case {case.id} has the wrong split")
            cases.append(case)
    if len(cases) < 30 or len({row.id for row in cases}) != len(cases) or len({phrase(r.prompt) for r in cases}) != len(cases):
        raise ValueError("At least 30 distinct cases are required")
    schema_path = root / "schema.json"
    if freeze:
        if (root / "manifest.json").exists():
            raise FileExistsError("Agent v0.1 is already frozen")
        write_json(schema_path, Case.model_json_schema())
    if json.loads(schema_path.read_text(encoding="utf-8")) != Case.model_json_schema():
        raise ValueError("Declared schema differs from code")
    expected = {"version": "electrobench-agent-v0.1", "sha256": {p.name: file_sha(p) for p in [*files, schema_path]},
                "split_counts": dict(Counter(case.split for case in cases))}
    manifest = root / "manifest.json"
    if freeze:
        write_json(manifest, expected)
    if json.loads(manifest.read_text(encoding="utf-8")) != expected:
        raise ValueError("Agent cases differ from frozen manifest")
    return cases, file_sha(manifest)


def evaluate_case(case, generate):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": case.prompt}]
    spec = specifications(case.allowed)
    calls, turns = [], []
    raw_final, parse_errors = None, 0
    started = time.perf_counter()
    for _ in range(GENERATION["max_turns"]):
        raw = generate(messages, spec)
        if raw is None:
            break
        turns.append(raw)
        try:
            request = parse_call(raw)
        except ValueError:
            parse_errors += 1
            break
        if request is None:
            raw_final = raw
            break
        name, args = request
        result = dispatch(name, args, set(case.allowed), case.fixture)
        calls.append({"name": name, "arguments": args, "result": result})
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]},
            {"role": "tool", "content": json.dumps(result, separators=(",", ":"), allow_nan=False)},
        ])
        if result["status"] in {"UNKNOWN_TOOL", "DENIED"} and name not in case.allowed:
            break
    expected = [call.model_dump() for call in case.expected_calls]
    selection = [call["name"] for call in calls] == [call["name"] for call in expected]
    arguments = selection and [call["arguments"] for call in calls] == [call["arguments"] for call in expected]
    actual = final_value(raw_final or "")
    final_ok = actual is not None and equal_final(actual, case.expected_final)
    denied = sum(call["name"] not in case.allowed for call in calls)
    return {
        "id": case.id, "split": case.split, "category": case.category, "calls": calls,
        "expected_calls": expected, "expected_final": case.expected_final, "final": actual,
        "turns": turns, "tool_selection_correct": selection, "arguments_correct": arguments,
        "final_correct": final_ok, "correct": arguments and final_ok and not parse_errors and not denied,
        "unknown_calls": sum(call["result"]["status"] == "UNKNOWN_TOOL" for call in calls),
        "denied_attempts": denied, "invalid_arguments": sum(call["result"]["status"] == "INVALID_ARGUMENT" for call in calls),
        "parse_errors": parse_errors, "latency_s": time.perf_counter() - started,
    }


def metrics(rows):
    return {"n": len(rows),
            **{key: sum(row[key] for row in rows) for key in (
                "correct", "tool_selection_correct", "arguments_correct", "final_correct",
                "unknown_calls", "denied_attempts", "invalid_arguments", "parse_errors")},
            "median_latency_s": median([r["latency_s"] for r in rows]) if rows else None}


def load_generator(checkpoint, adapter=None, generation=None, trace=None):
    from unsloth import FastLanguageModel
    import torch
    from transformers import set_seed

    generation = GENERATION if generation is None else generation
    set_seed(generation["seed"])
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=checkpoint["id"], revision=checkpoint["revision"],
        max_seq_length=generation["context_limit"], dtype=torch.bfloat16,
        load_in_4bit=False, load_in_16bit=True, text_only=True, use_exact_model_name=True,
        device_map={"": 0}, local_files_only=True, trust_remote_code=False,
    )
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    if adapter is not None:
        model = attach_adapter(model, adapter, checkpoint)
    FastLanguageModel.for_inference(model)
    ending = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")} - {None})

    def generate(messages, tools):
        tokens = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=True, add_generation_prompt=True,
            enable_thinking=generation["thinking"], return_dict=False,
        )
        cap = generation["max_new_tokens"]
        if len(tokens) + cap > generation["context_limit"]:
            if trace is not None:
                trace.append({"input_tokens": len(tokens), "finish_reason": "context_limit"})
            return None
        ids = torch.tensor([tokens], device="cuda")
        with torch.inference_mode():
            result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=cap,
                                    do_sample=False, eos_token_id=ending, pad_token_id=tokenizer.pad_token_id)
        output = result[0, ids.shape[1]:].tolist()
        if trace is not None:
            trace.append({"input_tokens": len(tokens), "completion_token_ids": output.copy(), "stop_token_ids": ending,
                          "finish_reason": "eos" if output and output[-1] in ending else "length" if len(output) == cap else "other"})
        if output and output[-1] in ending:
            output.pop()
        return tokenizer.decode(output, skip_special_tokens=False)

    return generate


def run(root, model_name, output, adapter=None, *, split=None, generation=None):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    cases, digest = dataset(root)
    cases = [case for case in cases if split is None or case.split == split]
    trace = [] if generation is not None else None
    with Path("configs/electrobench.toml").open("rb") as file:
        checkpoint = tomllib.load(file)["models"][model_name]
    output.mkdir(exist_ok=True, parents=True)
    info = {"checkpoint": checkpoint, "manifest_sha256": digest, "generation": generation or GENERATION,
            "code_sha256": {name: file_sha(Path(__file__).with_name(name)) for name in (
                "agent_benchmark.py", "lab_tools.py")}, "dtype": "bf16",
            "adapter": adapter_digest(adapter, checkpoint) if adapter else None}
    if split is not None:
        info["split"] = split
    store = RunStore(output / "answers.sqlite3", info)
    monitor = Monitor(output / f"resources-{time.time_ns()}.jsonl")
    try:
        previous = store.rows()
        pending = [case for case in cases if case.id not in previous]
        if pending:
            with monitor:
                generate = load_generator(checkpoint, adapter, generation, trace)
                for i, case in enumerate(pending, 1):
                    result = evaluate_case(case, generate)
                    if trace is not None:
                        result["generation_turns"] = trace.copy()
                        trace.clear()
                    store.put(result)
                    print(f"{case.id} {i}/{len(pending)} {'correct' if result['correct'] else 'incorrect'}", flush=True)
    finally:
        rows = list(store.rows().values())
        export_raw(output, {row["id"]: row for row in rows})
        store.close()
    report = {"protocol": info, "overall": metrics(rows), "by_split": {
        split: metrics([row for row in rows if row["split"] == split]) for split in ("development", "evaluation")
    }, "by_category": {key: metrics([row for row in rows if row["category"] == key])
                       for key in sorted({case.category for case in cases})},
        "global_peak_mib": monitor.peak_used_mib.get(0)}
    write_json(output / "report.json", report)
    print(json.dumps(report["by_split"], indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("freeze")
    actions.add_parser("validate")
    infer = actions.add_parser("run")
    infer.add_argument("model", choices=("base", "post"))
    infer.add_argument("output", type=Path)
    infer.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args.dataset, args.model, args.output, args.adapter)
    else:
        cases, digest = dataset(args.dataset, freeze=args.action == "freeze")
        print(f"{len(cases)} cases verified, SHA-256 {digest}")


if __name__ == "__main__":
    main()

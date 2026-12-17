"""One-epoch BF16 LoRA training with an atomic optimizer-step cursor."""

import json
import math
import os
import random
import signal
import time
from importlib.metadata import version
from pathlib import Path
from statistics import median

from .benchmark_data import file_sha, write_json
from .factory import industrial_probe as probe
from .factory.quality import canonical_hash
from .hardware import Monitor


def atomic_json(path, payload):
    staging = path.with_suffix(path.suffix + ".tmp")
    write_json(staging, payload)
    staging.replace(path)


def step_groups(rows, accumulation):
    return [rows[i:i + accumulation] for i in range(0, len(rows), accumulation)]


def rng_state(torch, np):
    name, keys, index, gaussian, cached = np.random.get_state()
    return {
        "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
        "python": random.getstate(), "numpy": (name, keys.tolist(), index, gaussian, cached),
    }


def restore_rng(torch, np, state):
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    random.setstate(state["python"])
    name, keys, index, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), index, gaussian, cached))


def snapshot(torch, path, state):
    staging = path.with_suffix(".tmp")
    with staging.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    staging.replace(path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def equal_state(torch, left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_state(torch, left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(equal_state(torch, a, b) for a, b in zip(left, right, strict=True))
    return left == right


def validation_loss(torch, model, rows):
    model.eval()
    weighted = tokens = 0
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _, ids, labels in rows:
                count = sum(label != -100 for label in labels[1:])
                result = model(input_ids=torch.tensor([ids], device="cuda"),
                               labels=torch.tensor([labels], device="cuda"), use_cache=False).loss.item()
                if not math.isfinite(result):
                    raise RuntimeError("Loss de desenvolvimento inválida.")
                weighted += count * result
                tokens += count
    finally:
        model.train()
    return {"loss": weighted / tokens, "examples": len(rows), "supervised_tokens": tokens}


def load_inputs(prepared, config, smoke):
    audit_path = prepared / "audit.json"
    audit = json.loads(audit_path.read_text())
    cfg = config["training"]
    if (audit["verification"]["manifest_sha256"] != config["dataset"]["manifest_sha256"]
            or any(audit["tokenizer"][k] != v for k, v in config["model"].items())):
        raise ValueError("Prepared data does not match configured release or tokenizer")
    for name, digest in audit["prepared_sha256"].items():
        if file_sha(prepared / name) != digest:
            raise ValueError(f"Prepared file changed: {name}")
    train = probe.rows_from(prepared / "E1.tokens.jsonl", cfg["context"])
    validation = probe.rows_from(prepared / "development.tokens.jsonl", cfg["context"])
    if (len(train) != config["experiments"]["E1"] or len(validation) != config["dataset"]["validation_sample"]
            or {r[0] for r in train} & {r[0] for r in validation}):
        raise ValueError("Training and development splits are inconsistent")
    shuffled = probe.schedule(train, cfg["seed"], len(train))
    if smoke:
        # Include the longest E1 sequence in each probe step, without repeats.
        longest = sorted(train, key=lambda row: (-len(row[1]), row[0]))[:3]
        remainder = iter(row for row in shuffled if row[0] not in {item[0] for item in longest})
        shuffled = [item for row in longest for item in [row, *(next(remainder) for _ in range(cfg["accumulation"] - 1))]]
    return shuffled, validation, audit


def run(prepared, output, config, smoke=False, stop_after=None):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["UNSLOTH_GC_KEEP_LAYERS"] = "0"
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
    import unsloth  # Initialize patches before PEFT and Transformers.
    import numpy as np
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import get_cosine_schedule_with_warmup, set_seed

    cfg, checkpoint = config["training"], config["model"]
    if not (1 <= cfg["accumulation"] <= 8 and 0 < cfg["context"] <= 1024
            and cfg["checkpoint_every"] >= 1 and cfg["evaluate_every"] >= 1
            and cfg["early_stopping_patience"] >= 0 and 0 <= cfg["warmup_fraction"] < 1):
        raise ValueError("Invalid BF16 training configuration")
    ordered, validation, audit = load_inputs(prepared, config, smoke)
    groups = step_groups(ordered, cfg["accumulation"])
    budget = len(groups)
    limit = budget if stop_after is None else stop_after
    if not 1 <= limit <= budget:
        raise ValueError("Invalid optimizer step limit")
    identity = {"config": config, "prepared_sha256": audit["prepared_sha256"], "experiment": "probe" if smoke else "E1",
                "train_order_sha256": canonical_hash([row[0] for row in ordered]),
                "cuda_deterministic": True, "unsloth_dynamic_checkpoint_skip": False, "unsloth_compile": False,
                "code_sha256": {p.name: file_sha(p) for p in (Path(__file__), Path(probe.__file__))},
                "packages": {p: version(p) for p in ("torch", "transformers", "unsloth", "peft", "bitsandbytes", "numpy")}}
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "state.pt"
    attempt = time.time_ns()
    monitor = Monitor(output / f"resources-{attempt}.jsonl")
    history, evaluations = [], []
    report = {"status": "failed", "identity": identity, "planned_steps": budget, "resumed_from": 0}
    interrupted = False

    def request_stop(*_):
        nonlocal interrupted
        interrupted = True

    previous_signal = signal.signal(signal.SIGTERM, request_stop)
    try:
        with monitor:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("CUDA BF16 nativo indisponível.")
            torch.cuda.reset_peak_memory_stats()
            torch.use_deterministic_algorithms(True)
            set_seed(cfg["seed"])
            model, trainable, optimizer = probe.load_training(cfg, checkpoint)
            if cfg.get("init_adapter") and not state_path.exists():
                # Continued training (Phase 4.3 T1): start from a previous adapter's weights.
                from safetensors.torch import load_file

                initial = load_file(cfg["init_adapter"])
                result = set_peft_model_state_dict(model, initial)
                if getattr(result, "unexpected_keys", None):
                    raise RuntimeError("Initial adapter keys do not match the model")
                loaded = {name: p.detach().cpu() for name, p in get_peft_model_state_dict(model).items()}
                if len(loaded) != len(initial):
                    raise RuntimeError("Initial adapter was not restored completely")
            warmup = min(budget - 1, round(budget * cfg["warmup_fraction"]))
            scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, budget)
            stale, best, stopped = 0, None, False
            if state_path.exists():
                state = torch.load(state_path, map_location="cpu", weights_only=True)
                if state["identity"] != identity or state["step"] != len(state["history"]) or state["step"] > limit:
                    raise ValueError("Incompatible checkpoint identity or step cursor")
                set_peft_model_state_dict(model, state["adapter"])
                actual = {name: p.detach().cpu() for name, p in get_peft_model_state_dict(model).items()}
                if not equal_state(torch, state["adapter"], actual):
                    raise RuntimeError("Checkpoint adapter was not restored exactly")
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                if scheduler.last_epoch != state["step"]:
                    raise RuntimeError("Checkpoint scheduler is out of sync")
                restore_rng(torch, np, state["rng"])
                history, evaluations = state["history"], state["evaluations"]
                stale, best, stopped = state["stale"], state["best"], state["stopped"]
                report["resumed_from"] = state["step"]
                del state, actual

            if not smoke and not evaluations:
                evaluations.append({"step": 0, **validation_loss(torch, model, validation)})
            while not stopped and not interrupted and len(history) < limit:
                step = len(history) + 1
                lr = optimizer.param_groups[0]["lr"]
                start = time.perf_counter()
                row = {"step": step, "learning_rate": lr,
                       **probe.optimize(torch, model, trainable, optimizer, groups[step - 1]),
                       "seconds": time.perf_counter() - start}
                scheduler.step()
                history.append(row)
                if not smoke and (step % cfg["evaluate_every"] == 0 or step == budget):
                    score = {"step": step, **validation_loss(torch, model, validation)}
                    evaluations.append(score)
                    if best is None or score["loss"] < best:
                        stale, best = 0, score["loss"]
                    else:
                        stale += 1
                    patience = cfg["early_stopping_patience"]
                    stopped = bool(patience and stale >= patience)
                    print(json.dumps({"development": score}), flush=True)
                if step % cfg["checkpoint_every"] == 0 or step == limit or stopped or interrupted:
                    adapter = {key: val.detach().cpu() for key, val in get_peft_model_state_dict(model).items()}
                    snapshot(torch, state_path, {"identity": identity, "step": step, "adapter": adapter,
                        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "rng": rng_state(torch, np), "history": history, "evaluations": evaluations,
                        "stale": stale, "best": best, "stopped": stopped})
                    atomic_json(output / "progress.json", {"step": step, "planned_steps": budget, "loss": row["loss"]})
                print(json.dumps(row), flush=True)
            if len(history) == budget or stopped:
                if not smoke:
                    folder = output / "adapter"
                    if not folder.exists():
                        staging = output / f"adapter-{attempt}.tmp"
                        model.save_pretrained(staging, safe_serialization=True, save_embedding_layers=False)
                        staging.rename(folder)
                    atomic_json(output / "result.json", {
                        "model": {**checkpoint, "text_only": True}, "experimental": True,
                        "adapter_sha256": file_sha(folder / "adapter_model.safetensors"),
                        "optimized_steps": len(history), "early_stopped": stopped,
                    })
                report["status"] = "completed"
            else:
                report["status"] = "checkpointed"
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_signal)
        window = history
        seconds = sum(row["seconds"] for row in window)
        report.update(steps=history, development=evaluations, resources={
            "global_peak_mib": monitor.peak_used_mib.get(0), "peak_temperature_c": monitor.peak_temp_c.get(0),
            "min_ram_available_bytes": monitor.min_ram_available,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }, measured={
            "steps": len(window), "tokens": sum(row["tokens"] for row in window),
            "supervised_tokens": sum(row["supervised_tokens"] for row in window), "training_seconds": seconds,
            "median_step_seconds": median(row["seconds"] for row in window) if window else None,
            "tokens_per_second": sum(row["tokens"] for row in window) / seconds if seconds else None,
            "supervised_tokens_per_second": sum(row["supervised_tokens"] for row in window) / seconds if seconds else None,
        })
        atomic_json(output / f"report-{attempt}.json", report)
    return report

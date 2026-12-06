"""Disposable BF16 LoRA engineering probe with resumable optimizer state."""

import argparse
import json
import math
import os
import random
import time
import tomllib
from pathlib import Path
from statistics import mean, median

from ..benchmark_data import file_sha, write_json
from ..hardware import Monitor
from .quality import canonical_hash

PILOT = Path("datasets/factory/v1/release/train.tokens.jsonl")


def rows_from(path, context):
    choices = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            ids, labels = row["input_ids"], row["labels"]
            if not 2 <= len(ids) == len(labels) <= context or not any(label != -100 for label in labels[1:]):
                raise ValueError(f"Invalid training tokens: {row['id']}")
            if any(label not in (-100, token) for label, token in zip(labels, ids, strict=True)):
                raise ValueError(f"Invalid mask: {row['id']}")
            choices.append((row["id"], ids, labels))
    if not choices or len({row[0] for row in choices}) != len(choices):
        raise ValueError("The training split is empty or contains duplicate IDs")
    return choices


def schedule(rows, seed, count):
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    return [rows[order[i % len(order)]] for i in range(count)]


def configure():
    with Path("configs/industrial-probe.toml").open("rb") as stream:
        cfg = tomllib.load(stream)["probe"]
    with Path("configs/electrobench.toml").open("rb") as stream:
        checkpoint = tomllib.load(stream)["models"]["post"]
    if not 3 <= cfg["steps"] <= 100 or not 0 < cfg["accumulation"] <= 8:
        raise ValueError("Unsupported disposable probe size")
    return cfg, checkpoint


def stats(steps, target, cfg):
    selected = steps[3:] or steps
    seconds = sum(row["seconds"] for row in selected)
    return {
        "completed_steps": len(steps), "training_seconds": sum(row["seconds"] for row in steps),
        "median_step_seconds": median(row["seconds"] for row in selected) if selected else None,
        "tokens_per_second": sum(row["tokens"] for row in selected) / seconds if seconds else None,
        "supervised_tokens_per_second": sum(row["supervised_tokens"] for row in selected) / seconds if seconds else None,
        "median_checkpoint_seconds": median([row["checkpoint_s"] for row in steps if "checkpoint_s" in row])
        if any("checkpoint_s" in row for row in steps) else None,
        "window": len(selected), "selected_mean_tokens": mean(len(row[1]) for row in target),
        "selected_max_tokens": max(len(row[1]) for row in target),
        "projections_seconds_per_epoch": {
            str(n): n * mean(len(row[1]) for row in target) * seconds / sum(row["tokens"] for row in selected)
            for n in (1000, 10000, 50000, 100000, 250000, 500000)
        } if seconds else {},
    }


def run(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import fcntl

    cfg, checkpoint = configure()
    limit = cfg["steps"] if args.resume else 3
    if args.stop_after:
        limit = min(limit, args.stop_after)
    if limit < 1:
        raise ValueError("Positive stop point required")
    rows = rows_from(args.train, cfg["context"])
    ordered = schedule(rows, cfg["seed"], cfg["steps"] * cfg["accumulation"])
    identity = {"model": checkpoint, "configuration": cfg, "dataset_sha256": file_sha(args.train),
                "source_manifest_sha256": file_sha(args.train.parent / "manifest.json"),
                "schedule_sha256": canonical_hash([row[0] for row in ordered]), "experimental": True}
    args.output.mkdir(exist_ok=args.resume, parents=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, identity, cfg, checkpoint, ordered, limit)


def load_training(cfg, checkpoint):
    from unsloth import FastLanguageModel
    import torch
    from bitsandbytes.optim import AdamW8bit

    model, _ = FastLanguageModel.from_pretrained(
        model_name=checkpoint["id"], revision=checkpoint["revision"], max_seq_length=cfg["context"],
        dtype=torch.bfloat16, load_in_4bit=False, load_in_16bit=True, full_finetuning=False,
        use_exact_model_name=True, text_only=True, device_map={"": 0}, local_files_only=True,
        trust_remote_code=False,
    )
    if model.dtype != torch.bfloat16 or not all(p.is_cuda for p in model.parameters()):
        raise RuntimeError("O checkpoint não está em BF16 CUDA.")
    model = FastLanguageModel.get_peft_model(
        model, r=cfg["rank"], lora_alpha=cfg["alpha"], target_modules=cfg["target_modules"],
        lora_dropout=0, bias="none", random_state=cfg["seed"], max_seq_length=cfg["context"],
        use_gradient_checkpointing="unsloth",
    )
    FastLanguageModel.for_training(model)
    model.config.use_cache = False
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in name or any(part in name.split(".") for part in (
        "visual", "vision_tower", "vision_model", "vision_encoder", "mm_projector", "multi_modal_projector",
    )) for name in trainable):
        raise RuntimeError("O ensaio só admite adaptadores da linguagem.")
    optimizer_class = torch.optim.AdamW if cfg.get("optimizer") == "adamw" else AdamW8bit
    optimizer_options = {"foreach": False, "fused": False} if optimizer_class is torch.optim.AdamW else {}
    optimizer = optimizer_class(trainable.values(), lr=cfg["learning_rate"], **optimizer_options)
    return model, trainable, optimizer


def optimize(torch, model, trainable, optimizer, group):
    counts = [sum(label != -100 for label in labels[1:]) for _, _, labels in group]
    total = sum(counts)
    optimizer.zero_grad(set_to_none=True)
    step_loss = 0
    for (_, ids, labels), count in zip(group, counts, strict=True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=torch.tensor([ids], device="cuda"),
                         labels=torch.tensor([labels], device="cuda"), use_cache=False).loss
        scalar = loss.detach().float().item()
        if not math.isfinite(scalar):
            raise RuntimeError("Loss de treino inválida.")
        (loss * count / total).backward()
        step_loss += scalar * count / total
    torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    return {"loss": step_loss, "tokens": sum(len(ids) for _, ids, _ in group),
            "supervised_tokens": total}


def train(args, identity, cfg, checkpoint, ordered, limit):
    import unsloth  # Load its patches before PEFT and Transformers.
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import set_seed

    run_id = time.time_ns()
    monitor = Monitor(args.output / f"resources-{run_id}.jsonl")
    state_path = args.output / "state.pt"
    history = []
    report = {"identity": identity, "status": "failed", "checkpoint_reloaded": False, "run_id": run_id}
    try:
        with monitor:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("CUDA BF16 nativo indisponível.")
            torch.cuda.reset_peak_memory_stats()
            set_seed(cfg["seed"])
            model, trainable, optimizer = load_training(cfg, checkpoint)
            if args.resume:
                restored = torch.load(state_path, map_location="cpu", weights_only=True)
                if restored["identity"] != identity or len(restored["history"]) < 3:
                    raise ValueError("Checkpoint incompatível ou ensaio inicial incompleto.")
                set_peft_model_state_dict(model, restored["adapter"])
                actual = get_peft_model_state_dict(model)
                if actual.keys() != restored["adapter"].keys() or any(
                    not torch.equal(tensor.detach().cpu(), restored["adapter"][key]) for key, tensor in actual.items()
                ):
                    raise RuntimeError("Adaptador restaurado não coincide com o checkpoint.")
                optimizer.load_state_dict(restored["optimizer"])
                if len(optimizer.state) != len(restored["optimizer"]["state"]):
                    raise RuntimeError("O estado do otimizador não foi restaurado.")
                torch.set_rng_state(restored["rng_cpu"])
                torch.cuda.set_rng_state(restored["rng_cuda"])
                history.extend(restored["history"])
                report["checkpoint_reloaded"] = True
                report["resumed_from"] = len(history)
                del restored, actual
            tracked = next(reversed(trainable.values()))
            before = tracked.detach().cpu().clone()
            for step in range(len(history), limit):
                torch.cuda.synchronize()
                started = time.perf_counter()
                group = ordered[step * cfg["accumulation"]:(step + 1) * cfg["accumulation"]]
                row = {"step": step + 1, **optimize(torch, model, trainable, optimizer, group),
                       "seconds": time.perf_counter() - started}
                history.append(row)
                if (step + 1) % cfg["checkpoint_every"] == 0 or step + 1 == limit:
                    begin = time.perf_counter()
                    adapter = {key: value.detach().cpu() for key, value in get_peft_model_state_dict(model).items()}
                    staging = state_path.with_suffix(".tmp")
                    torch.save({"identity": identity, "history": history, "adapter": adapter,
                                "optimizer": optimizer.state_dict(), "rng_cpu": torch.get_rng_state(),
                                "rng_cuda": torch.cuda.get_rng_state()}, staging)
                    with staging.open("rb") as stream:
                        os.fsync(stream.fileno())
                    staging.replace(state_path)
                    row["checkpoint_s"] = time.perf_counter() - begin
                print(json.dumps(row), flush=True)
            if tracked.equal(before.to(tracked.device)) or not all(p.detach().isfinite().all().item() for p in trainable.values()):
                raise RuntimeError("Atualização LoRA não observada ou não finita.")
            if limit == cfg["steps"]:
                folder = args.output / "adapter"
                model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
                write_json(args.output / "result.json", {"model": {**checkpoint, "text_only": True}, "experimental": True})
            report["status"] = "completed" if limit == cfg["steps"] else "checkpointed"
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["steps"] = history
        report["metrics"] = stats(history, ordered, cfg)
        report["global_peak_mib"] = monitor.peak_used_mib.get(0)
        report["peak_temperature_c"] = monitor.peak_temp_c.get(0)
        report["min_ram_available_bytes"] = monitor.min_ram_available
        report["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(args.output / f"report-{run_id}.json", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=Path, default=PILOT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()

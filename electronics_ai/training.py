"""SFT textual limitado, com verificação de persistência do LoRA."""

import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

from .config import Experiment, load_examples
from .hardware import Monitor


def training_rows(tokenizer, examples, context):
    rows = []
    for row in examples:
        prefix = prompt_ids(tokenizer, row["prompt"])
        answer = tokenizer.encode(row["answer"], add_special_tokens=False)
        suffix = answer + tokenizer.encode("<|im_end|>", add_special_tokens=False)
        tokens = prefix + suffix
        if not answer or len(tokens) > context:
            raise ValueError(f"Exemplo fora da janela de {context} tokens: {row['prompt']}")
        rows.append((tokens, [-100] * len(prefix) + suffix))
    return rows


def prompt_ids(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=False,
    )


def run(experiment: Experiment, output: Path):
    examples = load_examples(experiment.train)
    output.mkdir(parents=True, exist_ok=False)
    monitor = Monitor(output / "resources.jsonl")
    started = time.monotonic()
    report = {
        "model": asdict(experiment.model),
        "training": asdict(experiment.training),
        "dataset_sha256": hashlib.sha256(experiment.train.read_bytes()).hexdigest(),
        "examples": len(examples),
        "status": "failed",
        "stage": "imports",
    }
    torch = None
    try:
        with monitor:
            # Unsloth aplica patches antes de Transformers e PEFT.
            from unsloth import FastLanguageModel
            import torch
            from bitsandbytes.optim import AdamW8bit
            from peft import get_peft_model_state_dict
            from transformers import set_seed

            cfg = experiment.training
            report["stage"] = "cuda"
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("O ensaio exige uma GPU CUDA com BF16 nativo.")
            set_seed(cfg.seed)
            torch.cuda.reset_peak_memory_stats()
            report["stage"] = "model_load"
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=experiment.model.id, revision=experiment.model.revision,
                max_seq_length=cfg.context, dtype=torch.bfloat16, load_in_4bit=False,
                load_in_16bit=True, full_finetuning=False, use_exact_model_name=True,
                text_only=experiment.model.text_only, device_map={"": 0},
                local_files_only=True, trust_remote_code=False,
            )
            tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
            report["base_parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
            report["base_parameter_devices"] = sorted({str(p.device) for p in model.parameters()})
            if model.dtype != torch.bfloat16 or not all(p.is_cuda for p in model.parameters()):
                raise RuntimeError("O checkpoint não foi carregado na GPU em BF16.")
            rows = training_rows(tokenizer, examples, cfg.context)
            report["max_example_tokens"] = max(len(ids) for ids, _ in rows)

            report["stage"] = "baseline_inference"
            FastLanguageModel.for_inference(model)
            prompt = "Qual é a unidade SI da capacitância?"
            ids = torch.tensor([prompt_ids(tokenizer, prompt)], device="cuda")
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids),
                    max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.eos_token_id,
                )
            completion = generated[0, ids.shape[1]:]
            if completion.numel() == 0:
                raise RuntimeError("A inferência não gerou tokens.")
            report["baseline"] = {
                "prompt": prompt, "output": tokenizer.decode(completion, skip_special_tokens=True),
                "new_tokens": completion.numel(),
            }
            del ids, generated, completion
            torch.cuda.empty_cache()

            report["stage"] = "lora_setup"
            model = FastLanguageModel.get_peft_model(
                model, r=cfg.rank, lora_alpha=cfg.alpha, target_modules=cfg.target_modules,
                lora_dropout=0, bias="none", random_state=cfg.seed,
                max_seq_length=cfg.context,
                use_gradient_checkpointing="unsloth" if cfg.gradient_checkpointing == "unsloth" else True,
            )
            FastLanguageModel.for_training(model)
            model.config.use_cache = False
            trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
            if not trainable or any("lora_" not in name for name in trainable):
                raise RuntimeError("O ensaio exige que somente pesos LoRA sejam treináveis.")
            visual_paths = {"visual", "vision_tower", "vision_model", "vision_encoder",
                            "multi_modal_projector", "mm_projector"}
            if any(visual_paths.intersection(name.split(".")) for name in trainable):
                raise RuntimeError("O treino textual não permite adaptadores no encoder ou projetor visual.")
            report["trainable_parameters"] = sum(p.numel() for p in trainable.values())
            before = {name: p.detach().cpu().clone() for name, p in trainable.items()}
            optimizer = AdamW8bit(trainable.values(), lr=cfg.learning_rate)
            losses = report["losses"] = []
            report["stage"] = "training"
            # Normaliza a loss pelo total de tokens supervisionados em cada passo.
            for step in range(cfg.steps):
                group = [rows[(step * cfg.accumulation + i) % len(rows)] for i in range(cfg.accumulation)]
                counts = [sum(label != -100 for label in labels) for _, labels in group]
                total = sum(counts)
                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for (tokens, labels), count in zip(group, counts, strict=True):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = model(
                            input_ids=torch.tensor([tokens], device="cuda"),
                            labels=torch.tensor([labels], device="cuda"), use_cache=False,
                        ).loss
                    value = loss.detach().float().item()
                    if not math.isfinite(value):
                        raise RuntimeError(f"Loss inválida no passo {step + 1}.")
                    (loss * (count / total)).backward()
                    step_loss += value * count / total
                torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(step_loss)
                print(f"Passo {step + 1}/{cfg.steps}, loss {step_loss:.6f}", flush=True)
            changed = sum(not torch.equal(p.detach().cpu(), before[name]) for name, p in trainable.items())
            if not changed or not all(p.detach().isfinite().all().item() for p in trainable.values()):
                raise RuntimeError("O LoRA não apresentou atualização finita.")
            report["changed_adapter_tensors"] = changed
            del optimizer, trainable, before, loss
            torch.cuda.empty_cache()

            report["stage"] = "adapter_save_reload"
            adapter = output / "adapter"
            expected = {
                name: p.detach().cpu().clone()
                for name, p in get_peft_model_state_dict(model).items()
            }
            model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
            tokenizer.save_pretrained(adapter)
            model.load_adapter(adapter, adapter_name="reloaded", is_trainable=False, local_files_only=True)
            model.set_adapter("reloaded")
            actual = get_peft_model_state_dict(model, adapter_name="reloaded")
            if not expected or expected.keys() != actual.keys() or any(
                not torch.equal(value, actual[name].detach().cpu()) for name, value in expected.items()
            ):
                raise RuntimeError("Os tensores restaurados do LoRA diferem dos tensores treinados.")
            report["reloaded_adapter_tensors"] = len(actual)
            report["status"] = "passed"
            report["stage"] = "complete"
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["duration_s"] = round(time.monotonic() - started, 3)
        report["gpu_peak_used_mib"] = monitor.peak_used_mib
        report["gpu_peak_temp_c"] = monitor.peak_temp_c
        report["min_ram_available_bytes"] = monitor.min_ram_available
        if torch is not None and torch.cuda.is_initialized():
            report["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            report["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        (output / "result.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )

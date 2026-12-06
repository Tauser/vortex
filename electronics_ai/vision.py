"""Native image inference and paired regression for Qwen3.5."""

import argparse
import json
import os
import time
import tomllib
from collections import Counter
from pathlib import Path
from statistics import median

from PIL import Image

from .benchmark_data import file_sha, write_json
from .hardware import Monitor, gpus
from .vision_adapter import restore_text_adapter, visual_fingerprint
from .vision_data import DEFAULT, load_samples, materialize, visual_grade, visual_prompt


def read_checkpoint(checkpoint):
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(checkpoint["id"], revision=checkpoint["revision"], local_files_only=True))
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    weights = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    visual_keys = [key for key in weights if key.startswith("model.visual.")]
    if "vision_config" not in config or not visual_keys or not any(".merger." in key for key in visual_keys):
        raise ValueError("Native vision encoder or projector missing from checkpoint")
    return root, visual_keys


def run(dataset, checkpoint, output, adapter, placement, family_template, *, max_new_tokens=16):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor, set_seed

    samples = load_samples(dataset)
    if not samples:
        raise ValueError("No verified visual regression cases")
    root, visual_keys = read_checkpoint(checkpoint)
    output.mkdir(parents=True, exist_ok=False)
    report = {"checkpoint": checkpoint, "backend": "transformers", "status": "failed", "rows": [], "controls": [],
              "dataset_sha256": file_sha(dataset / "manifest.json"), "visual_checkpoint_tensors": len(visual_keys),
              "adapter": str(adapter) if adapter else None, "dtype": "bf16",
              "grader_sha256": file_sha(Path(__file__).with_name("vision_data.py")),
              "generation": {"max_new_tokens": max_new_tokens, "do_sample": False, "enable_thinking": False, "seed": 3407}}
    torch.cuda.reset_peak_memory_stats()
    set_seed(3407)
    monitor = Monitor(output / "resources.jsonl")
    hooks = []
    try:
        with monitor:
            if placement == "auto":
                placement = "cuda" if (gpus()[0]["free_mib"] or 0) >= 9300 else "cpu"
            device_map = {"": 0} if placement == "cuda" else None
            report["visual_placement_requested"] = placement
            processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
            if not processor.chat_template:
                if processor.tokenizer.chat_template:
                    processor.chat_template = processor.tokenizer.chat_template
                else:
                    family_root, _ = read_checkpoint(family_template)
                    family_processor = AutoProcessor.from_pretrained(
                        family_root, local_files_only=True, trust_remote_code=False,
                    )
                    processor.chat_template = family_processor.chat_template
                    report["template_source"] = family_template
            report.setdefault("template_source", checkpoint)
            model = AutoModelForMultimodalLM.from_pretrained(
                root, dtype=torch.bfloat16, device_map=device_map, local_files_only=True,
                trust_remote_code=False, attn_implementation="sdpa",
            ).eval()
            visual = model.model.visual
            if placement == "cpu":
                model.model.language_model.to("cuda")
                if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
                    if model.config.get_text_config().tie_word_embeddings:
                        model.tie_weights()
                    else:
                        model.get_output_embeddings().to("cuda")
                torch.set_num_threads(min(8, torch.get_num_threads()))

                def move_inputs(device):
                    def to_device(value):
                        return value.to(device) if isinstance(value, torch.Tensor) else value

                    def place(_, args, kwargs):
                        return tuple(map(to_device, args)), {key: to_device(value) for key, value in kwargs.items()}
                    return place

                hooks.append(model.register_forward_pre_hook(move_inputs("cuda"), with_kwargs=True))
                hooks.append(visual.register_forward_pre_hook(move_inputs("cpu"), with_kwargs=True))
            missing = [key for key in visual_keys if key.removeprefix("model.visual.") not in visual.state_dict()]
            if missing:
                raise RuntimeError(f"Missing loaded visual weights: {missing[:5]}")
            report["visual_placement"] = str(next(visual.parameters()).device)
            report["visual_parameters"] = sum(parameter.numel() for parameter in visual.parameters())
            report["visual_sha256"] = visual_fingerprint(visual)
            if adapter:
                adapter_hooks, count = restore_text_adapter(model, adapter, checkpoint)
                hooks.extend(adapter_hooks)
                report["adapter_tensors_applied"] = count
                report["adapter_sha256"] = file_sha(adapter / "adapter_model.safetensors")
                if report["visual_sha256"] != visual_fingerprint(visual):
                    raise RuntimeError("The textual adapter changed the visual weights")
            seen_vision = []
            seen_language = []

            def count_vision(*_):
                seen_vision.append(1)

            def count_language(*_):
                seen_language.append(1)

            hooks.append(visual.register_forward_hook(count_vision))
            if adapter:
                first_proj = model.model.language_model.get_submodule("layers.0.mlp.gate_proj")
                hooks.append(first_proj.register_forward_hook(count_language))
            controls = set()
            for sample in samples:
                images = []
                for media in sample.media:
                    with Image.open(dataset / "images" / media.path) as opened:
                        images.append(opened.convert("RGB"))
                for include_image in ((True, False) if sample.category not in controls else (True,)):
                    content = [{"type": "image", "image": image} for image in images] if include_image else []
                    content.append({"type": "text", "text": visual_prompt(sample)})
                    messages = [{"role": "user", "content": content}]
                    seen_vision.clear()
                    seen_language.clear()
                    start = time.perf_counter()
                    inputs = processor.apply_chat_template(
                        messages, add_generation_prompt=True, enable_thinking=False,
                        tokenize=True, return_dict=True, return_tensors="pt",
                    ).to("cuda")
                    if include_image and ("pixel_values" not in inputs or "image_grid_thw" not in inputs):
                        raise RuntimeError("Processor did not produce visual tensors")
                    with torch.inference_mode():
                        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    input_tokens = inputs["input_ids"].shape[1]
                    raw = processor.decode(generated[0, input_tokens:].tolist(), skip_special_tokens=True)
                    count = int((inputs["input_ids"] == model.config.image_token_id).sum().item())
                    if include_image != bool(count and seen_vision):
                        raise RuntimeError("Vision forward and image placeholder tokens disagree")
                    if adapter and not seen_language:
                        raise RuntimeError("No LoRA target was reached by generation")
                    row = {
                        "id": sample.id, "category": sample.category, "raw": raw, "input_tokens": input_tokens,
                        "image_tokens": count, "vision_forward_calls": len(seen_vision), "latency_s": seconds,
                        "score": visual_grade(sample, raw),
                    }
                    if include_image:
                        report["rows"].append(row)
                        print(f"{sample.id} -> {raw!r}", flush=True)
                    else:
                        controls.add(sample.category)
                        report["controls"].append(row)
            if report["visual_sha256"] != visual_fingerprint(visual):
                raise RuntimeError("Vision inference changed the visual weights")
            report["status"] = "passed"
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        for hook in hooks:
            hook.remove()
        rows = report["rows"]
        result = Counter(row["category"] for row in rows if row["score"]["status"] == "correct")
        report["correct"] = sum(result.values())
        report["total"] = len(samples)
        report["by_category"] = {
            key: {"correct": result[key], "total": sum(sample.category == key for sample in samples)}
            for key in sorted({sample.category for sample in samples})
        }
        report["median_latency_s"] = median([row["latency_s"] for row in rows]) if rows else None
        report["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        report["global_peak_mib"] = monitor.peak_used_mib.get(0)
        report["peak_temp_c"] = monitor.peak_temp_c.get(0)
        write_json(output / "report.json", report)
    return report


def regression(baseline, candidate):
    if baseline["status"] != "passed" or candidate["status"] != "passed":
        raise ValueError("Regression comparison requires two completed runs")
    if any(baseline[key] != candidate[key] for key in ("checkpoint", "dataset_sha256", "visual_sha256", "grader_sha256", "generation", "visual_placement", "template_source")):
        raise ValueError("Runs have different source vision weights, questions or generation settings")
    references = {row["id"]: row for row in baseline["rows"]}
    attempts = {row["id"]: row for row in candidate["rows"]}
    if references.keys() != attempts.keys() or not references:
        raise ValueError("Runs have different visual coverage")
    lost = [key for key, row in references.items() if row["score"]["status"] == "correct"
            and attempts[key]["score"]["status"] != "correct"]
    weighted = sum(row["score"]["status"] == "correct" for row in references.values())
    return {"passed": not lost and weighted > 0, "lost_case_ids": lost,
            "baseline_correct": weighted, "candidate_correct": candidate["correct"], "total": len(references)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fixtures")
    evaluate = commands.add_parser("run")
    evaluate.add_argument("model", choices=("base", "post"))
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--adapter", type=Path)
    evaluate.add_argument("--encoder-device", choices=("auto", "cuda", "cpu"), default="auto")
    check = commands.add_parser("regression")
    check.add_argument("baseline", type=Path)
    check.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "fixtures":
        materialize(args.dataset)
        print(f"{len(load_samples(args.dataset))} fixtures verified")
        return 0
    if args.command == "regression":
        values = [json.loads(path.read_text(encoding="utf-8")) for path in (args.baseline, args.candidate)]
        result = regression(*values)
        print(json.dumps(result, indent=2))
        return int(not result["passed"])
    with Path("configs/electrobench.toml").open("rb") as file:
        models = tomllib.load(file)["models"]
    result = run(args.dataset, models[args.model], args.output, args.adapter, args.encoder_device, models["post"])
    print(f"{result['correct']}/{result['total']} correct")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Attach a validated textual LoRA to the language backbone of native Qwen3.5."""

import hashlib
import json
import re
from pathlib import Path


def visual_fingerprint(module):
    import torch

    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def restore_text_adapter(model, adapter: Path, checkpoint):
    import torch
    from safetensors.torch import load_file
    from torch.nn.functional import linear

    cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    source = json.loads((adapter.parent / "result.json").read_text(encoding="utf-8"))["model"]
    if (
        source["id"] != checkpoint["id"] or source["revision"] != checkpoint["revision"]
        or not source["text_only"] or cfg["base_model_name_or_path"] != checkpoint["id"]
        or cfg.get("revision") not in (None, checkpoint["revision"])
        or cfg["peft_type"] != "LORA" or cfg["bias"] != "none"
        or any(cfg.get(field) for field in (
            "fan_in_fan_out", "use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "modules_to_save"
        ))
    ):
        raise ValueError("Text adapter provenance or LoRA settings are incompatible")
    tensors = load_file(adapter / "adapter_model.safetensors")
    pattern = re.compile(r"base_model\.model\.model\.(layers\.\d+\.[a-z0-9_.]+)\.lora_([AB])\.weight")
    groups = {}
    for key, value in tensors.items():
        match = pattern.fullmatch(key)
        if not match:
            raise ValueError(f"Expected language-only adapter tensor: {key}")
        groups.setdefault(match[1], {})[match[2]] = value
    if not groups:
        raise ValueError("Adapter has no language tensors")
    rank = cfg["r"]
    scale = cfg["lora_alpha"] / rank
    targets = []
    for path, pair in sorted(groups.items()):
        if set(pair) != {"A", "B"}:
            raise ValueError(f"Incomplete LoRA pair: {path}")
        layer = model.model.language_model.get_submodule(path)
        a, b = pair["A"], pair["B"]
        if not isinstance(layer, torch.nn.Linear) or a.shape != (rank, layer.in_features) or b.shape != (layer.out_features, rank):
            raise ValueError(f"LoRA shape or target mismatch: {path}")
        targets.append((layer, a.to(layer.weight.device), b.to(layer.weight.device)))

    def hook(a, b):
        def add_delta(_, inputs, output):
            x = inputs[0].to(a.dtype)
            return output + (linear(linear(x, a), b) * scale).to(output.dtype)
        return add_delta

    handles = [layer.register_forward_hook(hook(a, b)) for layer, a, b in targets]
    return handles, len(tensors)

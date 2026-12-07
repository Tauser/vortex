"""Transformers BF16 backend for Qwen3.5-4B and its text LoRA adapters."""

import hashlib
import json
import os
import time

from ..benchmark_run import attach_adapter


class HFBackend:
    family = "qwen3.5"
    name = "transformers-bf16"

    def __init__(self, checkpoint, adapter=None, context=6144):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        from unsloth import FastLanguageModel
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Evaluation requires CUDA BF16")
        self.torch = torch
        self.context = context
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=checkpoint["id"], revision=checkpoint["revision"], max_seq_length=context,
            dtype=torch.bfloat16, load_in_4bit=False, load_in_16bit=True, text_only=True,
            use_exact_model_name=True, device_map={"": 0}, local_files_only=True, trust_remote_code=False,
        )
        if model.dtype != torch.bfloat16 or not all(p.is_cuda for p in model.parameters()):
            raise RuntimeError("Model was not loaded on the GPU in BF16")
        self.tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        if adapter is not None:
            model = attach_adapter(model, adapter, checkpoint)
        FastLanguageModel.for_inference(model)
        self.model = model
        self.eos = sorted({self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>")} - {None})
        self.think_end = self.tokenizer.convert_tokens_to_ids("</think>")
        template = json.dumps(self.tokenizer.chat_template, ensure_ascii=False, sort_keys=True)
        self.template_sha256 = hashlib.sha256(template.encode()).hexdigest()

    def render(self, messages, tools, thinking):
        text = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=thinking)
        ids = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=thinking, return_dict=False)
        if self.encode(text) != list(ids):
            raise ValueError("Rendered prompt does not round-trip to the template token IDs")
        return text

    @staticmethod
    def opens_thinking(prompt):
        return prompt.endswith("<think>\n")

    def encode(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def complete(self, prompt, max_tokens, sampling, seed, stop=None):
        torch = self.torch
        from transformers import LogitsProcessor, LogitsProcessorList

        encoded = self.encode(prompt)
        if len(encoded) + max_tokens > self.context:
            raise ValueError(f"Prompt of {len(encoded)} tokens plus {max_tokens} exceeds context {self.context}")
        ids = torch.tensor([encoded], device="cuda")
        clock = {}
        penalty = sampling.get("presence_penalty", 0.0)

        class Observe(LogitsProcessor):
            # Called once per decoding step; the first call follows the prefill.
            def __call__(self, input_ids, scores):
                clock.setdefault("first", time.perf_counter())
                if penalty:
                    produced = input_ids[0, len(encoded):]
                    if produced.numel():
                        scores[0, produced.unique()] -= penalty
                return scores

        stops = self.eos + ([self.think_end] if stop == "</think>" else [])
        if stop not in (None, "</think>"):
            raise ValueError(f"Unsupported stop marker {stop!r}")
        options = {"do_sample": False}
        if sampling.get("temperature", 0) > 0:
            options = {"do_sample": True, "temperature": sampling["temperature"], "top_p": sampling["top_p"],
                       "top_k": sampling["top_k"], "min_p": sampling["min_p"] or None}
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_tokens,
                eos_token_id=stops, pad_token_id=self.tokenizer.pad_token_id,
                logits_processor=LogitsProcessorList([Observe()]), **options,
            )
        torch.cuda.synchronize()
        end = time.perf_counter()
        tokens = generated[0, ids.shape[1]:].tolist()
        finish = "length"
        if tokens and tokens[-1] == self.think_end and stop == "</think>":
            finish, tokens = "stop", tokens[:-1]
        elif tokens and tokens[-1] in self.eos:
            finish, tokens = "eos", tokens[:-1]
        first = clock.get("first", end)
        return {"text": self.tokenizer.decode(tokens, skip_special_tokens=False), "tokens": len(tokens),
                "finish": finish, "prompt_tokens": len(encoded), "ttft_s": first - start, "decode_s": end - first}

    def describe(self):
        import torch
        from importlib.metadata import version

        return {"backend": self.name, "template_sha256": self.template_sha256, "context": self.context,
                "packages": {p: version(p) for p in ("torch", "transformers", "unsloth", "peft")},
                "device": torch.cuda.get_device_name(0)}

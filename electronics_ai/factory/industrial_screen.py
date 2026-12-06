"""Bounded industrial screening against historical evaluation without its answers."""

from ..benchmark_data import phrase
from .quality import canonical_hash, shape
from .semantic import ENCODER


class ProtectedEncoder:
    def __init__(self, references):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.torch = torch
        options = {"revision": ENCODER["revision"], "local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER["id"], **options)
        self.model = AutoModel.from_pretrained(ENCODER["id"], use_safetensors=True, **options).cpu().eval()
        self.ids = [row["id"] for row in references]
        self.reference = torch.cat([self.encode([row["prompt"] for row in references[i:i + 24]])
                                    for i in range(0, len(references), 24)])

    def encode(self, prompts):
        values = self.tokenizer(["query: " + prompt for prompt in prompts], padding=True,
                                truncation=False, return_tensors="pt")
        if values["input_ids"].shape[1] > 512:
            raise ValueError("An industrial prompt exceeds the semantic encoder context.")
        with self.torch.inference_mode():
            hidden = self.model(**values).last_hidden_state
            mask = values["attention_mask"].unsqueeze(-1)
            return self.torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)

    def closest(self, rows):
        if not rows:
            return []
        scores, loc = (self.encode([row["messages"][0]["content"] for row in rows]) @ self.reference.T).max(1)
        return [(self.ids[i], round(value, 5)) for value, i in zip(scores.tolist(), loc.tolist(), strict=True)]


def normalize_prompt(prompt):
    return canonical_hash(shape(prompt))


def exact_fingerprint(prompt):
    return canonical_hash(phrase(prompt))

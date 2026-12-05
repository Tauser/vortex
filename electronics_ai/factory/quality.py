"""Split integrity, contamination matching and official-template masking."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

from ..agent_benchmark import ROOT as AGENT_ROOT, dataset as agent_dataset
from ..benchmark_data import DEFAULT as TEXT_ROOT, file_sha, phrase, shingles, verified
from ..vision_data import DEFAULT as VISION_ROOT, load_samples

ALIASES = {
    "capacitor": "cap", "capacitance": "cap", "capacitancia": "cap",
    "parallel": "par", "paralelo": "par", "series": "ser", "serie": "ser",
    "resistor": "res", "resistors": "res", "resistencia": "res", "resistance": "res",
    "voltage": "v", "tensao": "v", "current": "i", "corrente": "i",
    "power": "p", "potencia": "p", "load": "load", "carga": "load",
    "inductor": "ind", "indutor": "ind", "bobina": "ind",
    "source": "src", "fonte": "src", "equivalent": "eq", "equivalente": "eq",
    "find": "calc", "calculate": "calc", "calcule": "calc", "determine": "calc",
    "connected": "connect", "ligado": "connect", "ligados": "connect",
    "what": "", "qual": "", "a": "", "an": "", "the": "", "um": "", "uma": "",
    "de": "", "do": "", "da": "", "em": "", "in": "", "of": "", "for": "",
    "and": "", "e": "", "is": "", "are": "", "sao": "",
}
START = "<|im_start|>assistant\n"
END = "<|im_end|>"
SPLIT_SEED = "electronics-factory-v1:3407"


def canonical_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                      allow_nan=False).encode()).hexdigest()


def shape(text):
    plain = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    plain = re.sub(r"\d+(?:[.,]\d+)?(?:e[+-]?\d+)?", " number ", plain)
    terms = [ALIASES.get(word, word) for word in re.findall(r"[a-z]+", plain)]
    filtered = [word for word in terms if word]
    return " ".join(filtered)


def similarity(left, right):
    return len(left & right) / max(1, len(left | right))


class Screening:
    def __init__(self, heldout):
        self.rows = [(row["id"], row["prompt"], row.get("family"),
                      shingles(row["prompt"]), shingles(shape(row["prompt"]))) for row in heldout]

    def inspect(self, prompt, family):
        plain, abstract = shingles(prompt), shingles(shape(prompt))
        for key, other, protected, exact, translated in self.rows:
            if protected and family == protected:
                return f"protected-family:{key}"
            if phrase(prompt) == phrase(other):
                return f"exact:{key}"
            if len(plain) >= 4 and similarity(plain, exact) >= 0.82:
                return f"lexical:{key}"
            if len(abstract) >= 5 and similarity(abstract, translated) >= 0.84:
                return f"normalized-structure:{key}"
        return None


def holdouts(root):
    rows, text_digest = verified(TEXT_ROOT)
    agent, agent_digest = agent_dataset(AGENT_ROOT)
    visual = load_samples(VISION_ROOT)
    families_path = root / "protected_families.json"
    families = json.loads(families_path.read_text(encoding="utf-8"))
    sets = ([{"id": "text/" + row["id"], "prompt": row["prompt"]} for row in rows]
            + [{"id": "agent/" + case.id, "prompt": case.prompt} for case in agent]
            + [{"id": "vision/" + sample.id, "prompt": sample.prompt} for sample in visual])
    by_id = {row["id"]: row for row in sets}
    for key, family in families.items():
        by_id[key]["family"] = family
    return sets, {"text": text_digest, "agent": agent_digest, "vision": file_sha(VISION_ROOT / "manifest.json"),
                  "protected_families": file_sha(families_path)}


def partition(examples):
    groups = {}
    for row in examples:
        group = row["origin_group"]
        previous = groups.setdefault(group, row["domain"])
        if previous != row["domain"]:
            raise ValueError(f"Origin group appears in different domains: {group}")
    domain_groups = {}
    for group, domain in groups.items():
        domain_groups.setdefault(domain, []).append(group)
    validation = set()
    for members in domain_groups.values():
        members.sort(key=lambda group: canonical_hash([SPLIT_SEED, group]))
        validation.update(members[:max(1, round(len(members) * 0.2))] if len(members) > 1 else [])
    return [dict(row, split="validation" if row["origin_group"] in validation else "train") for row in examples]


def tokenizer_audit(tokenizer, row, max_tokens=1024):
    messages = row["messages"]
    if any("<|im_start|>" in message["content"] or END in message["content"] for message in messages):
        raise ValueError("Input contains a chat protocol delimiter")
    options = {"tools": row.get("tools") or None, "add_generation_prompt": False, "enable_thinking": False}
    text = tokenizer.apply_chat_template(messages, tokenize=False, **options)
    native = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **options)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != native:
        raise ValueError("Official chat template differs from tokenizer output")
    spans = []
    for match in re.finditer(re.escape(START), text):
        begin = match.end()
        stop = text.index(END, begin)
        if text.startswith("<think>", begin):
            end_think = text.index("</think>", begin, stop) + len("</think>")
            begin = end_think
            while begin < stop and text[begin].isspace():
                begin += 1
        if begin == stop:
            raise ValueError("Assistant segment has no target")
        spans.append((begin, stop + len(END)))
    if len(spans) != sum(message["role"] == "assistant" for message in messages):
        raise ValueError("Official template lost an assistant turn")
    if messages[-1]["content"] not in text:
        raise ValueError("Official template lost the final answer")
    offsets = encoded["offset_mapping"]
    mask = [any(a >= left and b <= right and b > a for left, right in spans) for a, b in offsets]
    if not all(any(mask[i] and left <= a < b <= right for i, (a, b) in enumerate(offsets))
               for left, right in spans):
        raise ValueError("Empty assistant loss span")
    if len(native) > max_tokens:
        raise ValueError(f"Sequence is {len(native)} tokens, exceeds {max_tokens}; kept out of export")
    audit = {"tokens": len(native), "supervised_tokens": sum(mask), "assistant_turns": len(spans),
            "input_ids_sha256": canonical_hash(native), "loss_mask_sha256": canonical_hash(mask)}
    return audit, {"id": row["id"], "input_ids": native,
                   "labels": [token if include else -100 for token, include in zip(native, mask, strict=True)]}

"""CPU-only bilingual duplicate triage using a pinned local encoder."""

from statistics import mean

from ..benchmark_data import shingles
from .quality import shape, similarity

ENCODER = {"id": "intfloat/multilingual-e5-small", "revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3"}
REVIEW_AT = 0.92
BLOCK_AT = 0.955
STRUCTURAL_AT = 0.62

CONTROLS = [
    ("A 48 V ideal source delivers 3 A to a heater. Determine the heater power.",
     "Uma fonte ideal de 48 V fornece 3 A a um aquecedor. Determine a potência do aquecedor."),
    ("Choose a footprint link policy for schematic reference updates.",
     "Find a watchdog safety margin for oscillator drift."),
]


def vectors(texts):
    import torch
    import torch.nn.functional as nnf
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(min(4, torch.get_num_threads()))
    kwargs = {"revision": ENCODER["revision"], "local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(ENCODER["id"], **kwargs)
    model = AutoModel.from_pretrained(ENCODER["id"], use_safetensors=True, **kwargs).cpu().eval()
    result = []
    for start in range(0, len(texts), 24):
        tokens = tokenizer(
            ["query: " + text for text in texts[start:start + 24]], padding=True, truncation=False, return_tensors="pt"
        )
        if tokens["input_ids"].shape[1] > 512:
            raise ValueError("Semantic screening input exceeds the 512-token encoder limit")
        with torch.inference_mode():
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            result.append(nnf.normalize(pooled, dim=1))
    return torch.cat(result, dim=0)


def semantic_audit(rows, heldout):
    prompts = [entry["prompt"] for entry in heldout] + [row["messages"][0]["content"] for row in rows]
    embedded = vectors(prompts + [value for pair in CONTROLS for value in pair])
    n = len(heldout)
    matrix = (embedded[:len(prompts)] @ embedded[:len(prompts)].T).tolist()
    positive = float(embedded[-4] @ embedded[-3])
    negative = float(embedded[-2] @ embedded[-1])
    if positive < REVIEW_AT or positive <= negative:
        raise ValueError("Multilingual similarity controls did not separate the calibration pair")
    near = []
    blocked = {}
    shapes = [shingles(shape(prompt)) for prompt in prompts]
    identifiers = [entry["id"] for entry in heldout] + [row["id"] for row in rows]
    for i in range(n, len(prompts)):
        for j in range(i):
            if matrix[i][j] < REVIEW_AT:
                continue
            structural = similarity(shapes[i], shapes[j])
            block = matrix[i][j] >= BLOCK_AT or structural >= STRUCTURAL_AT
            record = {"candidate": identifiers[i], "neighbor": identifiers[j], "heldout": j < n,
                      "cosine": round(matrix[i][j], 4), "structural": round(structural, 4),
                      "decision": "quarantine" if block else "related-review-band"}
            near.append(record)
            if block:
                blocked.setdefault(identifiers[i], record)
    return {
        "model": ENCODER, "cosine_review": REVIEW_AT, "cosine_quarantine": BLOCK_AT,
        "structural_quarantine_in_review_band": STRUCTURAL_AT,
        "synthetic_controls": {"pt_en_duplicate": round(positive, 4), "different_tasks": round(negative, 4)},
        "screened_prompts": len(prompts), "pairs": near,
        "mean_near_cosine": round(mean(pair["cosine"] for pair in near), 4) if near else None,
    }, blocked

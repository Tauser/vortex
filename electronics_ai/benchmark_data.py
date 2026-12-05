"""Versioned question validation and cross-split overlap checks."""

import hashlib
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT = Path("benchmarks/electrobench/v1")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Tolerance(StrictModel):
    absolute: float = Field(ge=0, allow_inf_nan=False)
    relative: float = Field(ge=0, allow_inf_nan=False)


class Question(StrictModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]+-\d{2,}$")
    version: int = Field(ge=1)
    split: Literal["development", "evaluation"]
    domain: str = Field(min_length=1)
    subdomain: str = Field(min_length=1)
    difficulty: Literal["fundamental", "intermediario", "avancado", "profissional"]
    language: Literal["pt", "en"]
    prompt: str = Field(min_length=1)
    constraints: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    evaluator: Literal["numeric", "choice", "exact", "rubric", "symbolic", "restricted_python", "netlist", "reference"]
    validation: str = Field(min_length=1)
    critical_errors: list[str]
    tolerance: Tolerance | None
    insufficient: bool
    sources: list[str] = Field(min_length=1)
    provenance: str = Field(min_length=1)
    license: str = Field(min_length=1)
    review: Literal["verified", "quarantine"]

    @model_validator(mode="after")
    def check_answer(self):
        if (self.evaluator == "numeric") != (self.tolerance is not None):
            raise ValueError("Tolerância obrigatória e exclusiva de avaliação numérica")
        if self.evaluator == "choice" and self.reference not in {"A", "B", "C", "D"}:
            raise ValueError("A referência de escolha deve ser uma letra de A a D")
        if self.insufficient and (self.evaluator != "choice" or not self.critical_errors):
            raise ValueError("Defina alternativa e critério para dados insuficientes")
        return self


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def phrase(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def shingles(text):
    words = phrase(text).split()
    return set(zip(words, words[1:]))


def read_questions(root):
    sources = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    source_ids = {source["id"] for source in sources}
    if len(source_ids) != len(sources) or any(not source["url"].startswith("https://") for source in sources):
        raise ValueError("Catálogo de fontes inválido")
    questions = []
    for path in sorted(root.glob("*.jsonl")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                q = Question.model_validate_json(line).model_dump()
                if set(q["sources"]) - source_ids:
                    raise ValueError("Fonte desconhecida")
            except ValueError as error:
                raise ValueError(f"{path.name}:{number}: {error}") from error
            questions.append(q)
    if not questions or len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Questões ausentes ou IDs duplicados")
    if len({phrase(q["prompt"]) for q in questions}) != len(questions):
        raise ValueError("Enunciados idênticos após normalização")
    return questions


def audit_overlap(questions, training_file):
    training = [json.loads(line)["prompt"] for line in training_file.read_text(encoding="utf-8").splitlines()]
    entries = [(q["id"], q["split"], phrase(q["prompt"]), shingles(q["prompt"])) for q in questions]
    entries.extend((f"smoke-{i}", "training", phrase(text), shingles(text)) for i, text in enumerate(training, 1))
    matches = []
    for (a, split_a, text_a, tokens_a), (b, split_b, text_b, tokens_b) in combinations(entries, 2):
        if split_a == split_b == "training":
            continue
        similarity = len(tokens_a & tokens_b) / max(1, len(tokens_a | tokens_b))
        if text_a == text_b or similarity >= 0.80:
            matches.append({"ids": [a, b], "splits": [split_a, split_b], "similarity": round(similarity, 4)})
    return matches


def current_manifest(root):
    questions = read_questions(root)
    sources = root / "sources.json"
    schema = root / "schema.json"
    if json.loads(schema.read_text(encoding="utf-8")) != Question.model_json_schema():
        raise ValueError("Schema versionado divergente do validador")
    training = Path("datasets/smoke/train.jsonl")
    overlap = audit_overlap(questions, training)
    if any(row["splits"][0] != row["splits"][1] for row in overlap):
        raise ValueError(f"Revise sobreposições entre splits: {overlap}")
    return {
        "version": "electrobench-v1",
        "files_sha256": {p.name: file_sha(p) for p in [sources, schema, *sorted(root.glob("*.jsonl"))]},
        "split_counts": dict(Counter(q["split"] for q in questions if q["review"] == "verified")),
        "quarantine": sum(q["review"] == "quarantine" for q in questions),
        "overlap_audit": {"smoke_sha256": file_sha(training), "method": "word bigram Jaccard >= 0.80", "matches": overlap},
    }


def freeze(root):
    manifest = root / "manifest.json"
    if manifest.exists():
        raise FileExistsError("Crie outra versão para alterar um benchmark congelado")
    write_json(root / "schema.json", Question.model_json_schema())
    write_json(manifest, current_manifest(root))


def verified(root):
    manifest_path = root / "manifest.json"
    if json.loads(manifest_path.read_text(encoding="utf-8")) != current_manifest(root):
        raise ValueError("O benchmark diverge do manifesto congelado")
    return [q for q in read_questions(root) if q["review"] == "verified"], file_sha(manifest_path)

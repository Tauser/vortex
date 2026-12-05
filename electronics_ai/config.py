"""Configuração e dados locais do ensaio SFT."""

import json
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Model:
    id: str
    revision: str
    text_only: bool

    def __post_init__(self):
        if not self.id or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Informe o modelo e um SHA imutável de 40 caracteres.")
        if type(self.text_only) is not bool:
            raise ValueError("text_only deve ser booleano.")


@dataclass(frozen=True)
class Training:
    context: int
    batch_size: int
    accumulation: int
    steps: int
    rank: int
    alpha: int
    learning_rate: float
    gradient_checkpointing: str
    optimizer: str
    precision: str
    seed: int
    target_modules: list[str]

    def __post_init__(self):
        positive = (self.context, self.batch_size, self.accumulation, self.steps, self.rank, self.alpha)
        if any(type(value) is not int or value < 1 for value in positive):
            raise ValueError("Contexto, lotes, acumulação, passos, rank e alpha devem ser inteiros positivos.")
        if self.steps > 3 or self.batch_size != 1:
            raise ValueError("O ensaio aceita de 1 a 3 passos e exige batch 1.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("A taxa de aprendizado deve ser positiva e finita.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed fora do intervalo de 32 bits.")
        if self.precision != "bf16" or self.optimizer != "adamw_8bit":
            raise ValueError("O ensaio exige BF16 e AdamW 8-bit.")
        if self.gradient_checkpointing not in ("unsloth", "standard"):
            raise ValueError("Checkpointing deve ser unsloth ou standard.")
        if not self.target_modules or any(not isinstance(name, str) or not name for name in self.target_modules):
            raise ValueError("Informe os módulos de destino do LoRA.")


@dataclass(frozen=True)
class Experiment:
    model: Model
    training: Training
    train: Path


def load_config(path: Path) -> Experiment:
    with path.open("rb") as file:
        raw = tomllib.load(file)
    return Experiment(Model(**raw["model"]), Training(**raw["training"]), path.parent / raw["data"]["train"])


def load_examples(path: Path) -> list[dict[str, str]]:
    examples = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != {"prompt", "answer"}:
                raise ValueError("esperados prompt e answer")
            if any(not isinstance(value, str) or not value.strip() for value in row.values()):
                raise ValueError("campos vazios ou não textuais")
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        examples.append(row)
    if not examples:
        raise ValueError(f"Dataset vazio: {path}")
    return examples
